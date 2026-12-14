"""Minimal random-forest mineral prospectivity pipeline (illustrative).

Spatially blocked, buffered cross-validation with deposit-level evaluation:
  * a deposit is "captured" if at least one cell in the top AREA_FRAC of ranked
    test cells lies within CAPTURE_RADIUS of its recorded location;
  * capture is compared with a matched random-targeting baseline.

Inputs you must supply (replace the demo block at the bottom):
  evidence_df : one row per cell. Columns: 'x', 'y', 'block', 'label' (1 = positive
                cell, including buffered cells around deposits) and the feature columns.
  deposits_df : one row per deposit at its recorded location. Columns: 'x', 'y', 'block'.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# --- settings (map units) ---------------------------------------------------
BUFFER_DIST = 10_000      # training exclusion buffer; set from the variogram range, not arbitrarily
CAPTURE_RADIUS = 2_000    # capture tolerance; set from deposit-location uncertainty / footprint,
                          # independently of BUFFER_DIST
AREA_FRAC = 0.10          # fraction of the test area flagged as high priority
N_RANDOM = 1_000          # random-targeting draws per fold
RADIUS_MULTIPLES = (0.5, 1.0, 2.0)   # sensitivity of capture to the tolerance
SEED = 42


def deposit_capture(score, cell_xy, dep_xy, area_frac, radius, n_random=N_RANDOM, seed=SEED):
    """Deposit-level capture with a matched random-targeting baseline.

    Capture rule: a deposit is captured if at least one cell of the selected
    high-priority area (top `area_frac` of test cells by score) lies within `radius`
    of the deposit's recorded location. Labels, and hence the label buffer, play no
    part. Deposits with no test cell within `radius` cannot be evaluated and are
    excluded from the denominator (reported as n_deposits - n_evaluable).

    Baseline: the same number of test cells drawn uniformly at random without
    replacement from the same test cells, scored with the same rule, repeated
    `n_random` times. cap / area_frac is not a valid baseline when a deposit is
    represented by several cells: a deposit with m candidate cells is hit by a random
    selection with probability of about 1 - (1 - f)^m, which exceeds f for m > 1.
    """
    score = np.asarray(score)
    n = len(score)
    k = int(np.ceil(area_frac * n))

    cand = cKDTree(cell_xy).query_ball_point(np.asarray(dep_xy), r=radius)
    evaluable = [np.asarray(c, dtype=int) for c in cand if len(c)]
    out = dict(n_deposits=len(cand), n_evaluable=len(evaluable), k_cells=k)
    if not evaluable:
        return {**out, 'n_captured': 0, 'capture': np.nan, 'random_mean': np.nan,
                'random_lo': np.nan, 'random_hi': np.nan, 'excess': np.nan,
                'lift': np.nan, 'p_value': np.nan}

    def n_hit(selected_idx):
        mask = np.zeros(n, dtype=bool)
        mask[selected_idx] = True
        return sum(mask[c].any() for c in evaluable)

    n_obs = n_hit(np.argsort(-score, kind='stable')[:k])
    observed = n_obs / len(evaluable)

    rng = np.random.default_rng(seed)
    rand = np.array([n_hit(rng.choice(n, size=k, replace=False))
                     for _ in range(n_random)]) / len(evaluable)
    rmean = rand.mean()

    return {**out,
            'n_captured': int(n_obs),
            'capture': observed,                                   # share of deposits captured
            'random_mean': rmean,                                  # expected under random targeting
            'random_lo': np.percentile(rand, 2.5),
            'random_hi': np.percentile(rand, 97.5),
            'excess': observed - rmean,                            # captured minus chance expectation
            'lift': observed / rmean if rmean > 0 else np.nan,     # vs. matched random baseline
            'p_value': (1 + np.sum(rand >= observed)) / (1 + n_random)}


def run_pipeline(evidence_df, deposits_df, feature_cols, label_col='label',
                 buffer_dist=BUFFER_DIST, capture_radius=CAPTURE_RADIUS,
                 area_frac=AREA_FRAC, n_random=N_RANDOM, n_splits=5, seed=SEED):
    X = evidence_df[feature_cols]
    y = evidence_df[label_col].to_numpy()
    blocks = evidence_df['block'].to_numpy()
    coords = evidence_df[['x', 'y']].to_numpy()

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows, sens, oof_p, oof_y, imp = [], [], [], [], []

    for fold, (tr, te) in enumerate(cv.split(X, y, groups=blocks)):
        # Buffer: drop training cells closer than buffer_dist to any test cell
        dist, _ = cKDTree(coords[te]).query(coords[tr])
        tr = tr[dist > buffer_dist]

        if y[te].sum() == 0 or len(np.unique(y[tr])) < 2:
            print(f'fold {fold}: skipped (no positives in test, or one class left in training)')
            continue

        clf = RandomForestClassifier(
            n_estimators=500, class_weight='balanced_subsample', n_jobs=-1, random_state=seed,
        ).fit(X.iloc[tr], y[tr])
        p = clf.predict_proba(X.iloc[te])[:, 1]

        prevalence = y[te].mean()
        ap = average_precision_score(y[te], p)
        brier = brier_score_loss(y[te], p)
        brier_ref = brier_score_loss(y[te], np.full_like(p, y[tr].mean()))  # prevalence-only baseline

        # Deposit-level capture, evaluated at the deposits that fall in the test blocks
        dep_te = deposits_df[deposits_df['block'].isin(np.unique(blocks[te]))]
        dep_xy = dep_te[['x', 'y']].to_numpy()
        cap = deposit_capture(p, coords[te], dep_xy, area_frac, capture_radius, n_random, seed)

        rows.append({
            'fold': fold,
            'roc_auc': roc_auc_score(y[te], p),
            'avg_precision': ap,
            'ap_over_prevalence': ap / prevalence,    # lift vs. random ranking of cells
            'brier_skill': 1 - brier / brier_ref,     # > 0 means better than the baseline
            'n_evaluable': cap['n_evaluable'],
            'deposit_capture': cap['capture'],        # deposits, not cells
            'capture_random': cap['random_mean'],     # matched random-targeting expectation
            'capture_excess': cap['excess'],          # capture minus random expectation
            'capture_lift': cap['lift'],              # capture / random expectation
            'capture_p': cap['p_value'],
        })

        # Sensitivity of capture to the tolerance radius (pooled over folds below)
        for m in RADIUS_MULTIPLES:
            c = deposit_capture(p, coords[te], dep_xy, area_frac, capture_radius * m, n_random, seed)
            sens.append({'radius_multiple': m, 'n_evaluable': c['n_evaluable'],
                         'n_captured': c['n_captured'],
                         'expected_random': (c['random_mean'] * c['n_evaluable']
                                             if c['n_evaluable'] else 0.0)})

        oof_p.append(p)
        oof_y.append(y[te])

        # Permutation importance on held-out blocks, not impurity importance
        r = permutation_importance(clf, X.iloc[te], y[te], scoring='average_precision',
                                   n_repeats=10, random_state=seed, n_jobs=-1)
        imp.append(r.importances_mean)

    res = pd.DataFrame(rows).set_index('fold')
    print('\nFold-to-fold mean and spread (report the spread, not one pooled number):')
    print(res.agg(['mean', 'std']).round(3).T)

    # Pooled deposit capture across folds, at each tolerance radius
    s = pd.DataFrame(sens).groupby('radius_multiple').sum()
    pooled = pd.DataFrame({
        'radius': s.index * capture_radius,
        'deposits_evaluated': s['n_evaluable'],
        'captured': s['n_captured'],
        'capture': (s['n_captured'] / s['n_evaluable']).round(3),
        'random_expected': (s['expected_random'] / s['n_evaluable']).round(3),
    })
    pooled['lift'] = (pooled['capture'] / pooled['random_expected']).round(2)
    print('\nPooled deposit capture vs matched random targeting, by capture radius:')
    print(pooled)

    # Reliability curve: class weighting inflates predicted probabilities, so treat the
    # raw outputs as ranking scores. For probabilistic claims, fit an unweighted model or
    # recalibrate (isotonic/Platt) on separate held-out blocks, then check this curve.
    frac_pos, mean_pred = calibration_curve(np.concatenate(oof_y), np.concatenate(oof_p),
                                            n_bins=10, strategy='quantile')
    importances = pd.Series(np.mean(imp, axis=0), index=feature_cols).sort_values(ascending=False)
    print('\nMean permutation importance (average precision) on held-out blocks:')
    print(importances.round(4))
    return res, pooled, (frac_pos, mean_pred), importances


# --- DEMO: synthetic data so the script runs end to end. Replace with your own tables. ---
def make_demo_data(seed=0):
    rng = np.random.default_rng(seed)
    g = np.arange(0, 60_000, 1_000.0)
    cells = pd.DataFrame([(x, y) for x in g for y in g], columns=['x', 'y'])
    cells['block'] = (cells['x'] // 10_000).astype(int) * 6 + (cells['y'] // 10_000).astype(int)
    dep_xy = rng.uniform(2_000, 58_000, (40, 2))
    dep = pd.DataFrame(dep_xy, columns=['x', 'y'])
    dep['block'] = (dep['x'] // 10_000).astype(int) * 6 + (dep['y'] // 10_000).astype(int)
    d = cKDTree(dep_xy).query(cells[['x', 'y']].to_numpy())[0]
    cells['label'] = (d <= 1_500).astype(int)          # buffered positive cells
    for i in range(4):
        cells[f'layer{i}'] = np.exp(-d / (6_000 + 2_000 * i)) + rng.normal(0, 0.15, len(cells))
    cells['layer_noise'] = rng.normal(size=len(cells))  # uninformative control layer
    return cells, dep


if __name__ == '__main__':
    evidence_df, deposits_df = make_demo_data()
    features = [c for c in evidence_df.columns if c.startswith('layer')]
    run_pipeline(evidence_df, deposits_df, features,
                 buffer_dist=4_000, capture_radius=1_000)
