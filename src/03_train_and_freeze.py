# -*- coding: utf-8 -*-
"""Train and freeze the three endpoint potency heads (FRAP / DPPH / ABTS).

Two head sets are supported:

  fixed (default)
      data/training_data_fixed.csv, 347 rows (FRAP 196 / DPPH 90 / ABTS 61),
      no length filter and no paper exclusion. These are the heads behind
      results/walnut_pool_scores.csv.
      Output: models/{ep}_head_gbr.joblib, *_crosspaper_frozen_fixed.json

  expanded
      data/training_data_expanded.csv, 392 rows (2-10 aa, three papers
      excluded). Kept for sensitivity analysis.
      Output: models/{ep}_head_gbr_expanded.joblib, *_crosspaper_frozen_expanded.json

Protocol (both sets): comp26 features, within-paper percentile ranks as target,
GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
subsample=0.8, random_state=0).

Usage: python src/03_train_and_freeze.py [--variant fixed|expanded]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from potency_features import HP, comp_feats  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')

# papers excluded in the expanded set (leave-paper-out E2 < 0, see 05)
EXCLUDE = {
    'DPPH': ['10.1016/j.fochx.2026.104070', '10.3390/metabo14060298'],
    'ABTS': ['10.3390/foods14071209'],
    'FRAP': [],
}


def load(variant):
    if variant == 'fixed':
        d = pd.read_csv(os.path.join(B, 'data', 'training_data_fixed.csv'))
        return d, {k: [] for k in ('FRAP', 'DPPH', 'ABTS')}
    allx = pd.read_csv(os.path.join(B, 'data', 'training_data_all_endpoints.csv'))
    allx = allx[(allx.length >= 2) & (allx.length <= 10)]
    allx = allx[allx.endpoint.isin(['FRAP', 'DPPH', 'ABTS'])]
    # the expanded table ships with the repo; make sure it still matches
    ref = pd.read_csv(os.path.join(B, 'data', 'training_data_expanded.csv'))
    cols = ['endpoint', 'paper', 'sequence', 'value']
    chk = ref[cols].merge(allx[cols].drop_duplicates(), on=cols, how='left',
                          indicator=True)
    assert (chk['_merge'] == 'both').all(), 'expanded table out of sync'
    return allx, EXCLUDE


def freeze(ep, rank_asc, variant, d_all, drop):
    d = d_all[d_all.endpoint == ep].reset_index(drop=True)
    if drop:
        d = d[~d.paper.isin(drop)].reset_index(drop=True)
    d['rank'] = d.groupby('paper')['value'].rank(pct=True, ascending=rank_asc)
    X, y = comp_feats(d.sequence), d['rank'].to_numpy()

    # leave-one-peptide-out
    oof = np.zeros(len(d))
    for i in range(len(d)):
        te = np.zeros(len(d), bool)
        te[i] = True
        oof[i] = GradientBoostingRegressor(**HP).fit(X[~te], y[~te]).predict(X[te])[0]
    rho1, p1 = spearmanr(oof, y)

    # leave-one-paper-out
    sizes = d.groupby('paper').size()
    e2 = {}
    for pp in sizes.index:
        te = (d.paper == pp).to_numpy()
        r, pv = spearmanr(
            GradientBoostingRegressor(**HP).fit(X[~te], y[~te]).predict(X[te]), y[te])
        e2[str(pp)] = {'n': int(te.sum()), 'rho': round(float(r), 3),
                       'p': round(float(pv), 4)}

    full = GradientBoostingRegressor(**HP).fit(X, y)
    tag = '' if variant == 'fixed' else f'_{variant}'
    joblib.dump(full, os.path.join(B, 'models', f'{ep.lower()}_head_gbr{tag}.joblib'))

    main_note = ''
    if ep == 'FRAP':
        big = sizes.idxmax()
        idx = np.where((d.paper == big).to_numpy())[0]
        oof_m = np.zeros(len(idx))
        for j, i in enumerate(idx):
            keep = np.arange(len(d)) != i
            oof_m[j] = GradientBoostingRegressor(**HP).fit(X[keep], y[keep]).predict(X[[i]])[0]
        r_main, _ = spearmanr(oof_m, y[idx])
        main_note = (f'; largest paper only (n={int(len(idx))}, '
                     f'in-paper leave-one-out) rho={r_main:.3f}')

    meta = {
        'endpoint': ep,
        'version': ('fixed (frozen for synthesis, 2026-12-18)' if variant == 'fixed'
                    else 'expanded (sensitivity analysis only)'),
        'length_filter': ('none (9 peptides of 11-16 aa retained)' if variant == 'fixed'
                          else '2 <= len <= 10'),
        'target': 'within-paper percentile rank',
        'direction': ('larger value = stronger (reducing power)' if rank_asc
                      else 'smaller value = stronger (uM IC50)'),
        'rank_rule': f'groupby(paper).value.rank(pct=True, ascending={rank_asc})',
        'features': 'comp26',
        'model_hp': HP,
        'model_file': f'{ep.lower()}_head_gbr{tag}.joblib',
        'training_table': ('data/training_data_fixed.csv' if variant == 'fixed'
                           else 'data/training_data_expanded.csv'),
        'n_peptides': int(len(d)), 'n_papers': int(d.paper.nunique()),
        'papers': {str(k): int(v) for k, v in sizes.items()},
        'excluded_papers': ([] if variant == 'fixed' else EXCLUDE[ep]),
        'exclusion_rationale': ('no paper exclusion' if variant == 'fixed' else
                                'three chemically distinct papers with negative '
                                'leave-paper-out correlation excluded'),
        'E1_loo': {'rho': round(float(rho1), 3), 'p_analytic': round(float(p1), 6)},
        'E1_note': 'leave-one-peptide-out' + main_note,
        'E2_leave_paper_out': e2,
        'per_peptide_oof': d[['sequence', 'paper', 'value', 'rank']]
        .assign(oof_pred=oof.round(4)).to_dict('records'),
    }
    if variant == 'fixed':
        meta['sensitivity'] = ('expanded heads (392 rows) give leave-one-out rho '
                               '0.672 (FRAP) / 0.425 (DPPH) / 0.345 (ABTS)')
        meta['note'] = ('release heads: the 1,693-peptide ranking in '
                        'results/walnut_pool_scores.csv is produced from these; '
                        'its top 12 peptides were selected for synthesis')
    else:
        meta['official_note'] = ('the release head set is fixed (347 rows); this '
                                 'expanded set is for sensitivity analysis only')
    with open(os.path.join(B, 'models',
                           f'{ep.lower()}_crosspaper_frozen_{variant}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'[{variant}] {ep}: n={len(d)} papers={d.paper.nunique()} '
          f'E1 rho={rho1:.3f} (p={p1:.2e})')
    return rho1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['fixed', 'expanded'], default='fixed')
    a = ap.parse_args()
    d_all, drop = load(a.variant)
    for ep, asc in [('FRAP', True), ('DPPH', False), ('ABTS', False)]:
        freeze(ep, asc, a.variant, d_all, drop[ep])
    print(f'{a.variant} heads written to models/')


if __name__ == '__main__':
    main()
