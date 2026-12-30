# -*- coding: utf-8 -*-
"""Training-set sensitivity of the potency heads.

Recomputes leave-one-peptide-out Spearman rho under two definitions:

    fixed     data/training_data_fixed.csv, 347 rows
              (FRAP 196 / DPPH 90 / ABTS 61), release heads
    expanded  data/training_data_expanded.csv, 392 rows
              (FRAP 191 / DPPH 106 / ABTS 95), sensitivity heads
    all_2_10  all 2-10 aa rows of training_data_all_endpoints.csv, no paper
              exclusion; shown for DPPH and ABTS to attribute the rho drop
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from potency_features import comp_feats, HP  # noqa: E402

EXCLUDE = {
    'DPPH': ['10.1016/j.fochx.2026.104070', '10.3390/metabo14060298'],
    'ABTS': ['10.3390/foods14071209'],
    'FRAP': [],
}


def loo(d, asc):
    d = d.reset_index(drop=True)
    d['rank'] = d.groupby('paper')['value'].rank(pct=True, ascending=asc)
    X, y = comp_feats(d.sequence), d['rank'].to_numpy()
    oof = np.zeros(len(d))
    for i in range(len(d)):
        te = np.zeros(len(d), bool)
        te[i] = True
        oof[i] = GradientBoostingRegressor(**HP).fit(X[~te], y[~te]).predict(X[te])[0]
    rho, p = spearmanr(oof, y)
    return len(d), d.paper.nunique(), rho, p


def main():
    fixed = pd.read_csv(os.path.join(B, 'data', 'training_data_fixed.csv'))
    expanded = pd.read_csv(os.path.join(B, 'data', 'training_data_expanded.csv'))
    allx = pd.read_csv(os.path.join(B, 'data', 'training_data_all_endpoints.csv'))
    allx = allx[(allx.length >= 2) & (allx.length <= 10)]

    for ep, asc in (('FRAP', True), ('DPPH', False), ('ABTS', False)):
        rows = [('fixed', fixed[fixed.endpoint == ep]),
                ('expanded', expanded[expanded.endpoint == ep])]
        if EXCLUDE[ep]:
            rows.append(('all_2-10', allx[allx.endpoint == ep]))
        for tag, d in rows:
            n, npap, rho, p = loo(d, asc)
            print(f'[{ep}] {tag:8s} n={n:3d} papers={npap:2d} '
                  f'LOO rho={rho:.3f} (p={p:.1e})')
        print()


if __name__ == '__main__':
    main()
