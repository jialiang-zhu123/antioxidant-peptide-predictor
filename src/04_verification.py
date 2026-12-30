# -*- coding: utf-8 -*-
"""Verify the frozen potency heads against the shipped data.

Checks
    V1  unit conversion, duplicates and sequence validity of the curation table
    V2  leave-one-peptide-out Spearman rho recomputed from data/training_data_fixed.csv
        and compared with the value recorded in *_crosspaper_frozen_fixed.json
    V3  shipped .joblib predictions identical to a full refit on the same table
"""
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
from potency_features import MWd, HP, comp_feats  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')


def mw(seq):
    return sum(MWd[c] for c in seq) + 18.0153


def main():
    cur = pd.read_csv(os.path.join(B, 'data', 'curated_rows_provenance.csv'))
    bad = 0
    for _, r in cur.iterrows():
        if r.unit_raw == 'mg/mL':
            exp = round(r.raw_value / mw(r.sequence) * 1e6, 2)
        elif r.unit_raw == 'mM':
            exp = round(r.raw_value * 1000, 1)
        else:
            exp = r.raw_value
        if abs(exp - r.value) > max(0.05, 0.01 * abs(exp)):
            bad += 1
    print(f'V1a unit conversion: {len(cur)} rows, {bad} mismatches')
    dup = cur.duplicated(subset=['endpoint', 'paper', 'sequence']).sum()
    print(f'V1b duplicate rows: {dup}')
    nc = (~cur.sequence.str.match(r'^[ACDEFGHIKLMNPQRSTVWY]{2,30}$')).sum()
    print(f'V1c invalid sequences: {nc}')

    full = pd.read_csv(os.path.join(B, 'data', 'training_data_fixed.csv'))
    for ep, asc in [('FRAP', True), ('DPPH', False), ('ABTS', False)]:
        d = full[full.endpoint == ep].reset_index(drop=True)
        meta = json.load(open(os.path.join(
            B, 'models', f'{ep.lower()}_crosspaper_frozen_fixed.json'),
            encoding='utf-8'))
        d['rank'] = d.groupby('paper')['value'].rank(pct=True, ascending=asc)
        X, y = comp_feats(d.sequence), d['rank'].to_numpy()
        # V2
        oof = np.zeros(len(d))
        for i in range(len(d)):
            te = np.zeros(len(d), bool)
            te[i] = True
            oof[i] = GradientBoostingRegressor(**HP).fit(X[~te], y[~te]).predict(X[te])[0]
        rho_loo = spearmanr(oof, y)[0]
        rho_doc = meta['E1_loo']['rho']
        # V3
        job = joblib.load(os.path.join(B, 'models',
                                       f'{ep.lower()}_head_gbr.joblib'))
        refit = GradientBoostingRegressor(**HP).fit(X, y)
        maxdiff = float(np.max(np.abs(job.predict(X) - refit.predict(X))))
        print(f'[{ep}] n={len(d)} papers={d.paper.nunique()} '
              f'LOO rho={rho_loo:.3f} (json {rho_doc}) '
              f'joblib-refit maxdiff={maxdiff:.3e}')
        assert len(d) == meta['n_peptides']
        assert d.paper.nunique() == meta['n_papers']
        assert abs(rho_loo - rho_doc) < 0.005, (ep, rho_loo, rho_doc)
        assert maxdiff < 1e-6, (ep, maxdiff)
    print('all checks passed')


if __name__ == '__main__':
    main()
