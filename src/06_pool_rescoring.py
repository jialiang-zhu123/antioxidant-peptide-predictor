# -*- coding: utf-8 -*-
"""Score the walnut peptide pool with the three-layer fusion scheme.

Inputs
    models/discovery/walnut_scores_{base,pu,pu_mmd}.csv
        discovery-layer scores per arm (5-fold mean); each file also carries the
        conformal p-value and the known_active flag of every sequence.
    models/{frap,dpph,abts}_head_gbr*.joblib
        endpoint potency heads.

Outputs
    results/walnut_pool_scores.csv            default (release heads)
    results/walnut_pool_scores_expanded.csv   with --variant expanded

Scoring
    disc      = 0.6*score_base + 0.2*score_pu + 0.2*score_pu_mmd
    main_rank = tier0 (W/Y): max(DPPH, ABTS)
                tier1 (C/H): FRAP
                tier2      : mean(FRAP, DPPH, ABTS)
    reco      = 0.45*disc + 0.35*main_rank + 0.20*tier_weight
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from potency_features import comp_feats  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')

# peptides already reported or used in earlier experimental batches
OCCUPIED = {'GPRPPV', 'AGEEIPAA', 'PHHDPPARNL', 'FGPRPPVS', 'PPGV', 'LTPAL',
            'LGPGL', 'EEDSGAEEL', 'PLPVL', 'PSPGW',
            'WHP', 'GHH', 'HGY', 'GHHF', 'YPYLR', 'EGPY'}


def main():
    ap = argparse.ArgumentParser(
        description='Fuse discovery scores with potency ranks.')
    ap.add_argument('--variant', choices=['fixed', 'expanded'], default='fixed',
                    help='fixed: release heads (default); '
                         'expanded: expanded head set, sensitivity analysis only')
    a = ap.parse_args()
    tag = '' if a.variant == 'fixed' else '_expanded'

    frames = {}
    for arm in ('base', 'pu', 'pu_mmd'):
        frames[arm] = pd.read_csv(os.path.join(
            B, 'models', 'discovery', f'walnut_scores_{arm}.csv')
        ).set_index('sequence')
    seqs = frames['base'].index.tolist()
    df = pd.DataFrame({'sequence': seqs,
                       'length': frames['base'].loc[seqs, 'length'].to_numpy()})
    for arm in ('base', 'pu', 'pu_mmd'):
        df[f's_{arm}'] = frames[arm].loc[seqs, f'score_{arm}'].to_numpy()
        df[f'conf_p_{arm}'] = frames[arm].loc[seqs, 'conformal_p'].to_numpy()
    df['disc'] = (0.6 * df.s_base + 0.2 * df.s_pu + 0.2 * df.s_pu_mmd).round(4)
    df['conf_p_mean'] = df[[c for c in df.columns
                            if c.startswith('conf_p')]].mean(axis=1).round(4)
    df['known_active'] = frames['base'].loc[seqs, 'known_active'].to_numpy()
    df['tier'] = ['tier0 (W/Y)' if ('W' in s or 'Y' in s)
                  else ('tier1 (C/H)' if ('C' in s or 'H' in s) else 'tier2')
                  for s in seqs]

    X = comp_feats(seqs)
    for ep in ('FRAP', 'DPPH', 'ABTS'):
        m = joblib.load(os.path.join(B, 'models',
                                     f'{ep.lower()}_head_gbr{tag}.joblib'))
        df[f'{ep.lower()}_rank'] = np.clip(m.predict(X), 0, 1).round(3)

    df['main_rank'] = np.where(
        df.tier == 'tier0 (W/Y)', df[['dpph_rank', 'abts_rank']].max(axis=1),
        np.where(df.tier == 'tier1 (C/H)', df.frap_rank,
                 df[['frap_rank', 'dpph_rank', 'abts_rank']].mean(axis=1)))
    tier_w = df.tier.map({'tier0 (W/Y)': 1.0, 'tier1 (C/H)': 0.6,
                          'tier2': 0.2})
    df['reco'] = (0.45 * df.disc + 0.35 * df.main_rank + 0.2 * tier_w).round(4)
    df['occupied'] = df.sequence.isin(OCCUPIED)

    out = df.sort_values('reco', ascending=False).reset_index(drop=True)
    out.insert(0, 'rank', np.arange(1, len(out) + 1))
    cols = ['rank', 'sequence', 'length', 'tier', 'disc', 'conf_p_mean',
            'frap_rank', 'dpph_rank', 'abts_rank', 'main_rank', 'reco',
            'known_active', 'occupied']
    out_path = os.path.join(B, 'results',
                            f'walnut_pool_scores{tag}.csv')
    out[cols].to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'wrote {len(out)} rows -> {os.path.relpath(out_path, B)}')
    print(out[cols].head(12).to_string(index=False))


if __name__ == '__main__':
    main()
