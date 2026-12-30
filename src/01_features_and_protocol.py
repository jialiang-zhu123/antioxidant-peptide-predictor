# -*- coding: utf-8 -*-
"""Check the comp26 feature definition and the GBR training protocol."""
import os
import sys

import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from potency_features import AA, HP, comp_feats  # noqa: E402

FEATURE_NAMES = [f'AAC_{a}' for a in AA] + [
    'hydrophobic_frac', 'aromatic_frac', 'polar_frac', 'net_charge_frac',
    'molecular_weight', 'length']


def main():
    for tag, fn in [('fixed', 'training_data_fixed.csv'),
                    ('expanded', 'training_data_expanded.csv')]:
        df = pd.read_csv(os.path.join(B, 'data', fn))
        X = comp_feats(df.sequence.tolist())
        print(f'{tag}: {fn}, {len(df)} rows, '
              f'endpoints {df.endpoint.value_counts().to_dict()}')
        assert X.shape[1] == 26 and X.shape[0] == len(df)
    print(f'features ({len(FEATURE_NAMES)}): ' + ', '.join(FEATURE_NAMES))
    print('GBR params:', HP)
    print('feature matrix check passed')


if __name__ == '__main__':
    main()
