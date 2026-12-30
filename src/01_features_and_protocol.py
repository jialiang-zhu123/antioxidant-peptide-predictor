# -*- coding: utf-8 -*-
"""01: 效价排序模型特征与训练协议 (comp26 + 篇内百分位秩 + GBR).

本文件说明并校验特征定义; 特征函数位于 potency_features.py.
正式训练与制品冻结见 03_train_and_freeze.py (默认 --variant fixed 为官方口径).
"""
import os
import sys

import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from potency_features import AA, MWd, HP, comp_feats  # noqa: E402

FEATURE_NAMES = [f'AAC_{a}' for a in AA] + [
    'hydrophobic_frac', 'aromatic_frac', 'polar_frac', 'net_charge_frac',
    'molecular_weight', 'length']


def main():
    for tag, fn in [('fixed (官方)', 'training_data_fixed.csv'),
                    ('expanded (敏感性分析)', 'training_data_expanded.csv')]:
        df = pd.read_csv(os.path.join(B, 'data', fn))
        X = comp_feats(df.sequence.tolist())
        print(f'特征维度: {X.shape[1]} (comp26)')
        print('特征名:', ', '.join(FEATURE_NAMES))
        print('GBR 超参:', HP)
        print(f'[{tag}] 训练集 {fn}: {len(df)} 行; 终点分布:',
              df.endpoint.value_counts().to_dict())
        assert X.shape[1] == 26 and X.shape[0] == len(df)
    print('特征矩阵校验通过')


if __name__ == '__main__':
    main()
