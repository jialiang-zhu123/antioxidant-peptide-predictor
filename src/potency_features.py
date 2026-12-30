# -*- coding: utf-8 -*-
"""效价排序模型共用模块: comp26 特征与 GBR 超参数.

comp26 = 20 种氨基酸组成比例 + 疏水性比例 + 芳香性比例 + 极性比例
         + 净电荷比例 + 分子量 + 肽长.
目标为篇内百分位秩 (FRAP 升序; DPPH/ABTS 的 IC50 降序).
"""
import numpy as np

AA = list('ACDEFGHIKLMNPQRSTVWY')
MWd = {'A': 71.0788, 'R': 156.1875, 'N': 114.1038, 'D': 115.0886,
       'C': 103.1388, 'E': 129.1155, 'Q': 128.1307, 'G': 57.0519,
       'H': 137.1411, 'I': 113.1594, 'L': 113.1594, 'K': 128.1741,
       'M': 131.1926, 'F': 147.1766, 'P': 97.1167, 'S': 87.0782,
       'T': 101.1051, 'W': 186.2132, 'Y': 163.1760, 'V': 99.1326}
HP = dict(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
          random_state=0)


def comp_feats(seqs):
    X = np.zeros((len(seqs), 26))
    for i, s in enumerate(seqs):
        L = max(len(s), 1)
        for c in s:
            if c in AA:
                X[i, AA.index(c)] += 1
        X[i, :20] /= L
        X[i, 20] = sum(c in 'AVILMFWYPC' for c in s) / L
        X[i, 21] = sum(c in 'FWY' for c in s) / L
        X[i, 22] = sum(c in 'STNQ' for c in s) / L
        X[i, 23] = (s.count('K') + s.count('R') - s.count('D') - s.count('E')) / L
        X[i, 24] = sum(MWd.get(c, 0.0) for c in s) + 18.01528
        X[i, 25] = len(s)
    return X
