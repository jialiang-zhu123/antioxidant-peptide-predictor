# -*- coding: utf-8 -*-
"""p65: 敏感性分析 — 剔除负 E2 特殊化学型篇目后重算 E1 (2-10 肽口径).

剔除对象 (逐篇诊断定位的跨篇迁移失败篇):
  DPPH: 10.1016/j.fochx.2026.104070 (鲢鱼骨胶原, 酸性超短肽, E2=-0.29)
        10.3390/metabo14060298     (白酒渣寡肽, E2=-0.12)
  ABTS: 10.3390/foods14071209       (鲍鱼, E2=-0.38)
说明: 论文数据保留在训练库中, 本表仅证明 ρ 下降归因, 不改变正式制品。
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
}

v2 = pd.read_csv(os.path.join(B, 'data', 'training_data_all_endpoints.csv'))
v2 = v2[(v2.length >= 2) & (v2.length <= 10)]

for ep, asc, drop in [('DPPH', False, EXCLUDE['DPPH']),
                      ('ABTS', False, EXCLUDE['ABTS'])]:
    for tag, dfa in [('全量', v2[v2.endpoint == ep]),
                     (f'剔除{len(drop)}篇', v2[(v2.endpoint == ep) &
                                              (~v2.paper.isin(drop))])]:
        d = dfa.reset_index(drop=True)
        d['rank'] = d.groupby('paper')['value'].rank(pct=True,
                                                     ascending=asc)
        X, y = comp_feats(d.sequence), d['rank'].to_numpy()
        oof = np.zeros(len(d))
        for i in range(len(d)):
            te = np.zeros(len(d), bool)
            te[i] = True
            oof[i] = GradientBoostingRegressor(**HP).fit(
                X[~te], y[~te]).predict(X[te])[0]
        rho, p = spearmanr(oof, y)
        print(f'[{ep}] {tag:8s} n={len(d):3d} 篇={d.paper.nunique():2d} '
              f'E1 rho={rho:.3f} (p={p:.1e})')
    print()
sys.stdout.flush()
