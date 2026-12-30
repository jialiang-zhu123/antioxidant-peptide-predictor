# -*- coding: utf-8 -*-
"""05: 敏感性分析 — 效价头训练集定义的两种口径对照.

口径 A  fixed (官方, 送合成冻结版): data/training_data_fixed.csv
        347 行 (FRAP 196/4 篇, DPPH 90/14 篇, ABTS 61/9 篇); 不设长度过滤, 不剔篇。
口径 B  expanded (扩编版 v3, 仅敏感性分析): 自 training_data_all_endpoints.csv 取三终点,
        2<=len<=10 过滤 + 剔 3 篇化学型断层论文 ->
        392 行 (FRAP 191/4 篇, DPPH 106/22 篇, ABTS 95/18 篇)。
        剔除篇目 (逐篇诊断 E2<0):
          DPPH: 10.1016/j.fochx.2026.104070 (鲢鱼骨胶原, 酸性超短肽)
                10.3390/metabo14060298     (白酒渣寡肽)
          ABTS: 10.3390/foods14071209       (鲍鱼)

本脚本对两种口径分别重算逐条留一 E1 Spearman rho, 用于说明主要结论对训练集定义的
敏感程度 (论文 Table 1 的 sensitivity 列 / §3.9)。官方制品不因本表而改变。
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


def loo(d):
    d = d.reset_index(drop=True)
    d['rank'] = d.groupby('paper')['value'].rank(pct=True, ascending=(d.endpoint.iloc[0] == 'FRAP'))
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

    for ep in ('FRAP', 'DPPH', 'ABTS'):
        rows = [('fixed   ', fixed[fixed.endpoint == ep]),
                ('expanded', expanded[expanded.endpoint == ep])]
        if EXCLUDE[ep]:  # 未剔篇的 2-10 全量口径: 用于说明 rho 下降归因
            rows.append(('全量2-10不剔篇', allx[allx.endpoint == ep]))
        for tag, d in rows:
            n, npap, rho, p = loo(d)
            print(f'[{ep}] {tag:8s} n={n:3d} 篇={npap:2d} '
                  f'E1 LOO rho={rho:.3f} (p={p:.1e})')
        print()


if __name__ == '__main__':
    main()
