# -*- coding: utf-8 -*-
"""04: 效价模型核验 — 单位换算、秩方向与冻结指标复现.

读取 data/ 与 models/ 下已冻结制品, 重算 E1 留一 Spearman 相关系数,
与冻结 JSON 中的记录逐项比对.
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
    cur = pd.read_csv(os.path.join(B, 'data',
                                   'curated_rows_provenance.csv'))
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
    print(f'V1a 单位换算复核: {len(cur)} 行, 异常 {bad} 条')
    dup = cur.duplicated(subset=['endpoint', 'paper', 'sequence']).sum()
    print(f'V1b 组内查重: 重复 {dup} 条')
    nc = (~cur.sequence.str.match(r'^[ACDEFGHIKLMNPQRSTVWY]{2,30}$')).sum()
    print(f'V1c 序列合法: 非法 {nc} 条')

    full = pd.read_csv(os.path.join(B, 'data',
                                    'training_data_all_endpoints.csv'))
    full = full[(full.length >= 2) & (full.length <= 10)]
    for ep, asc in [('FRAP', True), ('DPPH', False), ('ABTS', False)]:
        d = full[full.endpoint == ep].reset_index(drop=True)
        meta = json.load(open(os.path.join(
            B, 'models', f'{ep.lower()}_crosspaper_frozen_v3.json'),
            encoding='utf-8'))
        d = d[~d.paper.isin(meta.get('excluded_papers', []))].reset_index(drop=True)
        d['rank'] = d.groupby('paper')['value'].rank(pct=True, ascending=asc)
        X, y = comp_feats(d.sequence), d['rank'].to_numpy()
        m = joblib.load(os.path.join(B, 'models',
                                     f'{ep.lower()}_head_gbr_v3.joblib'))
        # 冻结模型为全量拟合; 另重算逐条留一 E1 与元数据对照
        oof = np.zeros(len(d))
        for i in range(len(d)):
            te = np.zeros(len(d), bool)
            te[i] = True
            oof[i] = GradientBoostingRegressor(**HP).fit(
                X[~te], y[~te]).predict(X[te])[0]
        rho_loo = spearmanr(oof, y)[0]
        rho_doc = meta['E1_loo']['rho']
        print(f'[{ep}] n={len(d)} 重算 E1 LOO rho={rho_loo:.3f} '
              f'元数据 rho={rho_doc}')
        assert len(d) == meta['n_peptides']
        assert abs(rho_loo - rho_doc) < 0.005, (ep, rho_loo, rho_doc)
    print('核验完成')


if __name__ == '__main__':
    main()
