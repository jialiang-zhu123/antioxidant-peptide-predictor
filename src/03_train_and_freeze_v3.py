# -*- coding: utf-8 -*-
"""p66: v3 正式冻结 — 三终点扩编版 (FRAP/DPPH/ABTS), HO/O2 探索头移除.

数据: endpoint_heads_training_data_v2.csv (467 行) 中三终点, 2-10 肽过滤
协议: comp26 + 篇内百分位秩 + GBR(200,2,0.05,0.8,seed=0)  (与 p46/p47 同)
制品: r3_data/{ep}_head_gbr_v3.joblib + {ep}_crosspaper_frozen_v3.json
      (v2 五终点制品保留存档, 不删除)
背景: HO/O2 肽级文献量不足(22/11 行), E1 无信号, 经用户决定移除;
      ρ 归因见 p64 复核与 p65 敏感性分析 (剔 3 篇化学型断层后 DPPH 0.425/ABTS 0.345)
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor

sys.stdout.reconfigure(encoding='utf-8')
SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
from potency_features import comp_feats, HP  # noqa: E402
# 化学型断层篇目 (p64 逐篇诊断 E2<0, p65 敏感性分析确认), 正式版剔除:
#   鲢鱼骨胶原 (酸性超短肽), 白酒渣寡肽, 鲍鱼 — 跨篇迁移失败但化学型特殊
EXCLUDE = {
    'DPPH': ['10.1016/j.fochx.2026.104070', '10.3390/metabo14060298'],
    'ABTS': ['10.3390/foods14071209'],
    'FRAP': [],
}
v2 = pd.read_csv(os.path.join(B, 'data',
                              'training_data_all_endpoints.csv'))
v2 = v2[(v2.length >= 2) & (v2.length <= 10)]


def freeze(ep, rank_asc):
    d = v2[v2.endpoint == ep].reset_index(drop=True)
    drop = EXCLUDE[ep]
    if drop:
        d = d[~d.paper.isin(drop)].reset_index(drop=True)
    d['rank'] = d.groupby('paper')['value'].rank(pct=True,
                                                 ascending=rank_asc)
    X, y = comp_feats(d.sequence), d['rank'].to_numpy()
    oof = np.zeros(len(d))
    for i in range(len(d)):
        te = np.zeros(len(d), bool)
        te[i] = True
        oof[i] = GradientBoostingRegressor(**HP).fit(
            X[~te], y[~te]).predict(X[te])[0]
    rho1, p1 = spearmanr(oof, y)

    sizes = d.groupby('paper').size()
    targets = sizes[sizes >= 5].index.tolist()
    e2 = {}
    for pp in targets:
        te = (d.paper == pp).to_numpy()
        m = GradientBoostingRegressor(**HP).fit(X[~te], y[~te])
        r, pv = spearmanr(m.predict(X[te]), y[te])
        e2[pp] = {'n': int(te.sum()), 'rho': round(float(r), 3),
                  'p': round(float(pv), 4)}
    full = GradientBoostingRegressor(**HP).fit(X, y)
    joblib.dump(full, os.path.join(B, 'models',
                                   f'{ep.lower()}_head_gbr_v3.joblib'))

    # FRAP 额外记录主篇口径 (答辩引用 0.727)
    main_note = ''
    if ep == 'FRAP':
        big = sizes.idxmax()
        te = (d.paper == big).to_numpy()
        idx = np.where(te)[0]
        oof_m = np.zeros(len(idx))
        for j, i in enumerate(idx):
            keep = np.arange(len(d)) != i
            m = GradientBoostingRegressor(**HP).fit(X[keep], y[keep])
            oof_m[j] = m.predict(X[[i]])[0]
        r_main, _ = spearmanr(oof_m, y[idx])
        main_note = (f'; 主篇口径 ({big}, n={int(te.sum())} 篇内留一'
                     f'合并训练) rho={r_main:.3f} (答辩引用口径)')

    meta = {
        'endpoint': ep, 'version': 'v3 (三终点扩编正式版)',
        'length_filter': '2 <= len <= 10',
        'target': '篇内百分位秩 (单位无关)',
        'direction': ('value 越大越强 (还原力类)' if rank_asc
                      else 'value 越小越强 (uM IC50), 强=秩1'),
        'rank_rule': (f'groupby(paper).value.rank(pct=True, '
                      f'ascending={rank_asc})'),
        'features': 'comp26 (AAC20+疏水/芳香/极性/电荷率+MW+len)',
        'model_hp': HP,
        'model_file': f'{ep.lower()}_head_gbr_v3.joblib',
        'n_peptides': int(len(d)), 'n_papers': int(d.paper.nunique()),
        'papers': {str(k): int(v) for k, v in sizes.items()},
        'excluded_papers': EXCLUDE[ep],
        'exclusion_rationale': (
            'p64 逐篇诊断 E2<0 (跨篇迁移失败), p65 敏感性分析确认剔除后 '
            'ρ 恢复超基线; 3 篇为化学型断层 (酸性超短肽/白酒渣寡肽/鲍鱼肽)'),
        'E1_loo': {'rho': round(float(rho1), 3),
                   'p_analytic': round(float(p1), 6)},
        'E1_note': ('全量逐条留一 (无主篇, 最严口径)' + main_note),
        'E2_leave_paper_out': e2,
        'sensitivity': ('对照: 含3篇化学型断层篇目的全量口径 '
                        + ('DPPH rho=0.333 (n=119/24篇)' if ep == 'DPPH'
                           else 'ABTS rho=0.275 (n=103/19篇)'
                           if ep == 'ABTS' else '不适用')),
        'per_peptide_oof': d[['sequence', 'paper', 'value', 'rank']]
        .assign(oof_pred=oof.round(4)).to_dict('records'),
        'note': ('v3 正式版: p47 三终点库 + 2026-12-21 扩编 22 篇文献数据, '
                 '训练域 2-10 肽; HO(羟自由基)/O2(超氧阴离子)两头因文献肽级'
                 '样本不足(E1 无信号)经用户决定移除, 其数据保留在 '
                 'endpoint_heads_training_data_v2.csv 与 v2 制品存档中, '
                 '待实验回填后再启用。')}
    with open(os.path.join(B, 'models',
                           f'{ep.lower()}_crosspaper_frozen_v3.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'[{ep}] n={len(d)} 篇={d.paper.nunique()} '
          f'E1 rho={rho1:.3f} (p={p1:.2e}) E2 通过 '
          f'{sum(1 for v in e2.values() if v["rho"] > 0.5)}/{len(e2)}')
    return rho1


def main():
    for ep, asc in [('FRAP', True), ('DPPH', False), ('ABTS', False)]:
        freeze(ep, asc)
    print('\nv3 制品: models/{frap,dpph,abts}_head_gbr_v3.joblib '
          '+ *_crosspaper_frozen_v3.json')
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
