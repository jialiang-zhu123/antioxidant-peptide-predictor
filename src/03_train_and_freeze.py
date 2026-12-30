# -*- coding: utf-8 -*-
"""03: 效价头训练与冻结 — 三终点 (FRAP / DPPH / ABTS).

两个口径 (默认 fixed, 即论文与送合成使用的官方口径):

  fixed (官方, 2026-12-18 送合成冻结版)
      数据: data/training_data_fixed.csv   (347 行: FRAP 196 / DPPH 90 / ABTS 61)
      预处理: 不施加长度过滤, 不做跨篇剔除
      制品: models/{ep}_head_gbr.joblib + models/{ep}_crosspaper_frozen_fixed.json

  expanded (扩编版 v3, 仅用于敏感性分析)
      数据: data/training_data_expanded.csv (392 行), 自 data/training_data_all_endpoints.csv
            (467 行) 取三终点 -> 2<=len<=10 过滤 -> 剔除 3 篇化学型断层篇目
      制品: models/{ep}_head_gbr_expanded.joblib + models/{ep}_crosspaper_frozen_expanded.json

协议 (两口径相同): comp26 特征 + 篇内百分位秩 (FRAP 升序; DPPH/ABTS 的 IC50 降序)
                  + GradientBoostingRegressor(200, max_depth=2, lr=0.05, subsample=0.8, seed=0)

用法: python src/03_train_and_freeze.py [--variant fixed|expanded]
"""
import argparse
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
from potency_features import HP, comp_feats  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')

# expanded 口径剔除的 3 篇化学型断层论文 (逐篇诊断 E2<0, 敏感性分析见 05)
EXCLUDE = {
    'DPPH': ['10.1016/j.fochx.2026.104070', '10.3390/metabo14060298'],
    'ABTS': ['10.3390/foods14071209'],
    'FRAP': [],
}


def load(variant):
    if variant == 'fixed':
        d = pd.read_csv(os.path.join(B, 'data', 'training_data_fixed.csv'))
        return d, {k: [] for k in ('FRAP', 'DPPH', 'ABTS')}
    allx = pd.read_csv(os.path.join(B, 'data', 'training_data_all_endpoints.csv'))
    allx = allx[(allx.length >= 2) & (allx.length <= 10)]
    allx = allx[allx.endpoint.isin(['FRAP', 'DPPH', 'ABTS'])]
    # 与随仓库分发的 expanded 训练表逐行核对 (防止上游改动造成口径漂移)
    ref = pd.read_csv(os.path.join(B, 'data', 'training_data_expanded.csv'))
    cols = ['endpoint', 'paper', 'sequence', 'value']
    chk = ref[cols].merge(allx[cols].drop_duplicates(), on=cols, how='left',
                          indicator=True)
    assert (chk['_merge'] == 'both').all(), 'expanded 训练表与重算结果不一致'
    return allx, EXCLUDE


def freeze(ep, rank_asc, variant, d_all, drop):
    d = d_all[d_all.endpoint == ep].reset_index(drop=True)
    if drop:
        d = d[~d.paper.isin(drop)].reset_index(drop=True)
    d['rank'] = d.groupby('paper')['value'].rank(pct=True, ascending=rank_asc)
    X, y = comp_feats(d.sequence), d['rank'].to_numpy()

    # E1: 全量逐条留一
    oof = np.zeros(len(d))
    for i in range(len(d)):
        te = np.zeros(len(d), bool)
        te[i] = True
        oof[i] = GradientBoostingRegressor(**HP).fit(X[~te], y[~te]).predict(X[te])[0]
    rho1, p1 = spearmanr(oof, y)

    # E2: 留一篇
    sizes = d.groupby('paper').size()
    e2 = {}
    for pp in sizes.index:
        te = (d.paper == pp).to_numpy()
        r, pv = spearmanr(
            GradientBoostingRegressor(**HP).fit(X[~te], y[~te]).predict(X[te]), y[te])
        e2[str(pp)] = {'n': int(te.sum()), 'rho': round(float(r), 3),
                       'p': round(float(pv), 4)}

    full = GradientBoostingRegressor(**HP).fit(X, y)
    tag = '' if variant == 'fixed' else f'_{variant}'
    job = os.path.join(B, 'models', f'{ep.lower()}_head_gbr{tag}.joblib')
    joblib.dump(full, job)

    main_note = ''
    if ep == 'FRAP':
        big = sizes.idxmax()
        idx = np.where((d.paper == big).to_numpy())[0]
        oof_m = np.zeros(len(idx))
        for j, i in enumerate(idx):
            keep = np.arange(len(d)) != i
            oof_m[j] = GradientBoostingRegressor(**HP).fit(X[keep], y[keep]).predict(X[[i]])[0]
        r_main, _ = spearmanr(oof_m, y[idx])
        main_note = (f'; 主篇口径 ({big}, n={int(len(idx))} 篇内留一合并训练) '
                     f'rho={r_main:.3f}')

    if variant == 'fixed':
        meta = {
            'endpoint': ep,
            'version': 'fixed (2026-12-18 送合成冻结版; 官方口径)',
            'length_filter': ('无 (未施加长度过滤: 训练表含 9 行 11-16 aa 肽; '
                              '与现存冻结 joblib 一致)'),
            'target': '篇内百分位秩 (单位无关)',
            'direction': ('value 越大越强 (还原力类)' if rank_asc
                          else 'value 越小越强 (uM IC50), 强=秩1'),
            'rank_rule': f'groupby(paper).value.rank(pct=True, ascending={rank_asc})',
            'features': 'comp26 (AAC20+疏水/芳香/极性/电荷率+MW+len)',
            'model_hp': HP,
            'model_file': f'{ep.lower()}_head_gbr.joblib',
            'training_table': 'data/training_data_fixed.csv',
            'n_peptides': int(len(d)), 'n_papers': int(d.paper.nunique()),
            'papers': {str(k): int(v) for k, v in sizes.items()},
            'excluded_papers': [],
            'exclusion_rationale': ('送合成冻结版不含跨篇剔除; 2026-12-21 扩编版 '
                                    '(expanded, 392 行) 剔除 3 篇化学型断层篇目, 见 '
                                    '*_crosspaper_frozen_expanded.json'),
            'E1_loo': {'rho': round(float(rho1), 3), 'p_analytic': round(float(p1), 6)},
            'E1_note': '全量逐条留一 (无主篇, 最严口径)' + main_note,
            'E2_leave_paper_out': e2,
            'sensitivity': ('扩编版 expanded (392 行: FRAP 191/4篇, DPPH 106/22篇, '
                            'ABTS 95/18篇) LOO rho = 0.672 / 0.425 / 0.345; '
                            '仅作敏感性分析, 非送合成/官方口径'),
            'per_peptide_oof': d[['sequence', 'paper', 'value', 'rank']]
            .assign(oof_pred=oof.round(4)).to_dict('records'),
            'note': ('fixed 版: 2026-12-18 训练并冻结 (官方口径); 该版对 1,693 条核桃池'
                     '全量打分 (results/walnut_pool_scores.csv) 所得 reco top-12 即送合成'
                     ' 的 12 条。2026-12-21 的扩编头 (expanded) 只用于敏感性分析。'),
        }
    else:
        meta = {
            'endpoint': ep,
            'version': 'expanded (v3 三终点扩编版; 仅敏感性分析, 非官方口径)',
            'length_filter': '2 <= len <= 10',
            'target': '篇内百分位秩 (单位无关)',
            'direction': ('value 越大越强 (还原力类)' if rank_asc
                          else 'value 越小越强 (uM IC50), 强=秩1'),
            'rank_rule': f'groupby(paper).value.rank(pct=True, ascending={rank_asc})',
            'features': 'comp26 (AAC20+疏水/芳香/极性/电荷率+MW+len)',
            'model_hp': HP,
            'model_file': f'{ep.lower()}_head_gbr_expanded.joblib',
            'training_table': 'data/training_data_expanded.csv',
            'n_peptides': int(len(d)), 'n_papers': int(d.paper.nunique()),
            'papers': {str(k): int(v) for k, v in sizes.items()},
            'excluded_papers': EXCLUDE[ep],
            'exclusion_rationale': ('扩编版剔 3 篇化学型断层论文 (逐篇诊断 E2<0): '
                                    '鲢鱼骨胶原酸性超短肽 / 白酒渣寡肽 / 鲍鱼肽'),
            'E1_loo': {'rho': round(float(rho1), 3), 'p_analytic': round(float(p1), 6)},
            'E1_note': '全量逐条留一 (无主篇, 最严口径)' + main_note,
            'E2_leave_paper_out': e2,
            'official_note': ('官方/送合成口径为 fixed 版 (347 行) — 见 '
                              '*_crosspaper_frozen_fixed.json; 本扩编版仅用于敏感性分析'),
            'per_peptide_oof': d[['sequence', 'paper', 'value', 'rank']]
            .assign(oof_pred=oof.round(4)).to_dict('records'),
        }
    with open(os.path.join(B, 'models',
                           f'{ep.lower()}_crosspaper_frozen_{variant}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'[{variant}] {ep}: n={len(d)} 篇={d.paper.nunique()} '
          f'E1 rho={rho1:.3f} (p={p1:.2e})')
    return rho1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['fixed', 'expanded'], default='fixed')
    a = ap.parse_args()
    d_all, drop = load(a.variant)
    for ep, asc in [('FRAP', True), ('DPPH', False), ('ABTS', False)]:
        freeze(ep, asc, a.variant, d_all, drop[ep])
    print(f'\n{a.variant} 制品已写出: models/{{frap,dpph,abts}}_head_gbr'
          f'{"_expanded" if a.variant == "expanded" else ""}.joblib + 冻结 JSON')


if __name__ == '__main__':
    main()
