#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sota_stack_build.py — 统一特征库（PU 管线候选打分版）

把所有参与 TA-GNN-PU 管线的肽集合编码成同一份特征矩阵，落盘缓存：
  ESM-2 650M 冻结权重 mean-pool (1280)
  SeqV5 (3075) / CVoCA (336) / 拓扑 (32)

集合（与 tagnn_pu_retrain_v3.py 对齐）：
  aopp_train_pos / aopp_train_neg / aopp_test_pos / aopp_test_neg  (aob_total_3022.xlsx)
  extra_pos_v3  (train_expand_lit506.csv 清洗: 去 AOPP 去核桃)
  anox_pos      (amp_data/antioxidant_peptides.csv 38 条)
  anox_random   (AOPP train neg 随机抽 500 条，作检索负参照)
  t9_pos / t9_neg  (空集，T9 已废弃)
  walnut        (酶解肽候选池 2-10aa，已知活性肽同时也在 aopp set 里)
  gsh_gssg      (GSH + GSSG)

seq_index.csv 设计：同一 seq_id 可多行（不同 set 标签）——核桃池里的已知活性肽
同时归属于它的原 aopp set 和 walnut set，保证 ids('walnut') 能取到所有核桃池序列。

产物：data/discovery/seq_index.csv, data/discovery/features.npz
"""
import os
import sys
import time
import glob

import numpy as np
import pandas as pd
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
D = os.path.join(B, 'data', 'discovery')
OUT = D
os.makedirs(OUT, exist_ok=True)
AA20 = set('ACDEFGHIKLMNPQRSTVWY')
RANDOM_SEED = 42


def log(msg):
    print(msg, flush=True)


def clean(seqs):
    out = []
    for s in seqs:
        s = str(s).strip().upper()
        if 2 <= len(s) <= 30 and set(s) <= AA20:
            out.append(s)
    return out


def extract_walnut_from_predict_input():
    """从推理脚本版本的酶解肽 Excel 提取 2-10aa 候选池（去重）。"""
    inp = pd.read_csv(os.path.join(D, 'walnut_pool_2_10aa_1693.csv'))
    pool = [str(s).strip().upper() for s in inp.sequence.dropna()]
    log(f'  核桃候选池 2-10aa: {len(pool)} 条')
    return pool


def main():
    t_start = time.time()
    log('=' * 60)
    log('sota_stack_build — PU 管线候选打分版')
    log('=' * 60)

    # ---------- 1. AOPP 3022 ----------
    sets = {}
    aopp = pd.read_excel(os.path.join(D, 'aob_total_3022.xlsx'))
    aopp['Sequence'] = aopp['Sequence'].astype(str).str.strip().str.upper()
    sets['aopp_train_pos'] = clean(aopp[(aopp.Split == 'train') & (aopp.Label == 1)]['Sequence'])
    sets['aopp_train_neg'] = clean(aopp[(aopp.Split == 'train') & (aopp.Label == 0)]['Sequence'])
    sets['aopp_test_pos'] = clean(aopp[(aopp.Split == 'test') & (aopp.Label == 1)]['Sequence'])
    sets['aopp_test_neg'] = clean(aopp[(aopp.Split == 'test') & (aopp.Label == 0)]['Sequence'])
    aopp_all = set(aopp.Sequence)
    log(f'AOPP: pos_train={len(sets["aopp_train_pos"])}, neg_train={len(sets["aopp_train_neg"])}, '
        f'pos_test={len(sets["aopp_test_pos"])}, neg_test={len(sets["aopp_test_neg"])}')

    # ---------- 2. 核桃候选池 ----------
    walnut_pool = extract_walnut_from_predict_input()
    walnut_set = set(walnut_pool)
    walnut_known = walnut_set & aopp_all  # 已知活性肽（同时在 aopp set 和 walnut）
    walnut_pure = [s for s in walnut_pool if s not in aopp_all]
    log(f'核桃池: 纯目标域 {len(walnut_pure)} + 已知活性 {len(walnut_known)} = {len(walnut_pool)}')

    # ---------- 3. 扩编正例 (extra_pos_v3) ----------
    extra_df = pd.read_csv(os.path.join(D, 'train_expand_lit506.csv'))
    extra_df['Sequence'] = extra_df.Sequence.astype(str).str.strip().str.upper()
    extra_all = clean(extra_df.Sequence)
    extra_all = [s for s in extra_all if s not in aopp_all]          # 去 AOPP 重合
    extra_overlap_walnut = [s for s in extra_all if s in walnut_set]  # 与核桃池重合 18 条
    extra_clean = [s for s in extra_all if s not in walnut_set]       # 去掉这 18 条
    sets['extra_pos_v3'] = extra_clean
    log(f'扩编正例: 原始 {len(extra_df)} → 合格 {len(clean(extra_df.Sequence))} → '
        f'去 AOPP {len(extra_clean) + len(extra_overlap_walnut) + len([s for s in extra_df.Sequence if s not in set(clean(extra_df.Sequence))])} '
        f'→ 去核桃重合 {len(extra_overlap_walnut)} → 最终 {len(extra_clean)}')
    if extra_overlap_walnut:
        log(f'  核桃重合样本: {extra_overlap_walnut[:5]}')

    # ---------- 4. AnOx ----------
    amp_path = os.path.join(D, 'amp_data_antioxidant_peptides.csv')
    if os.path.exists(amp_path):
        amp = pd.read_csv(amp_path)
        amp['sequence'] = amp.sequence.astype(str).str.strip().str.upper()
        sets['anox_pos'] = clean(amp[amp.label == 1]['sequence'])
    else:
        sets['anox_pos'] = []
        log('WARNING: amp_data 不存在, anox_pos 设为空')

    # anox_random: 从 AOPP train neg 抽 500 条作检索负参照
    rng = np.random.RandomState(RANDOM_SEED)
    neg_pool = sets['aopp_train_neg']
    n_rand = min(500, len(neg_pool))
    sets['anox_random'] = [neg_pool[i] for i in rng.choice(len(neg_pool), size=n_rand, replace=False)]

    # ---------- 5. T9 (废弃) ----------
    sets['t9_pos'] = []
    sets['t9_neg'] = []

    # ---------- 6. walnut (含已知活性肽，已知活性肽会同时出现) ----------
    sets['walnut'] = walnut_pool  # 完整 1733 条，已知活性肽同时也在 aopp set

    # ---------- 7. GSH/GSSG ----------
    sets['gsh_gssg'] = ['GSH', 'GSSG']

    for k, v in sets.items():
        log(f'  {k:<18} {len(v)}')

    # ---------- 构建全局索引 ----------
    all_seqs = set()
    for v in sets.values():
        all_seqs.update(v)
    seqs_sorted = sorted(all_seqs)
    idx_map = {s: i for i, s in enumerate(seqs_sorted)}
    log(f'\n唯一序列 {len(seqs_sorted)} 条')

    # seq_index.csv: 同一 seq_id 可多行（多 set 归属）
    rows = []
    for set_name, seqs in sets.items():
        for s in seqs:
            rows.append({'seq_id': idx_map[s], 'sequence': s, 'set': set_name})
    meta = pd.DataFrame(rows)
    meta_path = os.path.join(OUT, 'seq_index.csv')
    meta.to_csv(meta_path, index=False, encoding='utf-8-sig')
    log(f'seq_index.csv: {len(meta)} 行 (含多 set 归属)')

    # ---------- 8. ESM-2 650M 冻结 embedding ----------
    log('\n[ESM] 加载 esm2_t33_650M_UR50D ...')
    t0 = time.time()
    esm, alphabet = torch.hub.load('facebookresearch/esm:main', 'esm2_t33_650M_UR50D',
                                   trust_repo=True)
    esm.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    esm = esm.to(device)
    bc = alphabet.get_batch_converter()
    layer = esm.num_layers
    log(f'  设备 {device}, 层 {layer}, 用时 {time.time()-t0:.1f}s')

    emb = np.zeros((len(seqs_sorted), 1280), dtype=np.float32)
    bs = 64
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(seqs_sorted), bs):
            chunk = seqs_sorted[i:i + bs]
            _, _, toks = bc([(str(j), s) for j, s in enumerate(chunk)])
            toks = toks.to(device)
            reps = esm(toks, repr_layers=[layer], return_contacts=False)['representations'][layer]
            mask = ((toks != alphabet.padding_idx) & (toks != alphabet.cls_idx)
                    & (toks != alphabet.eos_idx))
            reps = reps * mask.unsqueeze(-1)
            emb[i:i + len(chunk)] = (reps.sum(1)
                                     / mask.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            done = min(i + bs, len(seqs_sorted))
            elapsed = time.time() - t0
            if (i // bs) % 10 == 0 or done == len(seqs_sorted):
                log(f'  ESM {done}/{len(seqs_sorted)}  {elapsed:.0f}s ({done/elapsed:.1f} seq/s)')
    log(f'  ESM 完成 {time.time()-t0:.1f}s')
    del esm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------- 9. 手工特征 ----------
    log('\n[手工] 加载 train_paper_v5 特征提取器 ...')
    sys.path.insert(0, B)
    from tagnn_v5_model import (seq_to_graph, extract_topo_features,
                                extract_sequence_features_v5, extract_cvoca)
    log('  OK')

    t0 = time.time()
    seqf = np.zeros((len(seqs_sorted), 3075), dtype=np.float32)
    cvoca = np.zeros((len(seqs_sorted), 336), dtype=np.float32)
    topo = np.zeros((len(seqs_sorted), 32), dtype=np.float32)
    for i, s in enumerate(seqs_sorted):
        seqf[i] = extract_sequence_features_v5(s)
        cvoca[i] = extract_cvoca(s, max_gap=5)
        g, mol = seq_to_graph(s, label=float('nan'))
        if mol is not None:
            topo[i] = extract_topo_features(mol, s)
        if (i + 1) % 1000 == 0 or (i + 1) == len(seqs_sorted):
            log(f'  手工 {i+1}/{len(seqs_sorted)}  {time.time()-t0:.0f}s')
    log(f'  手工完成 {time.time()-t0:.1f}s')

    # ---------- 10. 写出 ----------
    payload = {
        'esm': emb,
        'lengths': np.array([len(s) for s in seqs_sorted], dtype=np.int64),
        'seqf': seqf,
        'cvoca': cvoca,
        'topo': topo,
    }
    feat_path = os.path.join(OUT, 'features.npz')
    tmp = os.path.join(OUT, 'features_tmp')
    np.savez_compressed(tmp, **payload)          # savez_compressed 自动加 .npz
    os.replace(tmp + '.npz', feat_path)
    log(f"\n[写出] {feat_path}")
    log(f"  esm={emb.shape}, seqf={seqf.shape}, cvoca={cvoca.shape}, topo={topo.shape}")

    # 断言：行数一致
    z = np.load(feat_path)
    assert z['esm'].shape[0] == len(seqs_sorted), 'ESM 行数 ≠ 序列数'
    log('ASSERT OK')

    log(f'\n总用时: {time.time() - t_start:.1f}s')
    log('done.')


if __name__ == '__main__':
    main()
