# -*- coding: utf-8 -*-
"""13: 用冻结的判别模型 (base / pu / pu_mmd 三臂 × 5 折) 对任意候选肽池打分.

用法:
  python 13_score_discovery_pool.py \
      --input data/discovery/five_enzyme_pool_2_20aa_2634.csv \
      --seq-col peptide --out results/discovery_pool_scores.csv

输入: 含肽序列列的 CSV.
输出: 每条肽的三臂分数、判别分 disc = 0.6*base + 0.2*pu + 0.2*pu_mmd、
      三臂保形 p 值及均值.

说明:
  - 特征提取口径与 10_build_feature_library.py 完全一致 (ESM-2 650M mean-pool
    1280 + SeqV5 3075 + 拓扑 32 + AnOx/扩编文献 kNN 检索 4 维).
  - 折划分、逐折标准化、检索参照集与训练时逐位一致, 并校验 15 个 checkpoint
    的 sha256 与 models/discovery/report.json 相符.
  - 15 个 checkpoint (~316 MB) 未随仓库分发, 需先运行 12_train_discovery_pu_mmd.py
    重新生成到 models/discovery/checkpoints/, 或从 Release/Zenodo 下载后放入该目录.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Batch

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
D = os.path.join(B, 'data', 'discovery')
PU_DIR = os.path.join(B, 'models', 'discovery')
CKPT = os.path.join(PU_DIR, 'checkpoints')

from tagnn_v5_model import (TAGNNV5, seq_to_graph, extract_topo_features,  # noqa: E402
                            extract_sequence_features_v5)

ARMS = ['base', 'pu', 'pu_mmd']
SEED = 42
FOLDS = 5
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_SEQ_LEN = 100
AA_TO_IDX = {a: i for i, a in enumerate('ACDEFGHIKLMNPQRSTVWY')}
PAD = 20
BS = 128


def log(m):
    print(m, flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(blk)
    return h.hexdigest()


def load_all():
    """加载特征库并注入 231 条干净扩编正例 (与 12 训练脚本一致)."""
    meta = pd.read_csv(os.path.join(D, 'seq_index.csv'))
    uniq = meta.drop_duplicates('seq_id').sort_values('seq_id').reset_index(drop=True)
    z = np.load(os.path.join(D, 'features.npz'))
    assert len(uniq) == len(z['esm'])
    seqs = uniq.sequence.tolist()

    def ids(name):
        return np.unique(meta.loc[meta.set == name, 'seq_id'].to_numpy()).astype(int)

    S = {k: ids(k) for k in ('aopp_train_pos', 'aopp_train_neg', 'aopp_test_pos',
                             'aopp_test_neg', 'anox_pos', 'anox_random',
                             'walnut')}
    ce = np.load(os.path.join(D, 'clean_extra_features.npz'), allow_pickle=True)
    ex_seqs = [str(x) for x in ce['seqs']]
    assert not (set(ex_seqs) & set(seqs))
    n0 = len(seqs)
    ex_ids = np.arange(n0, n0 + len(ex_seqs), dtype=int)
    seqs = seqs + ex_seqs
    z = {'esm': np.vstack([z['esm'], ce['esm'].astype(np.float32)]),
         'seqf': np.vstack([z['seqf'], ce['seqf'].astype(np.float32)]),
         'topo': np.vstack([z['topo'], ce['topo'].astype(np.float32)]),
         'lengths': np.concatenate([z['lengths'], ce['lengths'].astype(np.int64)])}
    S['extra_pos_v3'] = ex_ids
    return seqs, z, S


def esm_frozen_embed(seqs_new, cache_path):
    """ESM-2 650M 冻结权重 mean-pool (1280 维)."""
    if cache_path and os.path.exists(cache_path):
        with np.load(cache_path, allow_pickle=False) as z:
            if [str(s) for s in z['seqs']] == list(seqs_new):
                log(f'[缓存] ESM 命中 {cache_path}')
                return np.asarray(z['emb'], dtype=np.float32)
    esm, alphabet = torch.hub.load('facebookresearch/esm:main',
                                   'esm2_t33_650M_UR50D', trust_repo=True)
    esm.eval()
    esm = esm.to(DEV)
    bc = alphabet.get_batch_converter()
    layer = esm.num_layers
    emb = np.zeros((len(seqs_new), 1280), dtype=np.float32)
    bs = 64
    with torch.no_grad():
        for i in range(0, len(seqs_new), bs):
            chunk = seqs_new[i:i + bs]
            _, _, toks = bc([(str(j), s) for j, s in enumerate(chunk)])
            toks = toks.to(DEV)
            reps = esm(toks, repr_layers=[layer],
                       return_contacts=False)['representations'][layer]
            mask = ((toks != alphabet.padding_idx) & (toks != alphabet.cls_idx)
                    & (toks != alphabet.eos_idx))
            reps = reps * mask.unsqueeze(-1)
            emb[i:i + len(chunk)] = (reps.sum(1)
                                     / mask.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
    del esm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, seqs=np.array(seqs_new), emb=emb)
    return emb


def retrieval_features(esm, seqs, ref_pos, ref_neg, k=10, power=3):
    """参照库 ESM-kNN 检索特征 (同序列自动剔除)."""
    def nz(A):
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    ref = np.r_[ref_pos, ref_neg]
    yref = np.r_[np.ones(len(ref_pos)), np.zeros(len(ref_neg))]
    ref_seq = [seqs[i] for i in ref]
    S = nz(esm) @ nz(esm[ref]).T
    out = np.zeros((len(esm), 4), dtype=np.float32)
    for i in range(len(esm)):
        s = S[i].copy()
        same = np.array([seqs[i] == r for r in ref_seq])
        if same.any():
            s[same] = -np.inf
        s = np.nan_to_num(s, neginf=-1.0)
        top = np.argpartition(-s, k - 1)[:k]
        w = np.clip(s[top], 0, None) ** power
        knn = float((w * yref[top]).sum() / (w.sum() + 1e-9))
        sp = s[yref == 1]
        sn = s[yref == 0]
        out[i] = [knn, float(sp.max()), float(np.sort(sp)[-5:].mean()),
                  float(sp.max() - sn.max())]
    return out


def retrieval_new(ESM_new, seqs_new, ESM_ref, ref_seqs, n_ref_pos, k=10, power=3):
    def nz(A):
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    yref = np.r_[np.ones(n_ref_pos), np.zeros(len(ESM_ref) - n_ref_pos)]
    S = nz(ESM_new) @ nz(ESM_ref).T
    out = np.zeros((len(seqs_new), 4), dtype=np.float32)
    for i in range(len(seqs_new)):
        s = S[i].copy()
        same = np.array([seqs_new[i] == r for r in ref_seqs])
        if same.any():
            s[same] = -np.inf
        s = np.nan_to_num(s, neginf=-1.0)
        top = np.argpartition(-s, k - 1)[:k]
        w = np.clip(s[top], 0, None) ** power
        knn = float((w * yref[top]).sum() / (w.sum() + 1e-9))
        sp = s[yref == 1]
        sn = s[yref == 0]
        out[i] = [knn, float(sp.max()), float(np.sort(sp)[-5:].mean()),
                  float(sp.max() - sn.max())]
    return out


def conformal_p(cal_scores, cal_len, q_scores, q_len):
    cal_scores, cal_len = np.asarray(cal_scores), np.asarray(cal_len)
    p = np.zeros(len(q_scores))
    for i, (s, L) in enumerate(zip(q_scores, q_len)):
        sub = cal_scores[cal_len == L]
        if len(sub) < 10:
            sub = cal_scores[np.abs(cal_len - L) <= 1]
        if len(sub) < 10:
            sub = cal_scores
        p[i] = (1.0 + (sub >= s).sum()) / (len(sub) + 1.0)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default=os.path.join(
        D, 'five_enzyme_pool_2_20aa_2634.csv'))
    ap.add_argument('--seq-col', default='peptide')
    ap.add_argument('--out', default=os.path.join(
        B, 'results', 'discovery_pool_scores.csv'))
    ap.add_argument('--esm-cache', default=os.path.join(
        PU_DIR, 'esm_cache_scored_pool.npz'))
    args = ap.parse_args()
    t00 = time.time()

    seqs_all, z, S = load_all()
    pool = pd.read_csv(args.input)
    new_seqs = list(dict.fromkeys(
        pool[args.seq_col].astype(str).str.upper().str.strip()))
    seqs_new = [s for s in new_seqs if 1 <= len(s) <= 30]
    n = len(seqs_new)
    log(f'待打分肽 {n} 条 (来自 {os.path.relpath(args.input, B)})')

    ESM_new = esm_frozen_embed(seqs_new, args.esm_cache)
    log('[特征] SeqV5(3075) + 拓扑(32) ...')
    seqf = np.zeros((n, 3075), dtype=np.float32)
    topo = np.zeros((n, 32), dtype=np.float32)
    for i, s in enumerate(seqs_new):
        seqf[i] = extract_sequence_features_v5(s)
        _, mol = seq_to_graph(s, label=float('nan'))
        if mol is not None:
            topo[i] = extract_topo_features(mol, s)

    ref_pos = np.r_[S['anox_pos'], S['extra_pos_v3']]
    ref_neg = S['anox_random']
    ESM_ref = np.vstack([z['esm'][ref_pos], z['esm'][ref_neg]])
    ref_seqs = [seqs_all[i] for i in np.r_[ref_pos, ref_neg]]
    ml_new = retrieval_new(ESM_new, seqs_new, ESM_ref, ref_seqs,
                           n_ref_pos=len(ref_pos))

    graphs = {}
    tok = np.full((n, MAX_SEQ_LEN), PAD, dtype=np.int64)
    msk = np.zeros((n, MAX_SEQ_LEN), dtype=bool)
    for i, s in enumerate(seqs_new):
        g, _ = seq_to_graph(s, label=0.0)
        if g is None:
            raise RuntimeError(f'图构建失败: {s}')
        g.sid = torch.tensor([i], dtype=torch.long)
        graphs[i] = g
        msk[i, :len(s)] = True
        for j, a in enumerate(s):
            tok[i, j] = AA_TO_IDX.get(a, PAD)
    lens = np.asarray([len(s) for s in seqs_new], dtype=np.int64)

    report = json.load(open(os.path.join(PU_DIR, 'report.json'),
                            encoding='utf-8'))
    P_tr, N_tr, EX = S['aopp_train_pos'], S['aopp_train_neg'], S['extra_pos_v3']
    y_fold = np.r_[np.ones(len(P_tr)), np.zeros(len(N_tr))]
    id_fold = np.r_[P_tr, N_tr]
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(id_fold, y_fold))
    for f, (tr, va) in enumerate(folds):
        npos = len(np.r_[np.intersect1d(id_fold[tr], P_tr), EX])
        rpos = report['arms']['base']['folds'][f]['n_train_pos']
        assert npos == rpos, f'fold{f} 训练正例数 {npos} != report {rpos}'
    log('[折] 5 折划分与 report.json 一致')

    ML_full = retrieval_features(z['esm'], seqs_all, ref_pos, ref_neg)
    for arm in ARMS:
        for f in range(FOLDS):
            p = os.path.join(CKPT, f'{arm}_fold{f}.pt')
            got = sha256_file(p)
            want = report['arms'][arm]['folds'][f]['weights_sha256']
            assert got == want, f'{arm}_fold{f}.pt sha256 与 report.json 不符'
    log('[制品] 15 个 checkpoint sha256 校验通过')

    ref_arrays = {'seqf': z['seqf'], 'topo': z['topo'], 'esm': z['esm'],
                  'ml': ML_full}
    scores = {arm: np.zeros(n, dtype=np.float64) for arm in ARMS}
    for f, (tr, va) in enumerate(folds):
        fit_ids = np.r_[id_fold[tr], EX]
        sc = {name: StandardScaler().fit(ref_arrays[name][fit_ids])
              for name in ('seqf', 'topo', 'esm', 'ml')}
        FE = {
            'seqf': sc['seqf'].transform(seqf).astype(np.float32),
            'topo': sc['topo'].transform(topo).astype(np.float32),
            'esm': sc['esm'].transform(ESM_new).astype(np.float32),
            'ml': sc['ml'].transform(ml_new).astype(np.float32),
        }
        for arm in ARMS:
            model = TAGNNV5(topo_dim=32, seq_dim=3075, hidden_dim=128,
                            num_heads=4, num_layers=3, dropout=0.25,
                            graph_type='GAT', ml_dim=4, esm_dim=1280,
                            graph_only=False)
            sd = torch.load(os.path.join(CKPT, f'{arm}_fold{f}.pt'),
                            map_location='cpu', weights_only=True)
            model.load_state_dict(sd, strict=True)
            model.to(DEV).eval()
            probs = np.zeros(n, dtype=np.float64)
            with torch.no_grad():
                for i in range(0, n, BS):
                    idx = list(range(i, min(i + BS, n)))
                    b = Batch.from_data_list([graphs[j] for j in idx])
                    d = {
                        'topo': torch.as_tensor(FE['topo'][idx], dtype=torch.float32, device=DEV),
                        'seq': torch.as_tensor(FE['seqf'][idx], dtype=torch.float32, device=DEV),
                        'esm': torch.as_tensor(FE['esm'][idx], dtype=torch.float32, device=DEV),
                        'ml': torch.as_tensor(FE['ml'][idx], dtype=torch.float32, device=DEV),
                        'tok': torch.as_tensor(tok[idx], dtype=torch.long, device=DEV),
                        'msk': torch.as_tensor(msk[idx], dtype=torch.bool, device=DEV),
                        'ln': torch.as_tensor(lens[idx], dtype=torch.long, device=DEV),
                    }
                    out = model(d['topo'], d['seq'], b.to(DEV), ml_probs=d['ml'],
                                esm_feat=d['esm'], tokens=d['tok'], mask=d['msk'],
                                lengths=d['ln'])
                    logits = out[0] if isinstance(out, tuple) else out
                    probs[idx] = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            scores[arm] += probs / FOLDS
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out = pd.DataFrame({'sequence': seqs_new, 'length': lens})
    for arm in ARMS:
        out[f'score_{arm}'] = scores[arm]
    out['disc'] = (0.6 * out.score_base + 0.2 * out.score_pu
                   + 0.2 * out.score_pu_mmd).round(4)
    # 保形 p 值: 以各臂 OOF 负例为校准集 (按长度分组)
    for arm in ARMS:
        pr = pd.read_csv(os.path.join(PU_DIR, f'preds_{arm}.csv'))
        oof = pr[(pr.set == 'oof') & (pr.label == 0)]
        out[f'conf_p_{arm}'] = conformal_p(oof.score.to_numpy(),
                                           oof.length.to_numpy(),
                                           scores[arm], lens)
    out['conf_p_mean'] = out[[f'conf_p_{a}' for a in ARMS]].mean(axis=1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False, encoding='utf-8-sig')
    log(f'[save] {args.out} ({len(out)} 行, 用时 {(time.time()-t00)/60:.1f} min)')


if __name__ == '__main__':
    main()
