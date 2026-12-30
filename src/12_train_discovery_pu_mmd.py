#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12_train_discovery_pu_mmd.py — 判别模型正式版 (v3 clean, 231 条干净扩编正例)

相对基线脚本的改动：把 231 条干净文献扩编正例（AOXP dataPOS/test2,
Zhang et al., ACS Omega 2026, DOI 10.1021/acsomega.6c07491；来源
data/discovery/extra_pos_clean_candidates.csv 中 keep & final_keep 为真）
加入 PU 正例池：
  - PU 正例池 = AOPP train pos + 231 clean extra（y_train 置 1）
  - π 估计正例池同步扩编
  - 检索特征 ref_pos = AnOx pos + clean extra（同序列剔除不变）
  - 每折训练正例 = 折内 AOPP pos + 全量 clean extra（extra 不参与折切分/验证）
其余协议（nnPU/MMD/检索/保形/评估口径）与原版完全一致。
输出目录 models/discovery/（checkpoints/ 下保存 15 个权重文件）。

技术四项与原版一致：
  1. nnPU 风险估计（正例-未标注学习）：AOPP 阴性只当"未标注"，不再当"证实无活性"。
       risk = pi*L_pos + max(0, L_unlab - pi*L_pos)      (Kiryo et al. 2017)
       pi 由 pos-vs-unlab 分类器的 OOF 概率均值估计（Elkan-Noto），训练前一次性冻结。
  2. MMD 域对齐：源域=AOPP 批次表征，目标域=核桃 1693 条无标签表征（fused 空间多尺度 RBF）。
  3. 检索增强：AnOx 文献活性库上的 ESM-kNN 打分作为模型输入分支（ml_probs, 4 维），
       查询序列与参照序列完全同序列时自动剔除（防自匹配泄漏）。
  4. 保形预测：训练后在 OOF 负例上做 Mondrian(按长度) 保形，输出核桃池的 p 值/可声明集合。

对照臂（同一 5 折、同一架构/超参，唯一差别是损失）：
  base     : BCE(pos_weight=1.1)                 —— 现行做法
  pu       : nnPU
  pu_mmd   : nnPU + MMD

评估：AOPP OOF / AOPP test / 核桃池 / GSH-GSSG 方向（T9 已废弃，脚本保留空集分支）。
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, matthews_corrcoef, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from torch_geometric.data import Batch, Data, DataLoader

SRC = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(SRC)
sys.path.insert(0, SRC)
D = os.path.join(B, 'data', 'discovery')
OUT = os.path.join(B, 'models', 'discovery')
CKPT = os.path.join(OUT, 'checkpoints')
os.makedirs(CKPT, exist_ok=True)

from tagnn_v5_model import TAGNNV5, seq_to_graph  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_SEQ_LEN = 100
AA_TO_IDX = {a: i for i, a in enumerate('ACDEFGHIKLMNPQRSTVWY')}
PAD = 20


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------- 指标
def metrics(y, p, thr=0.5):
    y = np.asarray(y)
    pred = (np.asarray(p) >= thr).astype(int)
    d = {'n': int(len(y)), 'auc': float(roc_auc_score(y, p)),
         'acc': float(accuracy_score(y, pred)), 'mcc': float(matthews_corrcoef(y, pred))}
    if y.sum() and (1 - y).sum():
        d['sens'] = float(((pred == 1) & (y == 1)).sum() / (y == 1).sum())
        d['spec'] = float(((pred == 0) & (y == 0)).sum() / (y == 0).sum())
    return d


def best_f1_thr(y, p):
    order = np.argsort(-np.asarray(p))
    y = np.asarray(y)[order]
    tp = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (k + y.sum())
    j = int(np.argmax(f1))
    return float(np.asarray(p)[order][j])


# ---------------------------------------------------------------- 数据
def load_all():
    meta = pd.read_csv(os.path.join(D, 'seq_index.csv'))
    uniq = meta.drop_duplicates('seq_id').sort_values('seq_id').reset_index(drop=True)
    z = np.load(os.path.join(D, 'features.npz'))
    assert len(uniq) == len(z['esm']), (len(uniq), len(z['esm']))
    seqs = uniq.sequence.tolist()

    def ids(name):
        return np.unique(meta.loc[meta.set == name, 'seq_id'].to_numpy()).astype(int)

    S = {k: ids(k) for k in ('aopp_train_pos', 'aopp_train_neg', 'aopp_test_pos',
                             'aopp_test_neg', 'anox_pos', 'anox_random',
                             't9_pos', 't9_neg', 'walnut', 'gsh_gssg')}
    # 注入 231 条干净文献扩编正例 (AOXP dataPOS/test2, Zhang et al., ACS Omega 2026)
    ce = np.load(os.path.join(D, 'clean_extra_features.npz'), allow_pickle=True)
    ex_seqs = [str(x) for x in ce['seqs']]
    assert not (set(ex_seqs) & set(seqs)), '扩编正例与特征库序列重合'
    n0 = len(seqs)
    ex_ids = np.arange(n0, n0 + len(ex_seqs), dtype=int)
    seqs = seqs + ex_seqs
    z = {'esm': np.vstack([z['esm'], ce['esm'].astype(np.float32)]),
         'seqf': np.vstack([z['seqf'], ce['seqf'].astype(np.float32)]),
         'topo': np.vstack([z['topo'], ce['topo'].astype(np.float32)]),
         'lengths': np.concatenate([z['lengths'], ce['lengths'].astype(np.int64)])}
    S['extra_pos_v3'] = ex_ids
    return seqs, z, S


def build_graphs(ids, seqs):
    gs = {}
    t0 = time.time()
    for k, i in enumerate(ids):
        g, _ = seq_to_graph(seqs[i], label=0.0)
        if g is None:
            raise RuntimeError(f'图构建失败: {seqs[i]}')
        g.sid = torch.tensor([int(i)], dtype=torch.long)
        gs[int(i)] = g
        if (k + 1) % 1000 == 0:
            log(f'  图 {k+1}/{len(ids)}  {time.time()-t0:.0f}s')
    log(f'  图构建完成 {len(gs)} 条  {time.time()-t0:.1f}s')
    return gs


def build_tokens(ids, seqs):
    tok = np.full((len(ids), MAX_SEQ_LEN), PAD, dtype=np.int64)
    msk = np.zeros((len(ids), MAX_SEQ_LEN), dtype=bool)
    for r, i in enumerate(ids):
        s = seqs[i][:MAX_SEQ_LEN]
        msk[r, :len(s)] = True
        for j, a in enumerate(s):
            tok[r, j] = AA_TO_IDX.get(a, PAD)
    return tok, msk


def retrieval_features(esm, seqs, ref_pos, ref_neg, k=10, power=3):
    """AnOx 文献库 ESM-kNN 检索特征（同序列参照剔除，杜绝自匹配）。"""
    def nz(A):
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    ref = np.r_[ref_pos, ref_neg]
    yref = np.r_[np.ones(len(ref_pos)), np.zeros(len(ref_neg))]
    ref_seq = [seqs[i] for i in ref]
    S = nz(esm) @ nz(esm[ref]).T                      # (N, R)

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
        mx_p = float(sp.max())
        mean5 = float(np.sort(sp)[-5:].mean())
        gap = mx_p - float(sn.max())
        out[i] = [knn, mx_p, mean5, gap]
    return out


def estimate_pi(X, P, U, seed=42):
    """Elkan-Noto: pos-vs-unlab 分类器对正例的 OOF 概率均值 = pi 估计。"""
    Xp, Xu = X[P], X[U]
    Xa = np.vstack([Xp, Xu])
    ya = np.r_[np.ones(len(P)), np.zeros(len(U))]
    oof = np.zeros(len(P))
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    for tr, va in skf.split(Xp, np.ones(len(P))):
        idx_pos_va = va
        Xtr = np.vstack([Xp[tr], Xu])
        ytr = np.r_[np.ones(len(tr)), np.zeros(len(U))]
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               subsample=0.9, colsample_bytree=0.4, random_state=seed,
                               n_jobs=-1, verbose=-1).fit(Xtr, ytr)
        oof[idx_pos_va] = m.predict_proba(Xp[idx_pos_va])[:, 1]
    pi = float(np.clip(oof.mean(), 0.20, 0.65))
    return pi, float(oof.mean())


# ---------------------------------------------------------------- 模型/训练
def make_model(ml_dim, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return TAGNNV5(topo_dim=32, seq_dim=3075, hidden_dim=128, num_heads=4, num_layers=3,
                   dropout=0.25, graph_type='GAT', ml_dim=ml_dim, esm_dim=1280,
                   graph_only=False).to(DEV)


def mmd_rbf(x, y, sigmas=(0.25, 0.5, 1.0, 2.0)):
    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    dxx = torch.cdist(x, x, p=2) ** 2
    dyy = torch.cdist(y, y, p=2) ** 2
    dxy = torch.cdist(x, y, p=2) ** 2
    out = 0.0
    for s in sigmas:
        k = 2 * s * s
        out = out + (torch.exp(-dxx / k).mean() + torch.exp(-dyy / k).mean()
                     - 2 * torch.exp(-dxy / k).mean())
    return out / len(sigmas)


FEATS = {}


def _pack(batch, dev):
    sid = batch.sid.detach().cpu().numpy()
    return {
        'topo': torch.as_tensor(FEATS['topo'][sid], dtype=torch.float32, device=dev),
        'seq': torch.as_tensor(FEATS['seqf'][sid], dtype=torch.float32, device=dev),
        'esm': torch.as_tensor(FEATS['esm'][sid], dtype=torch.float32, device=dev),
        'ml': torch.as_tensor(FEATS['ml'][sid], dtype=torch.float32, device=dev),
        'tok': torch.as_tensor(FEATS['tok'][sid], dtype=torch.long, device=dev),
        'msk': torch.as_tensor(FEATS['msk'][sid], dtype=torch.bool, device=dev),
        'ln': torch.as_tensor(FEATS['len'][sid], dtype=torch.long, device=dev),
    }


def forward_batch(model, batch, dev):
    d = _pack(batch, dev)
    out = model(d['topo'], d['seq'], batch, ml_probs=d['ml'], esm_feat=d['esm'],
                tokens=d['tok'], mask=d['msk'], lengths=d['ln'])
    logits, _, fused = out
    return logits.squeeze(-1), fused


@torch.no_grad()
def predict(model, ids, graphs, dev, bs=128):
    model.eval()
    probs = []
    for i in range(0, len(ids), bs):
        chunk = [graphs[int(j)] for j in ids[i:i + bs]]
        b = Batch.from_data_list(chunk).to(dev)
        logits, _ = forward_batch(model, b, dev)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


def train_fold(arm, tr_pos, tr_neg, tr_unl, va, graphs, y_all, seed, epochs, patience,
               pi=0.4, mmd_lambda=0.5, mmd_every=2):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(FEATS['ml'].shape[1], seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-4)
    steps_per_epoch = max(1, (len(tr_pos) + 32 - 1) // 32)
    total_steps = epochs * steps_per_epoch
    warm = 5 * steps_per_epoch

    def lr_lambda(s):
        if s < warm:
            return s / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pos_w = torch.tensor([1.1], device=DEV)
    g_pos = [graphs[int(j)] for j in tr_pos]
    g_unl = [graphs[int(j)] for j in tr_unl]
    g_lab = g_pos + [graphs[int(j)] for j in tr_neg]
    g_wal = [graphs[int(j)] for j in WAL]

    dl_pos = DataLoader(g_pos, batch_size=32, shuffle=True, drop_last=True)
    dl_unl = DataLoader(g_unl, batch_size=32, shuffle=True, drop_last=True)
    dl_lab = DataLoader(g_lab, batch_size=64, shuffle=True, drop_last=True)
    dl_wal = DataLoader(g_wal, batch_size=64, shuffle=True, drop_last=True)

    best_auc, best_state, best_ep, bad = -1.0, None, -1, 0
    y_va = np.array([y_all[int(j)] for j in va])
    for ep in range(epochs):
        model.train()
        if arm == 'base':
            it = iter(dl_lab)
            n_steps = len(dl_lab)
        else:
            it_p, it_u = iter(dl_pos), iter(dl_unl)
            n_steps = min(len(dl_pos), len(dl_unl))
        it_w = iter(dl_wal)
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            if arm == 'base':
                b = next(it).to(DEV)
                logits, fused = forward_batch(model, b, DEV)
                yb = torch.as_tensor(y_all[b.sid.detach().cpu().numpy()],
                                     dtype=torch.float32, device=DEV)
                loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            else:
                bp = next(it_p).to(DEV)
                bu = next(it_u).to(DEV)
                b = Batch.from_data_list(list(bp.to_data_list()) + list(bu.to_data_list())).to(DEV)
                logits, fused = forward_batch(model, b, DEV)
                lp = F.logsigmoid(logits[:bp.num_graphs]).mean()          # -log sigmoid = BCE(y=1)
                lu = F.logsigmoid(-logits[bp.num_graphs:]).mean()         # BCE(y=0)
                loss_p = -lp
                loss_u = -lu
                risk = pi * loss_p + torch.clamp(loss_u - pi * loss_p, min=0.0)
                loss = risk
                if arm == 'pu_mmd' and (step % mmd_every == 0):
                    try:
                        bw = next(it_w).to(DEV)
                    except StopIteration:
                        it_w = iter(dl_wal)
                        bw = next(it_w).to(DEV)
                    _, fused_w = forward_batch(model, bw, DEV)
                    loss = loss + mmd_lambda * mmd_rbf(fused, fused_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()

        pv = predict(model, va, graphs, DEV)
        auc = roc_auc_score(y_va, pv)
        if ep % 10 == 0 or ep < 3:
            log(f'    ep{ep:03d} valAUC {auc:.4f} (best {best_auc:.4f}@{best_ep})')
        if auc > best_auc + 1e-5:
            best_auc, best_ep, bad = auc, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.to(DEV)
    model.eval()
    return model, {'val_auc': float(best_auc), 'best_epoch': int(best_ep)}


def conformal_p(cal_scores, cal_len, q_scores, q_len, alpha=0.1):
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


def _safe_mean_pred(arrays):
    """np.mean of possibly-empty fold predictions list."""
    if not arrays:
        return np.zeros(0)
    lens = [len(a) for a in arrays]
    if min(lens) == 0 or max(lens) == 0:
        return np.zeros(0)
    return np.mean(arrays, axis=0)


def _safe_metrics(y, p, thr=0.5):
    """metrics 空集保护。"""
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0 or len(p) == 0:
        return {'n': 0}
    return metrics(y, p, thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=50)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--arms', type=str, default='base,pu,pu_mmd')
    ap.add_argument('--mmd_lambda', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.probe:
        args.epochs, args.patience, args.folds = 12, 12, 1

    t00 = time.time()
    seqs, z, S = load_all()
    log(f'[数据] 唯一序列 {len(seqs)}; AOPP train {len(S["aopp_train_pos"])}+{len(S["aopp_train_neg"])}')
    log(f'  extra_pos_v3={len(S["extra_pos_v3"])}, walnut={len(S["walnut"])}, '
        f'anox_pos={len(S["anox_pos"])}, anox_random={len(S["anox_random"])}, '
        f'gsh_gssg={len(S["gsh_gssg"])}')
    has_t9 = (len(S['t9_pos']) > 0 and len(S['t9_neg']) > 0)
    if not has_t9:
        log('  NOTE: T9 数据集为空(已废弃)，跳过 T9 评估')

    ESM, SEQ, TOPO = z['esm'], z['seqf'], z['topo']
    X_flat = np.hstack([ESM, SEQ, TOPO]).astype(np.float32)

    P_tr, N_tr = S['aopp_train_pos'], S['aopp_train_neg']
    EX = S['extra_pos_v3']
    P_all = np.r_[P_tr, EX]                      # PU 正例池扩编
    U = np.r_[N_tr, S['walnut']]
    pi_raw, pi_true = estimate_pi(X_flat, P_all, U, seed=args.seed)
    log(f'[PU] pi 估计 = {pi_true:.4f} → 截断后 {pi_raw:.3f}; 未标注池 = {len(U)} '
        f'(AOPP neg {len(N_tr)} + 核桃 {len(S["walnut"])}); 正例池 = {len(P_all)} '
        f'(AOPP {len(P_tr)} + extra {len(EX)})')

    # 检索特征（AnOx 文献库 + extra 扩编正例，同序列剔除）
    log('[检索] AnOx 文献库 + extra kNN 特征 ...')
    ML = retrieval_features(ESM, seqs, np.r_[S['anox_pos'], EX], S['anox_random'])
    log(f'  检索特征 4 维完成; kNN 均值 {ML[:,0].mean():.3f}')

    # 图 + tokens
    used = np.unique(np.concatenate([v for v in S.values()]))
    log(f'[图] 构建 {len(used)} 条 ...')
    graphs = build_graphs(used, seqs)
    tok, msk = build_tokens(used, seqs)
    tok_map = {int(i): tok[r] for r, i in enumerate(used)}
    msk_map = {int(i): msk[r] for r, i in enumerate(used)}
    # 展开为按 seq_id 索引的数组，便于 batch.sid 直接取
    n = len(seqs)
    TOK = np.full((n, MAX_SEQ_LEN), PAD, dtype=np.int64)
    MSK = np.zeros((n, MAX_SEQ_LEN), dtype=bool)
    for r, i in enumerate(used):
        TOK[int(i)] = tok[r]
        MSK[int(i)] = msk[r]

    global FEATS, WAL
    WAL = S['walnut']
    y_train = np.zeros(n, dtype=np.float32)
    y_train[P_tr] = 1.0
    y_train[EX] = 1.0

    arms = args.arms.split(',')
    all_ids = np.r_[P_tr, N_tr, S['aopp_test_pos'], S['aopp_test_neg'], S['t9_pos'],
                    S['t9_neg'], S['walnut'], S['gsh_gssg']]
    # 每折切分（只在 AOPP train 上分折）
    y_fold = np.r_[np.ones(len(P_tr)), np.zeros(len(N_tr))]
    id_fold = np.r_[P_tr, N_tr]
    if args.folds < 2:
        from sklearn.model_selection import train_test_split
        tr_i, va_i = train_test_split(np.arange(len(id_fold)), test_size=0.2,
                                      stratify=y_fold, random_state=args.seed)
        folds = [(tr_i, va_i)]
    else:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        folds = list(skf.split(id_fold, y_fold))

    report = {'protocol': {
        'model': 'TA-GNN v5.4.7-corrected-lean architecture, retrained from scratch',
        'expansion': 'PU pos pool = AOPP train pos + 231 clean literature positives (AOXP); folds on AOPP only; extra never in val',
        'folds': args.folds, 'epochs': args.epochs, 'patience': args.patience,
        'lr': 2e-4, 'bs_pos': 32, 'bs_unlab': 32, 'mmd_lambda': args.mmd_lambda,
        'unlabeled_pool': 'AOPP train neg + walnut(1693)',
        'selection': 'val AUC only; T9 never used for any decision'},
        'pi_estimate': {'raw': pi_true, 'used': pi_raw},
        'arms': {}}

    for arm in arms:
        log(f'\n===== 臂 {arm} =====')
        oof = np.zeros(len(id_fold))
        pred = {k: [] for k in ('aopp_test', 't9', 'walnut', 'gsh')}
        fold_info = []
        for f, (tr, va) in enumerate(folds):
            tr_ids = id_fold[tr]
            va_ids = id_fold[va]
            tr_pos = np.r_[np.intersect1d(tr_ids, P_tr), EX]   # 折内 AOPP pos + 全量 extra
            tr_neg = np.intersect1d(tr_ids, N_tr)
            tr_unl = np.r_[tr_neg, S['walnut']]

            # 每折 train-only 标准化（seq/topo/esm/ml；fit 集含折内 AOPP + 全量 extra）
            fit_ids = np.r_[tr_ids, EX]
            scalers = {}
            for name, arr in (('seqf', SEQ), ('topo', TOPO), ('esm', ESM), ('ml', ML)):
                sc = StandardScaler().fit(arr[fit_ids])
                scalers[name] = sc
            FEATS = {
                'seqf': scalers['seqf'].transform(SEQ).astype(np.float32),
                'topo': scalers['topo'].transform(TOPO).astype(np.float32),
                'esm': scalers['esm'].transform(ESM).astype(np.float32),
                'ml': scalers['ml'].transform(ML).astype(np.float32),
                'tok': TOK, 'msk': MSK,
                'len': z['lengths'].astype(np.int64),
            }

            model, info = train_fold(arm, tr_pos, tr_neg, tr_unl, va_ids, graphs,
                                     y_train, seed=args.seed + f, epochs=args.epochs,
                                     patience=args.patience, pi=pi_raw,
                                     mmd_lambda=args.mmd_lambda)
            oof[va] = predict(model, va_ids, graphs, DEV)
            for key, ids in (('aopp_test', np.r_[S['aopp_test_pos'], S['aopp_test_neg']]),
                             ('t9', np.r_[S['t9_pos'], S['t9_neg']]),
                             ('walnut', S['walnut']),
                             ('gsh', S['gsh_gssg'])):
                pred[key].append(predict(model, ids, graphs, DEV))
            info.update({'fold': f, 'n_train_pos': int(len(tr_pos)), 'n_unlab': int(len(tr_unl))})
            fold_info.append(info)
            log(f'  fold{f}: val AUC {info["val_auc"]:.4f} @ep{info["best_epoch"]}')

            sd_path = os.path.join(CKPT, f'{arm}_fold{f}.pt')
            torch.save(model.state_dict(), sd_path)
            info['weights_sha256'] = hashlib.sha256(open(sd_path, 'rb').read()).hexdigest()

        y_oof = y_fold
        thr = best_f1_thr(y_oof, oof)
        R = {'oof': metrics(y_oof, oof), 'oof_best_f1_thr': float(thr),
             'folds': fold_info}

        yt = np.r_[np.ones(len(S['aopp_test_pos'])), np.zeros(len(S['aopp_test_neg']))]
        p_test = np.mean(pred['aopp_test'], 0)
        p_w = np.mean(pred['walnut'], 0)
        p_g = np.mean(pred['gsh'], 0)
        R['aopp_test'] = metrics(yt, p_test)
        R['aopp_test_at_oof_thr'] = metrics(yt, p_test, thr)
        if has_t9:
            y9 = np.r_[np.ones(len(S['t9_pos'])), np.zeros(len(S['t9_neg']))]
            p_t9 = np.mean(pred['t9'], 0)
            R['t9'] = metrics(y9, p_t9)
            R['t9_at_oof_thr'] = metrics(y9, p_t9, thr)
        else:
            R['t9'] = {'n': 0, 'note': 'T9 已废弃'}
            R['t9_at_oof_thr'] = {'n': 0}
        R['gsh_gssg'] = {'GSH': float(p_g[0]), 'GSSG': float(p_g[1]),
                         'direction_ok': bool(p_g[0] > p_g[1])}

        # 核桃池：已知活性肽富集
        known_sets = [np.intersect1d(S['aopp_train_pos'], WAL),
                      np.intersect1d(S['aopp_test_pos'], WAL),
                      np.intersect1d(S['anox_pos'], WAL)]
        if has_t9:
            known_sets.append(np.intersect1d(S['t9_pos'], WAL))
        known = set(seqs[i] for i in np.r_[*known_sets])
        wseq = [seqs[i] for i in WAL]
        is_known = np.array([s in known for s in wseq])
        rk = pd.Series(p_w).rank(ascending=False).to_numpy()
        pct = 1.0 - (rk - 1) / (len(p_w) - 1)
        R['walnut'] = {'n': int(len(WAL)), 'known_actives': int(is_known.sum()),
                       'known_median_percentile': float(np.median(pct[is_known])) if is_known.any() else None,
                       'known_in_top50': int(len(set(np.argsort(-p_w)[:50]) & set(np.where(is_known)[0]))),
                       'top10': [wseq[j] for j in np.argsort(-p_w)[:10]]}

        # 保形：OOF 负例为校准集，Mondrian 按长度
        oof_len = z['lengths'][id_fold]
        cal_neg = y_oof == 0
        pv = conformal_p(oof[cal_neg], oof_len[cal_neg], p_w, z['lengths'][WAL])
        cov_pos = conformal_p(oof[cal_neg], oof_len[cal_neg], oof[y_oof == 1], oof_len[y_oof == 1])
        R['conformal'] = {'alpha': 0.1, 'n_calib': int(cal_neg.sum()),
                          'coverage_oof_pos': float((cov_pos <= 0.1).mean()),
                          'declared_walnut': int((pv <= 0.1).sum()),
                          'note': 'Mondrian(长度) 保形；跨域交换性不严格成立，p 仅作筛选与排序'}
        report['arms'][arm] = R
        log(f'  OOF AUC {R["oof"]["auc"]:.4f} | test AUC {R["aopp_test"]["auc"]:.4f} '
            f'| GSH {p_g[0]:.3f}/{p_g[1]:.3f} | 保形声明 {R["conformal"]["declared_walnut"]}')

        # 落盘逐序列分数（供共识/保形复核）
        rows = []
        save_keys = [('aopp_test', np.r_[S['aopp_test_pos'], S['aopp_test_neg']], True)]
        if has_t9:
            save_keys.append(('t9', np.r_[S['t9_pos'], S['t9_neg']], True))
        save_keys += [('walnut', S['walnut'], False),
                      ('gsh', S['gsh_gssg'], False)]
        for key, ids, has_label in save_keys:
            arr = np.mean(pred[key], 0)
            if has_label:
                y_pos = len(S[f'{key}_pos'])
                y_neg = len(S[f'{key}_neg'])
                lab = np.r_[np.ones(y_pos), np.zeros(y_neg)]
            else:
                lab = np.full(len(arr), np.nan)
            for j, (i_, v) in enumerate(zip(ids, arr)):
                rows.append({'sequence': seqs[i_], 'length': int(z['lengths'][i_]),
                             'set': key, 'label': float(lab[j]), 'score': float(v)})
        for i_, v in zip(id_fold, oof):
            rows.append({'sequence': seqs[i_], 'length': int(z['lengths'][i_]),
                         'set': 'oof', 'label': float(y_train[i_]), 'score': float(v)})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f'preds_{arm}.csv'),
                                  index=False, encoding='utf-8-sig')

        # 落盘核桃分数
        df = pd.DataFrame({'sequence': wseq, 'length': z['lengths'][WAL], f'score_{arm}': p_w,
                           'conformal_p': pv, 'known_active': is_known})
        df.to_csv(os.path.join(OUT, f'walnut_scores_{arm}.csv'), index=False, encoding='utf-8-sig')

    report['runtime_sec'] = time.time() - t00
    with open(os.path.join(OUT, 'report.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    log(f'\n[完成] {time.time()-t00:.0f}s → {OUT}')
    sys.stdout.flush()
    os._exit(0)   # 规避 Windows 上 PyG/torch 解释器退出阶段的 0xC0000409


if __name__ == '__main__':
    main()
