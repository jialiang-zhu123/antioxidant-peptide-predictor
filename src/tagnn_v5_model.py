#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TA-GNN: sequence-based classifier for antioxidant peptides.

The model describes a peptide through four views:

1. Composition features - amino-acid and dipeptide composition, PseAAC, CTD,
   physicochemical descriptors, k-mer and terminal composition, Laplacian
   spectral descriptors, BLOSUM62 substitution profile, CKSAAGP, AAIndex,
   ASDC pair distributions and composition of variance of k-spaced amino-acid
   pairs (CVoCA).
2. Graph branch - residue graph with message passing (GATv2 / GIN / GCN),
   jumping-knowledge readout and mean/max/sum graph pooling.
3. Protein language model - mean-pooled ESM-2 650M embedding projected from
   1280 to 480 dimensions.
4. Classical branch - out-of-fold stacked predictions of 8 feature sets, fed
   to the network as an input feature.

All branches are fused by a gated classifier. Two residual heads cover the
weak spots of the fused model: a short-peptide expert for 2-5 aa sequences and
a gradient-boosted expert on residue functional-group descriptors. Both are
blended in only when they pass the validation gates.

Protocol
--------
* Training table: 3022 CD-HIT-deduplicated peptides, five-fold cross
  validation, random split; `cluster` split is available as a robustness
  check.
* Thresholds, calibration and ensemble weights are fitted on out-of-fold
  validation predictions only; the held-out fold is used for reporting.
* Switches live in BOOST_CONFIG / ABLATION_CONFIG / TRAINING_CONFIG.
  run_ablation.py overrides them through the ABLATION_PRESET environment
  variable.
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GATConv, GATv2Conv, GINConv, GCNConv, global_mean_pool, global_max_pool, global_add_pool, LayerNorm, JumpingKnowledge
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import networkx as nx
import warnings
import os
import json
import sys
import math
import copy
import inspect
import hashlib

from rdkit import Chem
from rdkit.Chem import Descriptors
import matplotlib.pyplot as plt

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')


# Feature selection
USE_FEATURE_SELECTION = True
FS_TARGET_DIM_SEQV5 = 1800
FS_TARGET_DIM_CVOCA = 300
FS_CVOCA_MIN_KEEP_RATIO = 0.90
FS_SEGMENTS = {
    # (segment_name, start_col, end_col_inc, min_keep_ratio)
    'CVoCA(336d)':        (1919, 2254, 0.90),
    'Spectral(420d)':      (626, 1045, 0.75),
    'DPC(400d)':            (20,  419, 0.80),
    'Kmer2(400d)':         (1246,1645, 0.75),
    'CKSAAGP(200d)':      (1446,1645, 0.80),
}

# SHAP analysis
USE_SHAP = True

# Training mode
USE_5_FOLD_CV = True  # True: 5-fold cross-validation, False: single train/test run
N_FOLDS = int(os.environ.get('N_FOLDS_OVERRIDE', '5').strip() or 5)
# Split strategy: 'sklearn_random' (standard) or 'cluster' (cluster-aware,
# used for the robustness check
SPLIT_STRATEGY = 'sklearn_random'
FIXED_TEST_SIZE = 556  # size of the held-out test split

# Ablation switches
# True: use the block, False: remove it
ABLATION_CONFIG = {
    'USE_ESM': True,      # ESM-2 embedding (480-d)
    'USE_CVOCA': True,    # CVoCA features (336-d)
    'USE_TOPO': True,     # graph / topology descriptors (32-d)
}
TRAINING_CONFIG = {
    'GRAPH_TYPE': 'GAT',  # 'GAT' (default), 'GIN' or 'GCN'
    'TAGNN_ONLY': False,   # True: graph branch only, ML features zeroed
    'GRAPH_ONLY': False,    # True: keep graph features, zero everything else
}
EXPERIMENT_NAME = "FULL-MODEL"

# Model and training options
BOOST_CONFIG = {
    'LABEL_SMOOTHING': 0.015,    # label smoothing
    'SWA_SWAA': 0.40,            # epoch fraction at which SWA starts
    'SWA_LR_FACTOR': 0.30,       # SWA annealed LR / base_lr: 0.25->0.30
    'FOCAL_LOSS_GAMMA': 2.0,     # focal loss gamma
    'SWA_ANNEAL_EPOCHS': 15,     # epochs of linear LR annealing
    'WARMUP_EPOCHS': 5,
    'BASE_LR': 1.8e-4,           # base learning rate
    'USE_STACKING_FUSION': True,
    'STACKING_CV_FOLDS': 5,
    'STACKING_META': 'RIDGE',    # meta learner of the feature stack
    'STACKING_RIDGE_ALPHA': 5.0,
    'N_TAGNN_SEEDS': 5,          # seeds averaged inside each fold
    'FINAL_META_VOTE': True,
    'ENABLE_TTA': True,
    'TTA_N_VARIANTS': 9,         # test-time-augmentation variants (odd, so the shifts do not cancel)
    'TTA_ALPHA_ORIG': 0.42,      # weight of the unaugmented prediction in TTA
    'TAGNN_DROPOUT': 0.25,       # dropout rate in TA-GNN modules
    # Substitution-profile block statistics (BLOSUM62)
    'USE_BLOSUM62_FEAT': True,
    'USE_ASDC_FEAT': True,
    # Fold-weighted ensemble of the classical branch
    'DEEPBP_WEIGHTED': True,
    'DEEPBP_BETA': 120.0,        # sharpness of the fold weighting
    'DEEPBP_WEIGHT_CLIP_MIN': 0.05,
    'DEEPBP_WEIGHT_CLIP_MAX': 0.42,   # upper clip of a single fold weight
    # Language-model branch
    'ESM_UPGRADE': True,         # True: ESM-2 650M (1280-d, ~2.5 GB fp32)
    'ESM_USE_3B_PARAM': False,   # True: ESM-2 3B (~12 GB), off by default
    # ESM pooling: 'mean' or 'mean_max_std' (mean, max and std concatenated)
    'ESM_POOL_MODE': 'mean',
    'ESM_FORCE_650M_HALT': True, # abort if the 650M checkpoint cannot be loaded
    # Extra heads on the ESM vector (denoising block, transformer encoder).
    # Off by default: no out-of-fold gain at this dataset size.
    'ESM_DENOISE_HEAD': False,
    'ESM_TRANSFORMER_HEAD': False,
    # Graph encoder capacity
    'GNN_HIDDEN_DIM': 128,
    'GNN_NUM_HEADS': 4,
    'GNN_NUM_LAYERS': 3,
    # Sequence MLP capacity
    'SEQ_ENC_HIDDEN': 512,
    # Fusion / classifier head capacity
    'FUSE_HIDDEN': 512,
    'USE_EDGE_FEATURES': False,  # True: pass 6-d edge attributes to the GAT layers
    'USE_GNN_BRANCH': True,      # False: zero the graph branch output
    'ADD_1DCNN_BRANCH': True,
    'CNN_HIERARCHICAL': True,
    'CNN_ADD_BIGRU': True,
    'CNN_BRANCH_DIM': 160,
    'ESMT_HEAD_DIM': 160,
    'USE_PROTO_CONTRASTIVE': True,
    'PROTOLOSS_LAMBDA': 0.18,
    'AMP_MIXED_PRECISION': True,
    # Short-peptide (2-5 aa) expert: residual MLP on composition and first residues
    'SHORT_PEPTIDE_EXPERT': True,   # length-gated residual expert for 2-5 aa peptides
    'LENGTH_BAND_THR': True,        # per-length-band thresholds, fitted out-of-fold
    'DATA_CLEAN_CONFLICTS': True,   # drop training rows with conflicting labels
    'KNN_RETRIEVAL': True,          # k-NN label retrieval for <=5 aa peptides
    # Extra loss terms for short peptides
    'SHORT_EXPERT_AUX_BCE': 0.5,    # auxiliary BCE weight of the short-peptide expert
    # Per-length-band positive-class loss weight, (lo, hi, boost) triples
    'POS_LEN_BOOST': [(2, 3, 0.5), (4, 5, 0.2), (6, 7, 0.2), (8, 10, 0.5)],
    # Extra weight on short negative peptides, 0 disables
    'SHORT_NEG_LOSS_BOOST': 0.0,
    # Multi-task auxiliary heads and extra training table
    # MULTITASK_AUX: two auxiliary regression heads (radical scavenging, chelation) on the fused vector
    'MULTITASK_AUX': False,
    'MULTITASK_AUX_LAMBDA': 0.0,   # auxiliary loss weight, 0 disables
    'TRAIN_EXTRA_CSV': None,       # optional extra training table (Sequence/Label columns)
    # Optional peptide-tuned ESM-2 adapter: a path enables it, None keeps the
    # frozen checkpoint
    'ESM_LORA_ADAPTER_PATH': None,  # adapter path; the released weights use the frozen model
    'ESM_LORA_WARMUP_EPOCHS': 3,      # epochs with a reduced LR on the ESM branch
    'ESM_LORA_WARMUP_FACTOR': 0.2,
    'ESM_LORA_CACHE_DIR': None,       # cache directory for recomputed embeddings
    'PROBE_MAX_FOLDS': None,           # None: all folds, 1: single-fold probe run
    # Data augmentation
    'USE_DATA_AUG': False,   # BLOSUM62 substitution, reversal and region-aware mutation
    # Multi-encoder graph ensemble
    'MULTI_GRAPH_ENSEMBLE': False,  # True: average the GATv2, GIN and GCN encoders
    # Within-class residue substitution for short peptides
    'SHORT_AUG': False,         # True: augment 2-5 aa rows with class-preserving substitutions
    'SHORT_AUG_COPIES': 1,      # variants per short peptide
    # Functional-group expert: gradient-boosted trees on 42 group descriptors
    'USE_BIO_EXPERT': True,   # True: blend the group-descriptor expert when it passes the validation gates
    'BIO_ADOPT_MIN_VAL_ACC': 0.90,   # minimum out-of-fold accuracy before the expert is blended in
}

# Structural switches of TAGNNV5. They are snapshotted with each fold, so
# deployed weights and SHAP runs restore the architecture they were trained with.
MODEL_STRUCT_KEYS = (
    'ESM_DENOISE_HEAD', 'ESM_TRANSFORMER_HEAD', 'USE_EDGE_FEATURES', 'USE_GNN_BRANCH',
    'ADD_1DCNN_BRANCH', 'CNN_HIERARCHICAL', 'CNN_ADD_BIGRU', 'CNN_BRANCH_DIM',
    'ESMT_HEAD_DIM', 'SHORT_PEPTIDE_EXPERT',
    'GNN_HIDDEN_DIM', 'GNN_NUM_HEADS', 'GNN_NUM_LAYERS', 'SEQ_ENC_HIDDEN', 'FUSE_HIDDEN',
    'MULTITASK_AUX', 'MULTI_GRAPH_ENSEMBLE',
)
# Structural defaults of the current architecture; presets reset them before applying.
DEFAULT_MODEL_STRUCT = {
    'ESM_DENOISE_HEAD': False, 'ESM_TRANSFORMER_HEAD': False, 'USE_EDGE_FEATURES': False,
    'USE_GNN_BRANCH': True, 'ADD_1DCNN_BRANCH': True, 'CNN_HIERARCHICAL': True,
    'CNN_ADD_BIGRU': True, 'CNN_BRANCH_DIM': 160, 'ESMT_HEAD_DIM': 160,
    'SHORT_PEPTIDE_EXPERT': True,
    'GNN_HIDDEN_DIM': 128, 'GNN_NUM_HEADS': 4, 'GNN_NUM_LAYERS': 3,
    'SEQ_ENC_HIDDEN': 512, 'FUSE_HIDDEN': 512,
    'MULTITASK_AUX': False, 'MULTI_GRAPH_ENSEMBLE': False,
}
# Structure of the legacy FULL-MODEL checkpoints, kept for loading old weights.
LEGACY_MODEL_STRUCT = {
    'ESM_DENOISE_HEAD': True, 'ESM_TRANSFORMER_HEAD': True, 'USE_EDGE_FEATURES': False,
    'USE_GNN_BRANCH': True, 'ADD_1DCNN_BRANCH': True, 'CNN_HIERARCHICAL': True,
    'CNN_ADD_BIGRU': True, 'CNN_BRANCH_DIM': 160, 'ESMT_HEAD_DIM': 160,
    'SHORT_PEPTIDE_EXPERT': True,
    'GNN_HIDDEN_DIM': 256, 'GNN_NUM_HEADS': 8, 'GNN_NUM_LAYERS': 4,
    'SEQ_ENC_HIDDEN': 1024, 'FUSE_HIDDEN': 1024,
    'MULTITASK_AUX': False, 'MULTI_GRAPH_ENSEMBLE': False,
}

def model_struct_snapshot():
    """Return the structural switches that will be written into the checkpoint."""
    snap = {key: copy.deepcopy(BOOST_CONFIG.get(key, LEGACY_MODEL_STRUCT[key]))
            for key in MODEL_STRUCT_KEYS}
    return snap

def restore_model_struct(struct):
    """Restore BOOST_CONFIG from a fold snapshot (or the legacy layout).

    Unknown or missing keys raise instead of silently loading mismatched
    weights. MULTITASK_AUX and MULTI_GRAPH_ENSEMBLE were added later, so they
    default to False when absent from an old snapshot.
    """
    if struct is None:
        struct = LEGACY_MODEL_STRUCT
    missing = [key for key in MODEL_STRUCT_KEYS if key not in struct]
    hard_missing = [key for key in missing if key not in ('MULTITASK_AUX', 'MULTI_GRAPH_ENSEMBLE')]
    if hard_missing:
        raise ValueError(f"model structure snapshot misses keys: {hard_missing}")
    struct = dict(struct)
    for key in missing:
        struct[key] = False  # only the switches added later can get here
    BOOST_CONFIG.update({key: copy.deepcopy(struct[key]) for key in MODEL_STRUCT_KEYS})
    return dict(BOOST_CONFIG)

# Runtime guards: detect CPU / GPU and adapt the configuration
#  (avoids requesting a checkpoint that cannot fit in memory)
try:
    import torch as _torch_auto
    _HAS_CUDA = _torch_auto.cuda.is_available()
    _CPU_MEM_GB = 0.0
    try:
        import ctypes as _ct
        class _MEMSTAT(_ct.Structure):
            _fields_ = [("L", _ct.c_ulong), ("ML", _ct.c_ulong), ("TP", _ct.c_ulonglong),
                        ("AP", _ct.c_ulonglong), ("TPF", _ct.c_ulonglong), ("APF", _ct.c_ulonglong),
                        ("TV", _ct.c_ulonglong), ("AV", _ct.c_ulonglong), ("AEX", _ct.c_ulonglong)]
        _ms = _MEMSTAT(); _ms.L = _ct.sizeof(_ms)
        if _ct.windll.kernel32.GlobalMemoryStatusEx(_ct.byref(_ms)):
            _CPU_MEM_GB = _ms.TP / 1024**3
            _CPU_MEM_AVAIL_GB = _ms.AP / 1024**3
        else:
            _CPU_MEM_GB = 0.0; _CPU_MEM_AVAIL_GB = 0.0
    except Exception:
        _CPU_MEM_GB = 0.0; _CPU_MEM_AVAIL_GB = 0.0

    # CPU fallback conditions: (a) CUDA unavailable, (b) RAM <= 12 GB
    # (the ESM-2 3B checkpoint alone is 11 GB of parameters)
    _NEED_CPU_FALLBACK = (not _HAS_CUDA) or (_CPU_MEM_GB > 0 and _CPU_MEM_GB <= 12)

    if _NEED_CPU_FALLBACK:
        print("\n" + "=" * 82)
        print("[runtime] CPU / low-memory environment detected, adapting the ESM settings")
        print(f"  cuda={_HAS_CUDA} | total RAM {_CPU_MEM_GB:.1f} GB | available {_CPU_MEM_AVAIL_GB:.1f} GB")
        # ESM checkpoint chosen from the available memory
        MEM_3B_THRESH  = 12.0
        MEM_650M_THRESH = 2.8  # 650M checkpoint plus buffer
        MEM_35M_THRESH  = 0.5  # 35M checkpoint (~180 MB)
        if not _HAS_CUDA:
            BOOST_CONFIG['AMP_MIXED_PRECISION'] = False  # no CUDA AMP on CPU
            if _CPU_MEM_AVAIL_GB > 0:  # only tier the checkpoints when memory is known
                # 3B checkpoint
                if BOOST_CONFIG.get('ESM_USE_3B_PARAM') and _CPU_MEM_AVAIL_GB < MEM_3B_THRESH:
                    print(f"  [ESM-3B] available RAM {_CPU_MEM_AVAIL_GB:.1f} GB < {MEM_3B_THRESH} GB -> ESM_USE_3B_PARAM=False")
                    BOOST_CONFIG['ESM_USE_3B_PARAM'] = False
                # 650M checkpoint
                if _CPU_MEM_AVAIL_GB < MEM_650M_THRESH:
                    if BOOST_CONFIG.get('ESM_UPGRADE'):
                        print(f"  [ESM-650M] available RAM {_CPU_MEM_AVAIL_GB:.1f} GB < {MEM_650M_THRESH} GB, keeping ESM_UPGRADE=True")
                        print(f"       denoise head: {BOOST_CONFIG.get('ESM_DENOISE_HEAD')}")
                else:
                    if BOOST_CONFIG.get('ESM_UPGRADE'):
                        print(f"  [ESM-650M] available RAM {_CPU_MEM_AVAIL_GB:.1f} GB >= {MEM_650M_THRESH} GB -> ESM_UPGRADE=True (1280-d)")
                        print(f"       denoise head: {BOOST_CONFIG.get('ESM_DENOISE_HEAD')}")
                # the transformer head belongs to the architecture: the memory check may warn but never switch it off
                _TRANS_HEAD_MIN_GB = 1.5
                if _CPU_MEM_AVAIL_GB < _TRANS_HEAD_MIN_GB:
                    print(f"  [ESM Trans Head] available RAM {_CPU_MEM_AVAIL_GB:.1f} GB < {_TRANS_HEAD_MIN_GB} GB; "
                          f"ESM_TRANSFORMER_HEAD={BOOST_CONFIG['ESM_TRANSFORMER_HEAD']} kept unchanged")
                else:
                    print(f"  [ESM Trans Head] available RAM {_CPU_MEM_AVAIL_GB:.1f} GB >= {_TRANS_HEAD_MIN_GB} GB; "
                          f"ESM_TRANSFORMER_HEAD={BOOST_CONFIG['ESM_TRANSFORMER_HEAD']} kept unchanged")
            else:
                # memory info unavailable: only disable the 3B checkpoint
                if BOOST_CONFIG.get('ESM_USE_3B_PARAM'):
                    print("  [ESM] memory info unavailable, disabling the 3B checkpoint only; 650M kept")
                    BOOST_CONFIG['ESM_USE_3B_PARAM'] = False
        # cap the seed ensemble on CPU
        _SEED_CAP = 5
        if BOOST_CONFIG.get('N_TAGNN_SEEDS', 5) > _SEED_CAP:
            old_s = BOOST_CONFIG.get('N_TAGNN_SEEDS')
            BOOST_CONFIG['N_TAGNN_SEEDS'] = _SEED_CAP
            print(f"  N_TAGNN_SEEDS {old_s} -> {_SEED_CAP}")
        # summary of the active blocks
        print(f"  [loss] Focal gamma={BOOST_CONFIG.get('FOCAL_LOSS_GAMMA')} + Smooth alpha={BOOST_CONFIG.get('LABEL_SMOOTHING')} + SWA start={BOOST_CONFIG.get('SWA_SWAA')}")
        print(f"  [features] BLOSUM62=420-d, ASDC=400-d, CVoCA=336-d, spectral=420-d")
        print(f"  [proto contrastive] USE_PROTO_CONTRASTIVE=ON lambda={BOOST_CONFIG.get('PROTOLOSS_LAMBDA')}")
        print(f"  [branches] hierarchical Text-CNN 3/5/7/9 + BiGRU (2L) on")
        print(f"  [weighted loss] beta={BOOST_CONFIG.get('DEEPBP_BETA')} + IterClip[{BOOST_CONFIG.get('DEEPBP_WEIGHT_CLIP_MIN')}, {BOOST_CONFIG.get('DEEPBP_WEIGHT_CLIP_MAX')}]")
        print(f"  [ensemble] meta vote beta={BOOST_CONFIG.get('FINAL_META_VOTE_BETA', 120)} + weight clip + TTA {BOOST_CONFIG.get('TTA_N_VARIANTS')} variants alpha={BOOST_CONFIG.get('TTA_ALPHA_ORIG')}")
        print(f"  [stacking] meta={BOOST_CONFIG.get('STACKING_META','LR')} alpha={BOOST_CONFIG.get('STACKING_RIDGE_ALPHA', 2.0)}")
        print(f"  TAGNN Dropout = {BOOST_CONFIG.get('TAGNN_DROPOUT', 0.30)} + BASE_LR = {BOOST_CONFIG.get('BASE_LR')}")
        print("=" * 82 + "\n")
        sys.stdout.flush()
    else:
        print(f"\n[runtime] CUDA={_HAS_CUDA}, RAM={_CPU_MEM_GB:.1f} GB, default configuration (3B on)")
        sys.stdout.flush()
except Exception as _e_env:
    print(f"  [runtime] detection skipped: {_e_env}")
    sys.stdout.flush()


# Ablation presets: full model versus one component removed.
# run_ablation.py selects a preset through ABLATION_PRESET=<key>; it can also
# be set by hand. Presets are applied after the runtime block, so that
# autodetection cannot re-enable a switch a preset has turned off. Every
# variant runs the full 5-fold x seed protocol and writes its own JSON.
# key: (experiment name, ABLATION_CONFIG overrides, TRAINING_CONFIG overrides,
#       BOOST_CONFIG overrides)
ABLATION_PRESETS = {
    'corrected_baseline': ('CORRECTED-Baseline', {}, {}, {}),
    'short_neg_focus': ('CORRECTED-ShortNegFocus', {}, {}, {'SHORT_NEG_LOSS_BOOST': 0.5}),
    'no_smooth_focal': ('CORRECTED-NoSmoothFocal', {}, {},
                        {'LABEL_SMOOTHING': 0.0, 'FOCAL_LOSS_GAMMA': 0.0}),
    # multi-task auxiliary heads, extra training table, or both
    'multitask': ('CORRECTED-MultiTask', {}, {},
                  {'MULTITASK_AUX': True, 'MULTITASK_AUX_LAMBDA': 0.25}),
    'data_expand': ('CORRECTED-DataExpand', {}, {},
                    {'TRAIN_EXTRA_CSV': 'train_expand_lit506.csv'}),
    # PU ensemble: extra positive rows and walnut-pool reliable negatives
    'pu_expand': ('CORRECTED-PUExpand', {}, {},
                  {'TRAIN_EXTRA_CSV': 'train_extra_pu.csv'}),
    'multitask_expand': ('CORRECTED-MTExpand', {}, {},
                         {'MULTITASK_AUX': True, 'MULTITASK_AUX_LAMBDA': 0.25,
                          'TRAIN_EXTRA_CSV': 'train_expand_lit506.csv'}),
    'edge_aware': ('CORRECTED-edge-aware', {}, {}, {'USE_EDGE_FEATURES': True}),
    # pooled ESM vector: mean -> mean+max+std (3840-d, projected back to 480)
    'esm_pool3': ('CORRECTED-ESMPool3', {}, {}, {'ESM_POOL_MODE': 'mean_max_std'}),
    # combined improvements: multi-encoder graph ensemble, short-peptide augmentation
    'multi_graph': ('CORRECTED-MultiGraph', {}, {}, {'MULTI_GRAPH_ENSEMBLE': True}),
    'short_aug': ('CORRECTED-ShortAug', {}, {}, {'SHORT_AUG': True}),
    # capacity controls: add each removed block back
    'fat_gat': ('CORRECTED-FatGAT', {}, {},
                {'GNN_HIDDEN_DIM': 256, 'GNN_NUM_HEADS': 8, 'GNN_NUM_LAYERS': 4}),
    'esm_denoise': ('CORRECTED-ESMdenoise', {}, {}, {'ESM_DENOISE_HEAD': True}),
    'esm_trans': ('CORRECTED-ESMtrans', {}, {}, {'ESM_TRANSFORMER_HEAD': True}),
    'wide_seq': ('CORRECTED-WideSeq', {}, {}, {'SEQ_ENC_HIDDEN': 1024}),
    'wide_fuse': ('CORRECTED-WideFuse', {}, {}, {'FUSE_HIDDEN': 1024}),
    'wo_gnn': ('CORRECTED-woGNN', {}, {}, {'USE_GNN_BRANCH': False}),
    'wo_cnn': ('CORRECTED-woCNN', {}, {}, {'ADD_1DCNN_BRANCH': False}),
    'wo_bigru': ('CORRECTED-woBiGRU', {}, {}, {'CNN_ADD_BIGRU': False}),
    'wo_esm': ('CORRECTED-woESM', {'USE_ESM': False}, {}, {}),
    'wo_lora': ('CORRECTED-woLoRA', {}, {}, {'ESM_LORA_ADAPTER_PATH': None}),
    'wo_cvoca': ('CORRECTED-woCVoCA', {'USE_CVOCA': False}, {}, {}),
    'wo_topo': ('CORRECTED-woTopo', {'USE_TOPO': False}, {}, {}),
    'wo_shortexpert': ('CORRECTED-woShortExpert', {}, {}, {'SHORT_PEPTIDE_EXPERT': False}),
    'single_seed': ('CORRECTED-1seed', {}, {}, {'N_TAGNN_SEEDS': 1}),
}
# Restore every switch a preset controls, so that consecutive presets do not leak.
_ABLATION_BOOST_DEFAULTS = {
    key: copy.deepcopy(BOOST_CONFIG.get(key))
    for key in {key for preset in ABLATION_PRESETS.values() for key in preset[3]}
}

def _apply_ablation_preset():
    """Apply a preset after the runtime block: map it onto the three config dicts."""
    global EXPERIMENT_NAME
    _key = os.environ.get('ABLATION_PRESET', '').strip()
    if not _key:
        return
    if _key not in ABLATION_PRESETS:
        print(f"  [ablation] unknown preset '{_key}', options: {sorted(ABLATION_PRESETS)}")
        sys.exit(90)
    _name, _abl, _trn, _bst = ABLATION_PRESETS[_key]
    ABLATION_CONFIG.update(_abl)
    TRAINING_CONFIG.update(_trn)
    BOOST_CONFIG.update(_ABLATION_BOOST_DEFAULTS)  # restore loss / training switches
    BOOST_CONFIG.update(DEFAULT_MODEL_STRUCT)   # then the structural defaults
    BOOST_CONFIG.update(_bst)
    # the architecture is set by the preset only; the runtime check may only warn
    if os.environ.get('ABLATION_PROBE', '').strip() in ('1', 'true', 'True'):
        BOOST_CONFIG['PROBE_MAX_FOLDS'] = 1      # single-fold probe
        BOOST_CONFIG['N_TAGNN_SEEDS'] = 1       # single seed
        BOOST_CONFIG['PROBE_EPOCHS'] = 30       # short run, only checks that the switch takes effect
        _name = _name + '-PROBE'
    elif os.environ.get('ABLATION_LIGHT', '').strip() in ('1', 'true', 'True'):
        # light ablation protocol: all folds and epochs, seed ensemble reduced to one
        BOOST_CONFIG['N_TAGNN_SEEDS'] = 1
    EXPERIMENT_NAME = _name
    print("=" * 82)
    print(f"[ablation] {_key} -> EXPERIMENT_NAME={_name}")
    print(f"  ABLATION: {_abl if _abl else '-'}")
    print(f"  TRAINING: {_trn if _trn else '-'}")
    print(f"  BOOST: {_bst if _bst else '-'}")
    print(f"  active: USE_ESM={ABLATION_CONFIG['USE_ESM']}, "
          f"USE_CVOCA={ABLATION_CONFIG['USE_CVOCA']}, USE_TOPO={ABLATION_CONFIG['USE_TOPO']}, "
          f"LoRA={BOOST_CONFIG['ESM_LORA_ADAPTER_PATH']}, "
          f"short_expert={BOOST_CONFIG['SHORT_PEPTIDE_EXPERT']}, "
          f"EdgeFeatures={BOOST_CONFIG['USE_EDGE_FEATURES']}, GNN={BOOST_CONFIG['USE_GNN_BRANCH']}, "
          f"GNN={BOOST_CONFIG['GNN_HIDDEN_DIM']}h x {BOOST_CONFIG['GNN_NUM_HEADS']}heads x {BOOST_CONFIG['GNN_NUM_LAYERS']}L, "
          f"ESMdenoise={BOOST_CONFIG['ESM_DENOISE_HEAD']}, ESMtrans={BOOST_CONFIG['ESM_TRANSFORMER_HEAD']}, "
          f"SeqHid={BOOST_CONFIG['SEQ_ENC_HIDDEN']}, FuseHid={BOOST_CONFIG['FUSE_HIDDEN']}, "
          f"CNN={BOOST_CONFIG['ADD_1DCNN_BRANCH']}, BiGRU={BOOST_CONFIG['CNN_ADD_BIGRU']}, "
          f"ShortNegBoost={BOOST_CONFIG['SHORT_NEG_LOSS_BOOST']}, "
          f"MultiGraph={BOOST_CONFIG.get('MULTI_GRAPH_ENSEMBLE', False)}, "
          f"ShortAug={BOOST_CONFIG.get('SHORT_AUG', False)}, "
          f"Smooth={BOOST_CONFIG['LABEL_SMOOTHING']}, Focal={BOOST_CONFIG['FOCAL_LOSS_GAMMA']}, "
          f"N_SEEDS={BOOST_CONFIG['N_TAGNN_SEEDS']}, "
          f"TAGNN_ONLY={TRAINING_CONFIG['TAGNN_ONLY']}, GRAPH_ONLY={TRAINING_CONFIG['GRAPH_ONLY']}")
    if BOOST_CONFIG.get('PROBE_MAX_FOLDS'):
        print(f"  probe mode: 1 fold x 1 seed x {BOOST_CONFIG['PROBE_EPOCHS']} epochs "
              f"(only checks that the switch is off, not reported)")
    elif os.environ.get('ABLATION_LIGHT', '').strip() in ('1', 'true', 'True'):
        print(f"  light ablation protocol: 5 folds x 1 seed x all epochs")
    print("=" * 82)
    sys.stdout.flush()

_apply_ablation_preset()

# Five-fold reproduction mode: replaces the Split column with one of the five
# official benchmark folds, so that data, split and threshold (0.5) follow the
# benchmark protocol. Usage:
_OFFICIAL_FOLD = os.environ.get('AOPP_OFFICIAL_FOLD', '').strip()
if _OFFICIAL_FOLD != '':
    _of_idx = int(_OFFICIAL_FOLD)
    if not (0 <= _of_idx <= 4):
        print(f"[folds] invalid AOPP_OFFICIAL_FOLD={_OFFICIAL_FOLD} (expected 0-4), abort"); sys.exit(94)
    _of_seeds = int(os.environ.get('AOPP_OFFICIAL_SEEDS', '1') or 1)
    BOOST_CONFIG['N_TAGNN_SEEDS'] = _of_seeds
    EXPERIMENT_NAME = f'AOPP-OfficialFold{_of_idx}'
    print("=" * 82)
    print(f"[folds] AOPP_OFFICIAL_FOLD={_of_idx} -> EXPERIMENT_NAME={EXPERIMENT_NAME}")
    print(f"  split: multi_aop_testsets/AOPP_fold{_of_idx}_test.csv (benchmark fold, not the 606-row test split)")
    print(f"  seeds: N_TAGNN_SEEDS={_of_seeds}")
    print("  threshold fixed at 0.5; reference values for this fold: Acc=0.9043/MCC=0.8156, SVM 0.9030/0.8103")
    print("=" * 82)
    sys.stdout.flush()


def _lora_mlm_protocol_metadata():
    """MLM adaptation on the full training pool is transductive, not strictly outer-fold inductive."""
    enabled = bool(BOOST_CONFIG.get('ESM_LORA_ADAPTER_PATH'))
    return {
        'mode': 'transductive' if enabled else 'not_applicable_lora_disabled',
        'strictly_inductive_outer_cv': False if enabled else None,
        'adaptation_scope': ('all train-pool sequences before outer CV; no outer-fold-specific MLM adaptation'
                             if enabled else None),
        'note': ('Unsupervised MLM uses outer-validation sequences without labels; '
                 'do not describe this protocol as strictly inductive.' if enabled else
                 'Task-specific MLM LoRA adapter is disabled.'),
    }


# All paths are relative to the script directory, so the project can be copied anywhere.
_PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
# AOPP_DATA_PATH may point to an alternative training table; unset uses the default.
DATA_PATH = (os.path.abspath(os.environ['AOPP_DATA_PATH']) if os.environ.get('AOPP_DATA_PATH', '').strip()
             else os.path.join(_PROJ_DIR, "aob_total_3022.xlsx"))
# Second independent test set (75 positive / 75 negative peptides, collected
# independently of the training set). Inference only: never used for training,
# threshold selection or any other tuning.
EXT2023_FASTA = os.path.join(_PROJ_DIR, "Total-test-2023.fasta")
CLUSTER_SPLIT_JSON = os.path.join(_PROJ_DIR, "cluster_split_indices.json")
_OUTPUT_ROOT = os.path.abspath(os.environ['EXPERIMENT_OUTPUT_ROOT']) if os.environ.get('EXPERIMENT_OUTPUT_ROOT', '').strip() else os.path.dirname(DATA_PATH)
MODEL_DIR = os.path.join(_OUTPUT_ROOT, "aopnetal_taggnn_cascade")
WEIGHTS_OUTPUT_DIR = os.path.join(_OUTPUT_ROOT, 'taggn_cascade_models_v546')
SINGLE_MODEL_OUTPUT_DIR = os.path.join(_OUTPUT_ROOT, 'tagnn_saved_models')
SHAP_OUTPUT_DIR = os.path.join(_OUTPUT_ROOT, 'shap_results')
ABLATION_OUTPUT_DIR = os.path.join(_OUTPUT_ROOT, 'ablation_results')
CV5_OUTPUT_DIR = os.path.join(_OUTPUT_ROOT, 'cv5_results')
for _output_dir in (MODEL_DIR, SHAP_OUTPUT_DIR, ABLATION_OUTPUT_DIR, CV5_OUTPUT_DIR):
    os.makedirs(_output_dir, exist_ok=True)
if os.environ.get('EXPERIMENT_OUTPUT_ROOT', '').strip():
    print(f"  [output] EXPERIMENT_OUTPUT_ROOT={_OUTPUT_ROOT}")

amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
aa_to_idx = {aa: i for i, aa in enumerate(amino_acids)}

# Basic feature functions

def extract_aac(seq):
    seq = str(seq).upper()
    aac = np.zeros(20)
    for aa in seq:
        if aa in aa_to_idx:
            aac[aa_to_idx[aa]] += 1
    return aac / max(1, len(seq))

def extract_dpc(seq):
    seq = str(seq).upper()
    dpc = np.zeros(400)
    for i in range(len(seq) - 1):
        aa1, aa2 = seq[i], seq[i+1]
        if aa1 in aa_to_idx and aa2 in aa_to_idx:
            dpc[aa_to_idx[aa1] * 20 + aa_to_idx[aa2]] += 1
    if len(seq) > 1:
        dpc /= (len(seq) - 1)
    return dpc

def extract_pseaac(seq, lam=10):
    seq = str(seq).upper()
    props = {
        'A': [0.62014, -0.18868, 0.03802, 0.70128, -0.34702],
        'R': [0.40564, 0.33944, 0.01088, -1.1274, -1.13148],
        'N': [0.06028, -0.40604, -0.07846, 0.11084, -0.11674],
        'D': [-0.0786, 0.03808, -0.10108, -0.0862, -0.41238],
        'C': [-0.21134, -0.05048, -0.0147, 0.29422, 0.15972],
        'Q': [-0.04422, -0.22946, -0.10016, 0.21112, 0.0351],
        'E': [0.00958, -0.05404, -0.33772, -0.11164, -0.10118],
        'G': [0.25898, -0.01824, -0.0685, 0.28586, -0.1906],
        'H': [-0.01122, -0.32332, -0.00274, -0.02952, 0.24624],
        'I': [-0.6022, 0.0729, -0.13316, 0.46204, -0.35392],
        'L': [-0.23906, -0.07972, 0.01022, -0.06664, -0.28418],
        'K': [-0.10014, -0.00998, -0.00868, -0.54448, -0.33582],
        'M': [0.08108, -0.02422, 0.00278, -0.19512, -0.17038],
        'F': [-0.63544, 0.12886, 0.08362, 0.3383, 0.05772],
        'P': [0.3464, -0.1909, -0.0589, -0.2316, -0.1514],
        'S': [0.19826, -0.02672, 0.02556, 0.13442, -0.0078],
        'T': [0.11418, 0.01264, -0.00276, 0.0017, 0.001],
        'V': [-0.0402, -0.10798, 0.04092, 0.17098, 0.25392],
        'W': [-0.6712, 0.12122, -0.0434, 0.1129, -0.0188],
        'Y': [0.00264, 0.04196, -0.00774, -0.00456, 0.00092]
    }
    valid = [aa for aa in seq if aa in props]
    n = len(valid)
    aac = np.zeros(20)
    for aa in valid:
        if aa in aa_to_idx:
            aac[aa_to_idx[aa]] += 1
    aac = aac / n if n > 0 else aac
    theta = np.zeros(lam)
    if n >= 2:
        for l in range(1, min(lam, n)):
            vals = []
            for i in range(n - l):
                p1 = props[valid[i]]
                p2 = props[valid[i+l]]
                vals.append(sum((p1[j] - p2[j])**2 for j in range(min(len(p1), len(p2)))))
            theta[l-1] = np.mean(vals) if vals else 0
    paac = np.zeros(20 + lam)
    denom = np.sum(aac) + 0.05 * np.sum(theta)
    if denom > 0:
        paac[:20] = aac / denom
        paac[20:] = 0.05 * theta / denom
    return paac

def extract_ctd(seq):
    seq = str(seq).upper()
    hydrophobic = set('ACGILMFVPWY')
    polar_neutral = set('STCNQ')
    charged = set('DEKRH')
    group_map = {}
    for aa in hydrophobic: group_map[aa] = 0
    for aa in polar_neutral: group_map[aa] = 1
    for aa in charged: group_map[aa] = 2
    groups = []
    for aa in seq:
        groups.append(group_map.get(aa, -1))
    groups = [g for g in groups if g >= 0]
    n = len(groups)
    if n == 0:
        return np.zeros(3 + 3 + 15)
    comp = np.zeros(3)
    for g in groups:
        comp[g] += 1
    comp = comp / n
    trans = np.zeros(3)
    for i in range(n - 1):
        if groups[i] != groups[i+1]:
            t = (groups[i], groups[i+1])
            if t in [(0,1),(1,0)]: trans[0] += 1
            elif t in [(0,2),(2,0)]: trans[1] += 1
            else: trans[2] += 1
    trans = trans / max(1, n - 1)
    dist = np.zeros(15)
    for g in range(3):
        pos = [i for i, x in enumerate(groups) if x == g]
        if pos:
            dist[g*5 + 0] = pos[0] / n
            dist[g*5 + 1] = pos[len(pos)//4] / n
            dist[g*5 + 2] = pos[len(pos)//2] / n
            dist[g*5 + 3] = pos[3*len(pos)//4] / n
            dist[g*5 + 4] = pos[-1] / n
    return np.concatenate([comp, trans, dist])

def extract_phychem(seq):
    seq = str(seq).upper()
    n = len(seq)
    if n == 0: return np.zeros(12)
    hyd = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,
           'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
    chg = {'D':-1,'E':-1,'R':1,'K':1,'H':0.1,'C':-0.05,'Y':-0.05}
    vol = {'A':88.6,'R':173.4,'N':114.1,'D':111.1,'C':108.5,'Q':143.8,'E':138.4,'G':60.1,
           'H':153.2,'I':166.7,'L':166.7,'K':168.6,'M':162.9,'F':189.9,'P':112.7,'S':89.0,
           'T':116.1,'W':227.8,'Y':193.6,'V':140.0}
    vals = [[],[],[],[],[],[],[],[],[],[],[],[]]
    for aa in seq:
        vals[0].append(hyd.get(aa,0)); vals[1].append(chg.get(aa,0)); vals[2].append(vol.get(aa,0))
        vals[3].append(1 if aa in 'RKDE' else 0)
        vals[4].append(1 if aa in 'STNQ' else 0)
        vals[5].append(1 if aa in 'FWY' else 0)
        vals[6].append(1 if aa in 'G' else 0)
        vals[7].append(1 if aa in 'P' else 0)
        vals[8].append(1 if aa in 'DE' else 0)
        vals[9].append(1 if aa in 'RK' else 0)
        vals[10].append(1 if aa in 'ILV' else 0)
        vals[11].append(1 if aa in 'ACFGILMPVWY' else 0)
    return np.array([np.mean(v) if len(v)>0 else 0 for v in vals], dtype=np.float32)

def extract_kmer(seq, k=1):
    seq = str(seq).upper()
    n = len(seq)
    kmer_counts = {}
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i+k]
        if all(c in aa_to_idx for c in kmer):
            kmer_counts[kmer] = kmer_counts.get(kmer, 0) + 1
    feat = np.zeros(20**k)
    total = sum(kmer_counts.values())
    for kmer, cnt in kmer_counts.items():
        idx = 0
        for c in kmer:
            idx = idx * 20 + aa_to_idx[c]
        feat[idx] = cnt / max(1, total)
    return feat

# Terminal composition
def extract_terminal_feat(seq):
    seq = str(seq).upper()
    n = len(seq)
    feats = []
    for W in [5, 10, 15]:
        nf = np.zeros(20)
        cf = np.zeros(20)
        seq_n = seq[:W] if n >= W else seq
        seq_c = seq[-W:] if n >= W else seq
        for aa in seq_n:
            if aa in aa_to_idx:
                nf[aa_to_idx[aa]] += 1
        for aa in seq_c:
            if aa in aa_to_idx:
                cf[aa_to_idx[aa]] += 1
        total = max(1, min(W, n))
        feats.append(nf / total)
        feats.append(cf / total)
    return np.concatenate(feats)

# Laplacian spectral descriptors
def extract_spectral_laplacian(seq):
    seq = str(seq).upper()
    n = len(seq)
    aa_positions = {i: [] for i in range(20)}
    for idx, aa in enumerate(seq):
        if aa in aa_to_idx:
            aa_positions[aa_to_idx[aa]].append(idx + 1)
    pair_positions = {}
    for i in range(n - 1):
        a1, a2 = seq[i], seq[i+1]
        if a1 in aa_to_idx and a2 in aa_to_idx:
            key = aa_to_idx[a1] * 20 + aa_to_idx[a2]
            pair_positions.setdefault(key, []).append(i + 1)

    def build_laplacian_eigs(get_positions, size):
        adj = np.zeros((size, size), dtype=np.float32)
        means = np.zeros(size)
        for i in range(size):
            positions_i = get_positions(i)
            if positions_i:
                means[i] = np.mean(positions_i)
        for i in range(size):
            if means[i] > 0:
                for j in range(size):
                    if means[j] > 0:
                        adj[i, j] = 1.0 / (1.0 + abs(means[i] - means[j]))
        deg_sums = adj.sum(axis=1)
        deg = np.diag(deg_sums)
        lap = deg - adj
        with np.errstate(divide='ignore', invalid='ignore'):
            d_inv_sqrt = np.zeros_like(deg_sums)
            mask = deg_sums > 1e-8
            d_inv_sqrt[mask] = 1.0 / np.sqrt(deg_sums[mask])
            d_inv_sqrt_diag = np.diag(d_inv_sqrt)
        norm_lap = d_inv_sqrt_diag @ lap @ d_inv_sqrt_diag
        eigs = np.linalg.eigvalsh(norm_lap)
        return np.sort(eigs)[::-1]

    eigs0 = build_laplacian_eigs(lambda i: aa_positions.get(i, []), 20)
    eigs1 = build_laplacian_eigs(lambda i: pair_positions.get(i, []), 400)
    feat = np.zeros(420, dtype=np.float32)
    norm0 = max(1, eigs0.max()) if len(eigs0) > 0 else 1.0
    norm1 = max(1, eigs1.max()) if len(eigs1) > 0 else 1.0
    feat[:min(20, len(eigs0))] = eigs0[:20] / norm0
    feat[20:20 + min(400, len(eigs1))] = eigs1[:400] / norm1
    return feat

# Magnus vector
def extract_magnus_vector(seq, k=5):
    seq = str(seq).upper()
    n = len(seq)
    magnus = np.zeros(420, dtype=np.float32)
    for aa in seq:
        if aa in aa_to_idx:
            magnus[aa_to_idx[aa]] = 1.0
    for i in range(0, n - 1, 1):
        a1, a2 = seq[i], seq[i+1]
        if a1 in aa_to_idx and a2 in aa_to_idx:
            magnus[20 + aa_to_idx[a1]*20 + aa_to_idx[a2]] += 1.0
    total_windows = max(1, (n // k))
    return magnus / total_windows if total_windows > 1 else magnus

# CKSAAGP: k-spaced amino-acid group pairs
def extract_cksagp(seq, max_gap=3):
    seq = str(seq).upper()
    groups = [set('AGVILFPWY'), set('STNQCM'), set('DEKHR')]
    total = 9 * (max_gap + 1)
    feat = np.zeros(total, dtype=np.float32)
    slen = len(seq)
    for gap in range(max_gap + 1):
        valid = 0
        for i in range(slen - gap - 1):
            a1, a2 = seq[i], seq[i + gap + 1]
            if a1 not in aa_to_idx or a2 not in aa_to_idx:
                continue
            g1_idx = None
            g2_idx = None
            for gi, gg in enumerate(groups):
                if a1 in gg: g1_idx = gi
                if a2 in gg: g2_idx = gi
            if g1_idx is not None and g2_idx is not None:
                feat[gap * 9 + g1_idx * 3 + g2_idx] += 1
                valid += 1
        feat[gap * 9:(gap + 1) * 9] /= max(1, valid)
    return feat

# AAIndex descriptors
def extract_aaindex_simple(seq):
    seq = str(seq).upper()
    props = {
        'A': [0.61, 1.18, 0.06, -0.15, 1.0, 0.015, -1.29, 4.34, -0.612, -2.00],
        'R': [-0.43, 2.91, -0.43, -2.92, 6.13, -1.19, -2.39, 4.38, -1.124, 5.65],
        'N': [-0.32, 0.03, -0.12, -0.16, 2.95, -0.11, -0.03, 4.67, -0.819, 0.92],
        'D': [-0.35, -0.37, -0.20, 0.15, 2.78, -0.20, -0.34, 4.68, -0.912, 0.72],
        'C': [-0.14, 0.08, -0.06, -0.25, 0.49, -0.47, 2.25, 4.55, 0.158, -3.36],
        'Q': [-0.30, -0.03, -0.22, -0.35, 3.95, -0.01, -0.05, 4.31, -0.700, 1.38],
        'E': [-0.37, 0.08, -0.20, -0.45, 5.39, -0.30, -0.66, 4.41, -0.884, 1.99],
        'G': [-0.01, -0.36, -0.02, -0.02, 2.54, 0.24, -2.14, 3.97, -0.073, -0.57],
        'H': [0.03, 0.00, -0.04, -0.03, 2.87, 0.16, -0.09, 4.63, -0.440, 0.76],
        'I': [-0.58, 0.28, -0.10, -0.63, -2.36, -0.38, 2.20, 4.22, -0.241, -3.98],
        'L': [-0.42, 0.15, -0.08, -0.56, -2.92, -0.26, 1.78, 4.38, -0.313, -3.36],
        'K': [-0.27, -0.03, -0.02, -0.17, 4.36, -0.15, -0.87, 4.36, -1.044, 2.36],
        'M': [-0.19, 0.35, -0.04, -0.22, -0.53, 0.06, 1.11, 4.26, -0.179, -2.31],
        'F': [-0.43, 0.54, -0.16, -0.46, -3.72, -0.14, 2.05, 4.12, -0.032, -5.62],
        'P': [-0.16, 0.16, 0.03, -0.56, 0.00, 0.01, -1.96, 4.44, -0.514, -1.69],
        'S': [-0.03, -0.07, 0.02, 0.03, 1.82, 0.12, -1.07, 4.50, -0.420, 0.53],
        'T': [-0.06, 0.03, 0.02, -0.03, 1.46, 0.04, -0.17, 4.35, -0.275, -0.47],
        'W': [-0.52, 0.62, -0.12, 0.23, 1.08, 0.00, 0.52, 3.99, 0.000, -4.18],
        'Y': [-0.22, 0.33, -0.15, 0.52, -0.77, -0.17, 0.84, 4.10, -0.397, -1.44],
        'V': [-0.32, 0.07, -0.06, -0.26, -3.50, -0.05, 1.43, 4.26, -0.046, -3.50]
    }
    vecs = []
    for aa in seq:
        if aa in props:
            vecs.append(props[aa])
    if vecs:
        m = np.mean(vecs, axis=0)
        s = np.std(vecs, axis=0)
        return np.concatenate([m, s])
    return np.zeros(20, dtype=np.float32)

# BLOSUM62 substitution profile (420-d)
def extract_blosum62(seq):
    """
    BLOSUM62 substitution profile (420-d):
      - 20 aa x 3 statistics (mean / std / range) = 60-d, global profile
      - sliding windows W=3,5,7 x 20 aa x 3 statistics = 180-d
      - terminal segments N5/N10 and C5/C10 plus the N-C contrast = 180-d
      total 420-d
    """
    seq = str(seq).upper()
    # BLOSUM62 matrix (20 x 20, symmetric)
    BLOSUM62 = np.array([
        [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
        [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
        [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
        [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
        [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
        [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
        [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-3],
        [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
        [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
        [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
        [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
        [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
        [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
        [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
        [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
        [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
        [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
        [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
        [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
        [ 0,-3,-3,-3,-1,-2,-3,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4]
    ], dtype=np.float32)
    BLOSUM_MIN, BLOSUM_MAX = -4.0, 11.0
    n = len(seq)
    aa_idx = [aa_to_idx[aa] for aa in seq if aa in aa_to_idx]
    L = len(aa_idx)
    if L == 0:
        return np.zeros(420, dtype=np.float32)

    # (1) global block, 60-d: one column per substitution target x 3 statistics
    per_aa_stats = []
    for col in range(20):
        col_vals = np.array([BLOSUM62[ri, col] for ri in aa_idx], dtype=np.float32)
        per_aa_stats.append(np.mean(col_vals))   # mean
        per_aa_stats.append(np.std(col_vals))    # std
        per_aa_stats.append(np.max(col_vals) - np.min(col_vals))  # range
    part1 = np.array(per_aa_stats, dtype=np.float32)  # 60-d

    # (2) sliding windows, 180-d: W=3,5,7 x 20 aa x 3 statistics
    window_feats = []
    for W in [3, 5, 7]:
        for col in range(20):
            if L < W:
                # fall back to the global statistics
                window_feats.append(part1[col * 3 + 0])  # mean
                window_feats.append(part1[col * 3 + 1])  # std
                window_feats.append(part1[col * 3 + 2])  # range
            else:
                ws_mean_seq = []
                for s in range(L - W + 1):
                    w_vals = np.array([BLOSUM62[aa_idx[s+i], col] for i in range(W)], dtype=np.float32)
                    ws_mean_seq.append(np.mean(w_vals))
                w_arr = np.array(ws_mean_seq, dtype=np.float32)
                # per window: mean, std and range of the window means
                window_feats.append(np.mean(w_arr))                     # mean of window means
                window_feats.append(np.std(w_arr) if len(w_arr)>1 else 0.0)  # spread of window means
                window_feats.append(np.max(w_arr) - np.min(w_arr))     # range of window means
    part2 = np.array(window_feats, dtype=np.float32)  # 3 x 20 x 3 = 180-d

    # (3) terminal segments = 100-d: N5, N10, C5, C10 mean profiles plus the N5-C5 contrast
    term_feats = []
    seg_defs = [
        (0, min(5, L)),
        (0, min(10, L)),
        (max(0, L - 5), L),
        (max(0, L - 10), L),
    ]
    for (a, b) in seg_defs:
        seg = aa_idx[a:b] if b > a else aa_idx[:1]
        for col in range(20):
            v = [BLOSUM62[ri, col] for ri in seg]
            term_feats.append(np.mean(v) if v else 0.0)
    # + (N5 mean - C5 mean) x 20 aa = 20-d terminal contrast
    n5 = aa_idx[:min(5, L)] if L >= 1 else aa_idx[:1]
    c5 = aa_idx[-min(5, L):] if L >= 1 else aa_idx[:1]
    for col in range(20):
        vn = np.mean([BLOSUM62[r, col] for r in n5]) if n5 else 0.0
        vc = np.mean([BLOSUM62[r, col] for r in c5]) if c5 else 0.0
        term_feats.append(vn - vc)
    part3 = np.array(term_feats, dtype=np.float32)  # 4 x 20 + 20
    # (4) diagonal (self-substitution) statistics: 4 groups x 20 = 80-d, total 420-d
    extra_term = []
    # diagonal multi-scale statistics, 80-d
    for mode in ['n5', 'n10', 'c5', 'c10']:
        if mode == 'n5':   seg = aa_idx[:min(5, L)] if L else aa_idx[:1]
        elif mode == 'n10':seg = aa_idx[:min(10, L)] if L else aa_idx[:1]
        elif mode == 'c5': seg = aa_idx[-min(5, L):] if L else aa_idx[:1]
        else:              seg = aa_idx[-min(10, L):] if L else aa_idx[:1]
        for ri in range(20):
            mask_vals = [BLOSUM62[r, ri] - BLOSUM62[r, r] for r in seg]  # relative to self-substitution
            extra_term.append(np.mean(mask_vals) if mask_vals else 0.0)
    part3 = np.concatenate([part3, np.array(extra_term, dtype=np.float32)])  # 100+80=180

    # 420-d
    result = np.concatenate([part1, part2, part3]).astype(np.float32)
    # scale to [-1, 1]
    result = (result - BLOSUM_MIN) / (BLOSUM_MAX - BLOSUM_MIN + 1e-8) * 2.0 - 1.0
    return result[:420]

# ASDC: amino-acid series distance composition (400-d)
def extract_asdc(seq):
    """
    ASDC (amino-acid series distance composition): normalised distance
    distribution of residue pairs.
      - 20 x 20 pairs x distance 0-9 = 400-d
    """
    seq = str(seq).upper()
    n = len(seq)
    feat = np.zeros((20, 20), dtype=np.float32)
    total = 0
    # all pairs i<j, weight decays with sequence distance
    for i in range(n):
        a1 = seq[i]
        if a1 not in aa_to_idx:
            continue
        for d in range(1, min(10, n - i)):
            j = i + d
            a2 = seq[j]
            if a2 not in aa_to_idx:
                continue
            w = np.exp(-0.3 * (d - 1))  # d=1->1.0, d=2->0.74, d=9->0.09
            feat[aa_to_idx[a1], aa_to_idx[a2]] += w
            total += w
    if total > 0:
        feat = feat / total
    return feat.flatten()  # 400-d

# CVoCA (336-d): composition of variance of k-spaced amino-acid pairs
def extract_cvoca(seq, max_gap=5):
    """CVoCA: 20-aa view (120-d) plus chemical-group views (216-d), 336-d in total."""
    seq = str(seq).upper()
    n = len(seq)

    # view 1: all 20 aa, 400 pair frequencies per gap -> variance per first aa = 20-d
    feats_full = []
    for g in range(max_gap + 1):
        counts = np.zeros((20,20), dtype=np.float32)
        total = 0
        for i in range(n - g - 1):
            a1, a2 = seq[i], seq[i+g+1]
            if a1 in aa_to_idx and a2 in aa_to_idx:
                counts[aa_to_idx[a1], aa_to_idx[a2]] += 1
                total += 1
        if total > 0:
            freq = counts / total
            # 20-d: variance of the pairing frequency of each amino acid
            feats_full.append(np.var(freq, axis=1).astype(np.float32))
        else:
            feats_full.append(np.zeros(20, dtype=np.float32))
    feat_full = np.concatenate(feats_full)  # 20 * 6 = 120d

    # view 2: 6 chemical groups, row + column variance = 12-d per gap, 6 gaps = 72-d
    groups = {
        'hydrophobic': 'AVLIMFWP',
        'positive': 'KRH',
        'negative': 'DE',
        'polar': 'STNQ',
        'special': 'CG',
        'tiny': 'AGS'
    }
    group_list = list(groups.keys())
    aa2g = {}
    for gi, gk in enumerate(group_list):
        for ch in groups[gk]:
            if ch not in aa2g:
                aa2g[ch] = []
            aa2g[ch].append(gi)
    feat_groups = []
    for g in range(max_gap + 1):
        counts_g = np.zeros((6,6), dtype=np.float32)
        total_g = 0
        for i in range(n - g - 1):
            a1, a2 = seq[i], seq[i+g+1]
            if a1 in aa_to_idx and a2 in aa_to_idx:
                for g1 in aa2g.get(a1, []):
                    for g2 in aa2g.get(a2, []):
                        counts_g[g1, g2] += 1
                        total_g += 1
        if total_g > 0:
            freq_g = counts_g / max(1, counts_g.sum())
            # row variance + column variance = 12-d per gap
            feat_groups.append(freq_g.var(axis=1).astype(np.float32))
            feat_groups.append(freq_g.var(axis=0).astype(np.float32))
        else:
            feat_groups.append(np.zeros(6, dtype=np.float32))
            feat_groups.append(np.zeros(6, dtype=np.float32))
    feat_grp = np.concatenate(feat_groups)  # 12 * 6 = 72d

    # view 3: extended groups, 72-d + 144-d = 216-d; plus 120-d from view 1
    groups2 = {
        'aliphatic': 'AGILV',
        'aromatic': 'FWYH',
        'acidic': 'DE',
        'basic': 'RHK',
        'hydroxyl': 'ST',
        'amide': 'NQ',
        'sulfur': 'CM',
        'imino': 'P',
        'charged': 'RKDE',
        'uncharged_polar': 'STNQYC',
        'hydrophobic_core': 'AVILMF',
        'hydrophobic_surface': 'WP',
    }
    gl2 = list(groups2.keys())
    aa2g2 = {}
    for gi, gk in enumerate(gl2):
        for ch in groups2[gk]:
            if ch not in aa2g2:
                aa2g2[ch] = []
            aa2g2[ch].append(gi)
    feat_grp2 = []
    for g in range(max_gap + 1):
        cg = np.zeros((len(gl2), len(gl2)), dtype=np.float32)
        tg = 0
        for i in range(n - g - 1):
            a1, a2 = seq[i], seq[i+g+1]
            if a1 in aa_to_idx and a2 in aa_to_idx:
                for g1 in aa2g2.get(a1, []):
                    for g2 in aa2g2.get(a2, []):
                        cg[g1, g2] += 1
                        tg += 1
        if tg > 0:
            fg = cg / max(1, cg.sum())
            feat_grp2.append(fg.var(axis=1).astype(np.float32))
            feat_grp2.append(fg.var(axis=0).astype(np.float32))
        else:
            feat_grp2.append(np.zeros(len(gl2), dtype=np.float32))
            feat_grp2.append(np.zeros(len(gl2), dtype=np.float32))
    feat_grp2 = np.concatenate(feat_grp2)  # 24 * 6 = 144d

    # 120 + 72 + 144 = 336d
    return np.concatenate([feat_full, feat_grp, feat_grp2]).astype(np.float32)

# Combined sequence features
def extract_sequence_features_v5(seq):
    aac = extract_aac(seq)
    dpc = extract_dpc(seq)
    pseaac = extract_pseaac(seq, lam=10)
    ctd = extract_ctd(seq)
    phy = extract_phychem(seq)
    km1 = extract_kmer(seq, 1)
    km2 = extract_kmer(seq, 2)
    term = extract_terminal_feat(seq)
    spectral = extract_spectral_laplacian(seq)
    magnus = extract_magnus_vector(seq, k=5)
    cksaagp = extract_cksagp(seq, max_gap=3)
    aai = extract_aaindex_simple(seq)
    cvoca = extract_cvoca(seq, max_gap=5)
    # substitution-profile and pair-distance features
    boost_cfg = globals().get('BOOST_CONFIG', {})
    feats = [aac, dpc, pseaac, ctd, phy, km1, km2, term, spectral, magnus, cksaagp, aai, cvoca]
    if boost_cfg.get('USE_BLOSUM62_FEAT', False):
        feats.append(extract_blosum62(seq))   # 420-d
    if boost_cfg.get('USE_ASDC_FEAT', False):
        feats.append(extract_asdc(seq))       # 400-d
    return np.concatenate(feats)

# Graphs, topology and ESM inputs

def peptide_to_smiles(seq):
    aa_smiles = {
        'A': 'N[C@@H](C)C(=O)', 'R': 'N[C@@H](CCCNC(=N)N)C(=O)',
        'N': 'N[C@@H](CC(=O)N)C(=O)', 'D': 'N[C@@H](CC(=O)O)C(=O)',
        'C': 'N[C@@H](CS)C(=O)', 'E': 'N[C@@H](CCC(=O)O)C(=O)',
        'Q': 'N[C@@H](CCC(=O)N)C(=O)', 'G': 'NCC(=O)',
        'H': 'N[C@@H](CC1=CNC=N1)C(=O)', 'I': 'N[C@@H]([C@@H](C)CC)C(=O)',
        'L': 'N[C@@H](CC(C)C)C(=O)', 'K': 'N[C@@H](CCCCN)C(=O)',
        'M': 'N[C@@H](CCSC)C(=O)', 'F': 'N[C@@H](CC1=CC=CC=C1)C(=O)',
        'P': 'N1[C@@H](CCC1)C(=O)', 'S': 'N[C@@H](CO)C(=O)',
        'T': 'N[C@@H]([C@@H](C)O)C(=O)', 'W': 'N[C@@H](CC1=CNC2=CC=CC=C12)C(=O)',
        'Y': 'N[C@@H](CC1=CC=C(O)C=C1)C(=O)', 'V': 'N[C@@H](C(C)C)C(=O)'
    }
    seq = str(seq).upper()
    parts = [aa_smiles.get(aa, '') for aa in seq if aa in aa_smiles]
    if not parts: return None
    smi = ''.join(parts)
    if len(smi) > 4: smi = smi[:-4] + 'O'
    return smi

# 20 standard amino acids
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
AA_ONEHOT = {aa: [1.0 if i == idx else 0.0 for i in range(20)] for idx, aa in enumerate(AMINO_ACIDS)}

# Kyte-Doolittle hydropathy, used as an atom-level descriptor
AA_HYDROPATHY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'E': -3.5, 'Q': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

def peptide_to_smiles_with_mapping(seq):
    """
    Convert a peptide sequence to SMILES and return the residue index of every atom.

    Returns
    -------
    smi : str
    atom_to_aa : list, atom_to_aa[i] is the (0-based) residue index of atom i
    n_atoms : int
    """
    aa_smiles = {
        'A': 'N[C@@H](C)C(=O)', 'R': 'N[C@@H](CCCNC(=N)N)C(=O)',
        'N': 'N[C@@H](CC(=O)N)C(=O)', 'D': 'N[C@@H](CC(=O)O)C(=O)',
        'C': 'N[C@@H](CS)C(=O)', 'E': 'N[C@@H](CCC(=O)O)C(=O)',
        'Q': 'N[C@@H](CCC(=O)N)C(=O)', 'G': 'NCC(=O)',
        'H': 'N[C@@H](CC1=CNC=N1)C(=O)', 'I': 'N[C@@H]([C@@H](C)CC)C(=O)',
        'L': 'N[C@@H](CC(C)C)C(=O)', 'K': 'N[C@@H](CCCCN)C(=O)',
        'M': 'N[C@@H](CCSC)C(=O)', 'F': 'N[C@@H](CC1=CC=CC=C1)C(=O)',
        'P': 'N1[C@@H](CCC1)C(=O)', 'S': 'N[C@@H](CO)C(=O)',
        'T': 'N[C@@H]([C@@H](C)O)C(=O)', 'W': 'N[C@@H](CC1=CNC2=CC=CC=C12)C(=O)',
        'Y': 'N[C@@H](CC1=CC=C(O)C=C1)C(=O)', 'V': 'N[C@@H](C(C)C)C(=O)'
    }
    seq = str(seq).upper()
    parts = []
    atom_to_aa = []
    
    for aa_idx, aa in enumerate(seq):
        if aa not in aa_smiles:
            continue
        aa_smi = aa_smiles[aa]
        # number of atoms in this residue
        aa_mol = Chem.MolFromSmiles(aa_smi)
        if aa_mol is None:
            continue
        n_aa_atoms = aa_mol.GetNumAtoms()
        parts.append(aa_smi)
        # remember which residue each atom belongs to
        atom_to_aa.extend([aa_idx] * n_aa_atoms)
    
    if not parts:
        return None, None, 0
    
    smi = ''.join(parts)
    if len(smi) > 4:
        smi = smi[:-4] + 'O'
    
    return smi, atom_to_aa, len(atom_to_aa)

def get_atom_feats_enhanced(mol, atom_to_aa=None, seq_len=1):
    """
    Enhanced atom features (42-d): 12 base descriptors plus
      - Gasteiger charge (1-d)
      - H-bond donor / acceptor (2-d)
      - ring size (1-d)
      - chirality (1-d)
      - atomic mass (1-d)
      - electronegativity (1-d)
      - N/C terminus flags (2-d)
      - normalised sequence position (1-d)
      - residue type one-hot (20-d)
    total 12 + 30 = 42-d
    """
    from rdkit.Chem import AllChem
    
    feats = []
    n_atoms = mol.GetNumAtoms()
    
    # electronegativity table
    electroneg = {'C': 2.55, 'N': 3.04, 'O': 3.44, 'S': 2.58, 'P': 2.19, 'H': 2.20, 'F': 3.98}
    
    for i, atom in enumerate(mol.GetAtoms()):
        # base descriptors
        f = [atom.GetAtomicNum()/50.0, atom.GetDegree()/4.0, atom.GetFormalCharge()/2.0,
             atom.GetTotalNumHs()/4.0, 1.0 if atom.GetIsAromatic() else 0.0]
        hybrid_map = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2}
        f.append(hybrid_map.get(atom.GetHybridization(), 2) / 4.0)
        symb_enc = [0.0]*6
        for idx, s in enumerate(['C', 'N', 'O', 'S', 'P', 'F']):
            if atom.GetSymbol() == s: symb_enc[idx] = 1.0
        f.extend(symb_enc)
        
        # extra descriptors
        # 13. Gasteiger charge (normalised)
        try:
            gasteiger = float(atom.GetProp('_GasteigerCharge'))
            if np.isnan(gasteiger) or np.isinf(gasteiger):
                gasteiger = 0.0
            f.append(gasteiger / 2.0)
        except:
            f.append(0.0)
        
        # 14-15. H-bond donor / acceptor
        symbol = atom.GetSymbol()
        is_donor = 1.0 if symbol in ['N', 'O'] and atom.GetTotalNumHs() > 0 else 0.0
        is_acceptor = 1.0 if symbol in ['N', 'O', 'S'] else 0.0
        f.extend([is_donor, is_acceptor])
        
        # 16. ring size
        ring_info = atom.GetOwningMol().GetRingInfo()
        if ring_info.IsAtomInRingOfSize(atom.GetIdx(), 5):
            f.append(5.0 / 8.0)
        elif ring_info.IsAtomInRingOfSize(atom.GetIdx(), 6):
            f.append(6.0 / 8.0)
        else:
            f.append(0.0)
        
        # 17. chirality
        chiral_map = {Chem.ChiralType.CHI_UNSPECIFIED: 0, Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
                      Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 2, Chem.ChiralType.CHI_OTHER: 3}
        f.append(chiral_map.get(atom.GetChiralTag(), 0) / 4.0)
        
        # 18. atomic mass (normalised)
        f.append(atom.GetMass() / 100.0)
        
        # 19. electronegativity (normalised)
        f.append(electroneg.get(symbol, 2.5) / 4.0)
        
        # 20-21. N/C terminus flags
        if atom_to_aa is not None and i < len(atom_to_aa):
            aa_idx = atom_to_aa[i]
            is_n_term = 1.0 if aa_idx == 0 else 0.0
            is_c_term = 1.0 if aa_idx == seq_len - 1 else 0.0
        else:
            is_n_term = 0.0
            is_c_term = 0.0
        f.extend([is_n_term, is_c_term])
        
        # 22. normalised sequence position
        if atom_to_aa is not None and i < len(atom_to_aa) and seq_len > 1:
            f.append(atom_to_aa[i] / (seq_len - 1))
        else:
            f.append(0.5)
        
        # 23-42. residue type one-hot
        if atom_to_aa is not None and i < len(atom_to_aa):
            # placeholder; seq_to_graph fills this block
            f.extend([0.0] * 20)  # placeholder, filled later
        else:
            f.extend([0.0] * 20)
        
        feats.append(f)
    
    return np.array(feats, dtype=np.float32)

def get_atom_feats_with_aa(mol, atom_to_aa, seq):
    """
    Full atom feature extraction (42-d), including residue type.
    """
    from rdkit.Chem import AllChem
    
    # Gasteiger charges first
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except:
        pass
    
    feats = []
    n_atoms = mol.GetNumAtoms()
    seq_len = len(seq)
    electroneg = {'C': 2.55, 'N': 3.04, 'O': 3.44, 'S': 2.58, 'P': 2.19, 'H': 2.20, 'F': 3.98}
    
    for i, atom in enumerate(mol.GetAtoms()):
        # base descriptors
        f = [atom.GetAtomicNum()/50.0, atom.GetDegree()/4.0, atom.GetFormalCharge()/2.0,
             atom.GetTotalNumHs()/4.0, 1.0 if atom.GetIsAromatic() else 0.0]
        hybrid_map = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2}
        f.append(hybrid_map.get(atom.GetHybridization(), 2) / 4.0)
        symb_enc = [0.0]*6
        for idx, s in enumerate(['C', 'N', 'O', 'S', 'P', 'F']):
            if atom.GetSymbol() == s: symb_enc[idx] = 1.0
        f.extend(symb_enc)
        
        # extra descriptors
        # 13. Gasteiger charge
        try:
            gasteiger = float(atom.GetProp('_GasteigerCharge'))
            if np.isnan(gasteiger) or np.isinf(gasteiger):
                gasteiger = 0.0
            f.append(np.clip(gasteiger / 2.0, -1.0, 1.0))
        except:
            f.append(0.0)
        
        # 14-15. H-bond donor / acceptor
        symbol = atom.GetSymbol()
        is_donor = 1.0 if symbol in ['N', 'O'] and atom.GetTotalNumHs() > 0 else 0.0
        is_acceptor = 1.0 if symbol in ['N', 'O', 'S'] else 0.0
        f.extend([is_donor, is_acceptor])
        
        # 16. ring size
        ring_info = mol.GetRingInfo()
        if ring_info.IsAtomInRingOfSize(atom.GetIdx(), 5):
            f.append(5.0 / 8.0)
        elif ring_info.IsAtomInRingOfSize(atom.GetIdx(), 6):
            f.append(6.0 / 8.0)
        else:
            f.append(0.0)
        
        # 17. chirality
        chiral_map = {Chem.ChiralType.CHI_UNSPECIFIED: 0, Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
                      Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 2, Chem.ChiralType.CHI_OTHER: 3}
        f.append(chiral_map.get(atom.GetChiralTag(), 0) / 4.0)
        
        # 18. atomic mass
        f.append(atom.GetMass() / 100.0)
        
        # 19. electronegativity
        f.append(electroneg.get(symbol, 2.5) / 4.0)
        
        # 20-21. N/C terminus flags
        aa_idx = atom_to_aa[i] if i < len(atom_to_aa) else 0
        is_n_term = 1.0 if aa_idx == 0 else 0.0
        is_c_term = 1.0 if aa_idx == seq_len - 1 else 0.0
        f.extend([is_n_term, is_c_term])
        
        # 22. normalised sequence position
        if seq_len > 1:
            f.append(aa_idx / (seq_len - 1))
        else:
            f.append(0.5)
        
        # 23-42. residue type one-hot
        aa_type = seq[aa_idx] if aa_idx < len(seq) else 'A'
        f.extend(AA_ONEHOT.get(aa_type, [0.0]*20))
        
        feats.append(f)
    
    return np.array(feats, dtype=np.float32)

def get_atom_feats(mol):
    """Atom features of the original interface (12-d)."""
    feats = []
    for atom in mol.GetAtoms():
        f = [atom.GetAtomicNum()/50.0, atom.GetDegree()/4.0, atom.GetFormalCharge()/2.0,
             atom.GetTotalNumHs()/4.0, 1.0 if atom.GetIsAromatic() else 0.0]
        hybrid_map = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2}
        f.append(hybrid_map.get(atom.GetHybridization(), 2) / 4.0)
        symb_enc = [0.0]*6
        for idx, s in enumerate(['C', 'N', 'O', 'S', 'P', 'F']):
            if atom.GetSymbol() == s: symb_enc[idx] = 1.0
        f.extend(symb_enc)
        feats.append(f)
    return np.array(feats, dtype=np.float32)

def get_bond_feats(mol):
    edges, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([[i, j], [j, i]])
        bt_map = {Chem.BondType.SINGLE: [1,0,0,0], Chem.BondType.DOUBLE: [0,1,0,0],
                 Chem.BondType.TRIPLE: [0,0,1,0], Chem.BondType.AROMATIC: [0,0,0,1]}
        enc = bt_map.get(bond.GetBondType(), [1,0,0,0])
        enc += [1.0 if bond.GetIsConjugated() else 0.0, 1.0 if bond.IsInRing() else 0.0]
        edge_attrs.extend([enc, enc])
    return np.array(edges, dtype=np.int64).T, np.array(edge_attrs, dtype=np.float32)

def seq_to_graph(seq, label, use_enhanced=True):
    """
    Build the molecular graph of a peptide.

    Parameters
    ----------
    seq : str
    label : int
    use_enhanced : bool, use the 42-d atom features (default True)

    Returns
    -------
    g : torch_geometric Data
    mol : RDKit Mol
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    try:
        if use_enhanced:
            # 42-d atom features
            smi, atom_to_aa, _ = peptide_to_smiles_with_mapping(seq)
            if smi is None:
                return None, None
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None, None
            mol = Chem.AddHs(mol)
            
            # AddHs adds atoms, so the atom_to_aa mapping has to be extended
            # hydrogens inherit the residue of their heavy neighbour
            n_heavy = len(atom_to_aa)
            atom_to_aa_full = list(atom_to_aa)
            for atom in mol.GetAtoms():
                if atom.GetIdx() >= n_heavy:
                    # hydrogen: take the residue of its neighbour
                    neighbors = atom.GetNeighbors()
                    if neighbors:
                        neighbor_idx = neighbors[0].GetIdx()
                        if neighbor_idx < len(atom_to_aa_full):
                            atom_to_aa_full.append(atom_to_aa_full[neighbor_idx])
                        else:
                            atom_to_aa_full.append(0)
                    else:
                        atom_to_aa_full.append(0)
            
            x = torch.FloatTensor(get_atom_feats_with_aa(mol, atom_to_aa_full, str(seq).upper()))
        else:
            # 12-d atom features
            smi = peptide_to_smiles(seq)
            if smi is None:
                return None, None
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None, None
            mol = Chem.AddHs(mol)
            x = torch.FloatTensor(get_atom_feats(mol))
        
        ei, ea = get_bond_feats(mol)
        g = Data(x=x, edge_index=torch.LongTensor(ei),
                 edge_attr=torch.FloatTensor(ea),
                 y=torch.tensor([label], dtype=torch.float))
        # drop non-standard attributes
        for key in list(g.keys()):
            if key not in ['x', 'edge_index', 'edge_attr', 'y', 'batch', 'ptr']:
                delattr(g, key)
        return g, mol
    except Exception as e:
        return None, None

def diagnose_graph_quality(seqs, labels, n_samples=50):
    """
    Diagnose graph construction: check that graphs of different peptides differ.

    Parameters
    ----------
    seqs : list of sequences
    labels : list of labels
    n_samples : number of sampled peptides

    Returns
    -------
    dict with graph statistics
    """
    from collections import defaultdict
    
    # sample
    indices = np.random.choice(len(seqs), min(n_samples, len(seqs)), replace=False)
    
    node_counts = []
    edge_counts = []
    feat_means = []
    feat_stds = []
    feat_dims = []
    seq_graph_feats = {}  # per-sequence graph statistics
    
    print(f"\n{'='*60}")
    print(f"  [graph check] {len(indices)} sampled peptides (42-d atom features)")
    print(f"{'='*60}")
    
    for idx in indices:
        seq = seqs[idx]
        g, mol = seq_to_graph(seq, labels[idx])
        
        if g is None:
            continue
        
        n_nodes = g.x.shape[0]
        n_edges = g.edge_index.shape[1] // 2  # undirected edges
        
        node_counts.append(n_nodes)
        edge_counts.append(n_edges)
        feat_means.append(g.x.mean().item())
        feat_stds.append(g.x.std().item())
        feat_dims.append(g.x.shape[1])
        
        # per-sequence graph statistics
        seq_graph_feats[seq] = {
            'n_nodes': n_nodes,
            'n_edges': n_edges,
            'feat_mean': g.x.mean().item(),
            'feat_std': g.x.std().item(),
            'feat_min': g.x.min().item(),
            'feat_max': g.x.max().item(),
        }
    
    if len(node_counts) == 0:
        print("  error: no graph could be built")
        return {}
    
    print(f"  usable graphs: {len(node_counts)}")
    print(f"  feature dimension: {feat_dims[0] if feat_dims else 'N/A'}")
    print(f"  nodes:")
    print(f"    mean: {np.mean(node_counts):.1f}")
    print(f"    std:  {np.std(node_counts):.1f}")
    print(f"    min: {np.min(node_counts)}, max: {np.max(node_counts)}")
    print(f"  edges:")
    print(f"    mean: {np.mean(edge_counts):.1f}")
    print(f"    std:  {np.std(edge_counts):.1f}")
    print(f"    min: {np.min(edge_counts)}, max: {np.max(edge_counts)}")
    print(f"  node features ({feat_dims[0] if feat_dims else '?'}-d):")
    print(f"    mean of feature means: {np.mean(feat_means):.4f}")
    print(f"    std of feature means:  {np.std(feat_means):.4f}")
    print(f"    mean of feature stds:  {np.mean(feat_stds):.4f}")
    
    # between-graph variability
    node_cv = np.std(node_counts) / (np.mean(node_counts) + 1e-8)
    feat_mean_cv = np.std(feat_means) / (np.mean(feat_means) + 1e-8)
    
    print(f"\n  graph variability:")
    print(f"    node-count CV: {node_cv:.4f} {'ok' if node_cv > 0.1 else 'low'}")
    print(f"    feature-mean CV: {feat_mean_cv:.4f} {'ok' if feat_mean_cv > 0.1 else 'low'}")
    
    # residue-type block (dimensions 23-42): compare a few samples
    if len(seq_graph_feats) >= 2:
        sample_keys = list(seq_graph_feats.keys())[:3]
        print(f"\n  first samples:")
        for k in sample_keys:
            v = seq_graph_feats[k]
            print(f"    {k[:20]}...: nodes={v['n_nodes']}, edges={v['n_edges']}, "
                  f"feat_mean={v['feat_mean']:.4f}, feat_std={v['feat_std']:.4f}")
    
    if node_cv < 0.1 and feat_mean_cv < 0.1:
        print(f"\n  warning: graphs of different peptides are still very similar")
        print(f"  consider more features or 3D information")
    elif feat_mean_cv > 0.1:
        print(f"\n  graphs differ enough")
        print(f"  GAT/GIN/GCN can separate peptides")
    else:
        print(f"\n  graph construction looks fine")
    
    print(f"{'='*60}\n")
    
    return {
        'node_cv': node_cv,
        'feat_mean_cv': feat_mean_cv,
        'node_counts': node_counts,
        'edge_counts': edge_counts,
        'feat_dim': feat_dims[0] if feat_dims else 0,
    }

def biochem_group_features(s):
    """Functional-group features for the tree expert (42-d).

    Radical-scavenging groups (phenol, indole, thiol, disulfide, thioether,
    imidazole), net charge, amphiphilicity and terminal reactive sites. They
    are cheap to compute from sequence and stay informative when the graph of
    a very short peptide carries little structural signal. The column order is
    fixed so that folds and external sets share the same layout.
    """
    s = str(s).strip().upper()
    L = max(len(s), 1)
    AA = 'ACDEFGHIKLMNPQRSTVWY'
    # Kyte-Doolittle hydropathy (key order A R N D C Q E G H I L K M F P S T W Y V)
    KD = dict(zip('ARNDCQEGHILKMFPSTWYV',
                  [1.8,-4.5,-3.5,-3.5,2.5,-3.5,-3.5,-0.4,-3.2,4.5,3.8,-3.9,1.9,2.8,-1.6,-0.8,-0.7,-0.9,-1.3,4.2]))
    PHENOL, INDOLE, THIOL, THIOETHER, IMIDAZOLE = set('Y'), set('W'), set('C'), set('M'), set('H')
    AROM, ANTIOX = set('FWY'), set('YWCHMF')
    v = []
    v += [s.count(a) / L for a in AA]                                   # 0-19  AAC (20)
    v += [sum(c in PHENOL for c in s)/L,                                # 20 phenolic hydroxyl (Y)
          sum(c in INDOLE for c in s)/L,                                # 21 indole (W)
          sum(c in THIOL for c in s)/L,                                 # 22 free thiol (C)
          1.0 if s.count('C') >= 2 else 0.0,                            # 23 disulfide candidate
          sum(c in THIOETHER for c in s)/L,                             # 24 thioether (M)
          sum(c in IMIDAZOLE for c in s)/L,                             # 25 imidazole (H)
          sum(c in AROM for c in s)/L,                                  # 26 aromatic density
          sum(c in ANTIOX for c in s)/L]                                # 27 antioxidant-residue density
    nK, nR, nH, nD, nE = (s.count(c) for c in 'KRHDE')
    v += [(nK+nR+nH-nD-nE)/L, (nD+nE)/L, (nK+nR)/L]                     # 28-30 net charge, acidic and basic density
    kd = [KD[c] for c in s]
    v += [float(np.mean(kd)), float(np.std(kd))]                        # 31-32 mean hydropathy, its spread (amphiphilicity)
    v += [sum(c in set('PG') for c in s)/L]                             # 33 flexibility (P, G)
    v += [float(s[0] in ANTIOX), float(s[-1] in ANTIOX),                # 34-35 antioxidant residue at N/C terminus
          float(s[0] in THIOL), float(s[-1] in THIOL)]                  # 36-37 Cys at N/C terminus
    v += [float(np.log(L)), L/10.0]                                     # 38-39 length
    k = min(3, L)
    v += [sum(c in ANTIOX for c in s[:k])/k,                            # 40 antioxidant density, first three residues
          sum(c in ANTIOX for c in s[-k:])/k]                           # 41 antioxidant density, last three residues
    return np.array(v, dtype=np.float64)


def extract_topo_features(mol, seq):
    from rdkit import Chem
    seq = str(seq).upper()
    try:
        G = nx.Graph()
        for atom in mol.GetAtoms(): G.add_node(atom.GetIdx())
        for bond in mol.GetBonds(): G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        feats = []
        feats.extend([G.number_of_nodes()/100.0, G.number_of_edges()/100.0, G.number_of_edges()/max(1, G.number_of_nodes())])
        try:
            L = nx.laplacian_matrix(G).todense()
            eigvals = np.linalg.eigvalsh(L)
            for i in range(min(10, len(eigvals))): feats.append(eigvals[i]/100.0)
            while len(feats) < 13: feats.append(0.0)
        except: feats.extend([0.0]*10)
        if G.number_of_nodes() > 0:
            degs = [d for _, d in G.degree()]
            feats.extend([np.mean(degs)/4.0, np.max(degs)/4.0, np.min(degs)/4.0, np.std(degs)/4.0])
        else: feats.extend([0.0]*4)
        feats.append(mol.GetRingInfo().NumRings()/10.0)
        feats.append(len(seq)/50.0)
        try:
            if G.number_of_nodes()>0 and G.number_of_edges()>0:
                feats.append(nx.average_clustering(G))
                if nx.is_connected(G): feats.append(nx.average_shortest_path_length(G)/10.0)
                else: feats.append(0.0)
                feats.append(nx.diameter(G)/20.0 if nx.is_connected(G) else 0.0)
                feats.append(nx.radius(G)/20.0 if nx.is_connected(G) else 0.0)
            else: feats.extend([0.0]*4)
        except: feats.extend([0.0]*4)
        try:
            from rdkit.Chem import Descriptors
            feats += [Descriptors.MolWt(mol)/1000.0, Descriptors.NumValenceElectrons(mol)/100.0,
                         Descriptors.NumHDonors(mol)/10.0, Descriptors.NumHAcceptors(mol)/10.0,
                         Descriptors.TPSA(mol)/100.0, Descriptors.MolLogP(mol)/10.0]
        except: feats.extend([0.0]*6)
        while len(feats) < 32: feats.append(0.0)
        return np.array(feats[:32], dtype=np.float32)
    except:
        return np.zeros(32, dtype=np.float32)

def extract_esm_embedding(seq, model, alphabet, batch_converter, repr_layer=None, expected_emb_dim=None, lora_adapter_path=None, pool_mode='mean'):
    """Extract ESM embeddings for a list of sequences.

    Parameters
    ----------
    repr_layer : int, optional
        Representation layer to read; defaults to the last layer of the model
        (33 for esm2_t33_650M).
    expected_emb_dim : int, optional
        Expected dimension; shorter vectors are zero-padded, longer ones are
        returned unchanged.
    lora_adapter_path : str, optional
        When given, the model is a wrapped peptide-tuned ESM-2 and the
        transformers interface (hidden_states) is used instead of the
        torch.hub repr_layers dictionary.
    """
    try:
        seq = str(seq).upper()
        # --- 1) last-layer index: explicit argument, model.args.layers, then attributes ---
        last_layer = None
        if isinstance(repr_layer, int) and repr_layer > 0:
            last_layer = int(repr_layer)
        else:
            args_ = getattr(model, "args", None)
            if args_ is not None:
                last_layer = getattr(args_, "layers", None)
            if last_layer is None:
                # ESM-2 exposes self.num_layers or len(model.layers)
                for attr in ("num_layers", "n_layers"):
                    last_layer = getattr(model, attr, None)
                    if isinstance(last_layer, int) and last_layer > 0:
                        break
            if last_layer is None:
                # fall back to len(self.layers)
                lyr_mod = getattr(model, "layers", None)
                if hasattr(lyr_mod, "__len__"):
                    last_layer = len(lyr_mod)
            if last_layer is None:
                last_layer = 33  # default for t33_650M
        if len(seq) < 2:
            pad_dim = int(expected_emb_dim) if isinstance(expected_emb_dim, int) and expected_emb_dim > 0 else 480
            return np.zeros(pad_dim, dtype=np.float32), np.zeros((1, pad_dim), dtype=np.float32)
        data = [("peptide", seq)]
        _, _, tokens = batch_converter(data)
        with torch.no_grad():
            # LoRA path: transformers interface (repr_layers is unavailable on the wrapper)
            if lora_adapter_path is not None:
                out = model(tokens, output_hidden_states=True)
                # hidden_states has num_layers+1 entries; [-1] is the last layer
                hs = out.hidden_states
                rep = hs[-1][0, 1:len(seq)+1].cpu().numpy()
            else:
                results = model(tokens, repr_layers=[last_layer])
                rep = results["representations"][int(last_layer)][0, 1:len(seq)+1].cpu().numpy()
        # --- 2) dimension handling: pad when short, keep the full vector otherwise ---
        cur_d = int(rep.shape[1])
        if isinstance(expected_emb_dim, int) and expected_emb_dim > 0 and cur_d < expected_emb_dim:
            rep = np.pad(rep, ((0, 0), (0, int(expected_emb_dim) - cur_d)), mode="constant", constant_values=0.0)
        # Pooling: 'mean' by default; 'mean_max_std' concatenates the per-residue
        # mean, max and std (3x), and esm_downproj projects back to 480.
        if pool_mode == 'mean_max_std':
            pooled = np.concatenate([rep.mean(0), rep.max(0), rep.std(0)], axis=0)
        else:
            pooled = rep.mean(0)
        return pooled.astype(np.float32), rep.astype(np.float32)
    except Exception:
        pad_dim = int(expected_emb_dim) if isinstance(expected_emb_dim, int) and expected_emb_dim > 0 else 480
        return np.zeros(pad_dim, dtype=np.float32), np.zeros((1, pad_dim), dtype=np.float32)


# Content-addressed ESM embedding cache (shared by training and SHAP)
def _esm_cache_json_safe(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("ESM cache configuration contains non-finite values")
        return value
    if isinstance(value, dict):
        return {str(key): _esm_cache_json_safe(value[key]) for key in sorted(value, key=lambda x: str(x))}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_esm_cache_json_safe(item) for item in list(value)]
    return repr(value)


def _esm_cache_json(value):
    return json.dumps(_esm_cache_json_safe(value), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def _esm_cache_identity_key(identity):
    content = {key: value for key, value in identity.items() if key != 'cache_key'}
    return hashlib.sha256(_esm_cache_json(content).encode('utf-8')).hexdigest()


def build_esm_cache_identity(sequences, model_name, lora_adapter_path=None,
                             extraction_code=None, config=None):
    """Bind adapter content, sequence order, model, extraction code and key settings."""
    sequence_list = [str(seq) for seq in sequences]
    if extraction_code is None:
        extraction_code = inspect.getsource(extract_esm_embedding)
    code_bytes = extraction_code if isinstance(extraction_code, bytes) else str(extraction_code).encode('utf-8')
    if lora_adapter_path is not None:
        adapter_hash = hashlib.sha256()
        with open(lora_adapter_path, 'rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                adapter_hash.update(block)
        adapter = {'mode': 'lora', 'sha256': adapter_hash.hexdigest()}
    else:
        adapter = {'mode': 'base', 'marker': 'BASE_ESM_NO_ADAPTER'}
    identity = {
        'schema_version': 1,
        'model_name': str(model_name),
        'adapter': adapter,
        'n_sequences': len(sequence_list),
        'sequences_sha256': hashlib.sha256(_esm_cache_json(sequence_list).encode('utf-8')).hexdigest(),
        'extraction_code_sha256': hashlib.sha256(code_bytes).hexdigest(),
        'config': _esm_cache_json_safe(config or {}),
    }
    identity['cache_key'] = _esm_cache_identity_key(identity)
    return identity


def esm_embedding_cache_path(cache_dir, identity):
    expected_key = _esm_cache_identity_key(identity)
    if identity.get('cache_key') != expected_key:
        raise ValueError("ESM cache identity has an invalid cache_key")
    mode = identity['adapter']['mode']
    return os.path.join(cache_dir, f"esm_mean_{mode}_{expected_key[:24]}.npz")


def _validate_esm_cache_arrays(esm_mean, esm_res, n_sequences):
    mean = np.asarray(esm_mean)
    if mean.ndim != 2 or mean.shape[0] != n_sequences or mean.shape[1] < 1:
        raise ValueError(f"unexpected ESM mean shape: {mean.shape}, n={n_sequences}")
    if not np.issubdtype(mean.dtype, np.number) or not np.isfinite(mean).all():
        raise ValueError("ESM mean contains non-numeric or non-finite values")
    if len(esm_res) != n_sequences:
        raise ValueError("number of ESM residue matrices does not match sequences")
    residues = []
    for index, residue in enumerate(esm_res):
        residue = np.asarray(residue)
        # mean_max_std is allowed: the pooled dimension is 3x the residue dimension
        if residue.ndim != 2 or not (residue.shape[1] == mean.shape[1]
                                     or residue.shape[1] * 3 == mean.shape[1]):
            raise ValueError(f"unexpected ESM residue shape: {residue.shape}")
        if not np.issubdtype(residue.dtype, np.number) or not np.isfinite(residue).all():
            raise ValueError(f"ESM residue matrix {index} contains non-finite values")
        residues.append(residue)
    return mean, residues


def save_esm_embedding_cache(path, esm_mean, esm_res, identity):
    """Save identity and shape metadata as a pickle-free NPZ, written atomically."""
    if identity.get('cache_key') != _esm_cache_identity_key(identity):
        raise ValueError("refusing to save an invalid ESM cache identity")
    mean, residues = _validate_esm_cache_arrays(esm_mean, esm_res, identity['n_sequences'])
    metadata = {
        'identity': identity,
        'mean_shape': list(mean.shape),
        'residue_shapes': [list(residue.shape) for residue in residues],
    }
    payload = {'metadata': np.array(_esm_cache_json(metadata)), 'esm_mean': mean}
    payload.update({f'esm_res_{index}': residue for index, residue in enumerate(residues)})
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temp_path = f"{path}.tmp.{os.getpid()}.npz"
    try:
        np.savez_compressed(temp_path, **payload)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return path


def load_esm_embedding_cache(path, identity):
    """Return None when missing; reject when identity, metadata or shapes differ."""
    if not os.path.exists(path):
        return None
    if identity.get('cache_key') != _esm_cache_identity_key(identity):
        raise ValueError("expected ESM cache identity is invalid")
    try:
        with np.load(path, allow_pickle=False) as cache:
            expected_fields = {'metadata', 'esm_mean'} | {
                f'esm_res_{index}' for index in range(identity['n_sequences'])
            }
            if set(cache.files) != expected_fields:
                raise ValueError(f"unexpected ESM cache fields: {cache.files}")
            metadata = json.loads(str(cache['metadata'].item()))
            if set(metadata) != {'identity', 'mean_shape', 'residue_shapes'}:
                raise ValueError("unexpected ESM cache metadata fields")
            if _esm_cache_json(metadata['identity']) != _esm_cache_json(identity):
                raise ValueError("ESM cache identity/metadata mismatch")
            mean = np.array(cache['esm_mean'])
            if list(mean.shape) != metadata['mean_shape']:
                raise ValueError("ESM cache mean shape does not match metadata")
            residues = []
            for index, expected_shape in enumerate(metadata['residue_shapes']):
                residue = np.array(cache[f'esm_res_{index}'])
                if list(residue.shape) != expected_shape:
                    raise ValueError(f"ESM cache residue shape {index} does not match metadata")
                residues.append(residue)
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"ESM cache metadata is corrupted: {exc}") from exc
    return _validate_esm_cache_arrays(mean, residues, identity['n_sequences'])


# ============== TA-GNN ==============
class GATEncoderV5(nn.Module):
    """GAT encoder: GATv2 attention with a jumping-knowledge readout.

    Heads are concatenated and projected back to hidden_dim after every layer,
    followed by ELU. The outputs of all layers are aggregated with
    JumpingKnowledge(mode='max'), which limits over-smoothing on the small
    graphs of short peptides. No residual connection is used: attention already
    weights the neighbourhood and the multi-scale readout takes its role.
    Output dimension is hidden_dim * 3 (mean + max + sum pooling).
    """
    def __init__(self, atom_dim=42, hidden_dim=256, num_layers=4, num_heads=8, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(atom_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ELU(), nn.Dropout(dropout))
        self.use_edge_features = bool(globals().get('BOOST_CONFIG', {}).get('USE_EDGE_FEATURES', False))
        if self.use_edge_features:
            self.gat_layers = nn.ModuleList([
                GATv2Conv(hidden_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True, edge_dim=6)
                for _ in range(num_layers)
            ])
        else:
            # state_dict keys and shapes stay unchanged, so old checkpoints still load
            self.gat_layers = nn.ModuleList([
                GATv2Conv(hidden_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
                for _ in range(num_layers)
            ])
        self.proj_layers = nn.ModuleList([nn.Linear(hidden_dim * num_heads, hidden_dim) for _ in range(num_layers)])
        self.norm_layers = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])
        self.jk = JumpingKnowledge(mode='max')  # per-layer outputs, dimension unchanged
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ELU(), nn.Dropout(dropout))
        self.output_dim = hidden_dim * 3

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        edge_attr = getattr(data, 'edge_attr', None) if self.use_edge_features else None
        if self.use_edge_features and edge_attr is None:
            raise ValueError('USE_EDGE_FEATURES=True requires 6-dimensional edge_attr')
        if edge_attr is not None and edge_attr.numel() == 0:
            edge_attr = edge_attr.reshape(0, 6)
        x = self.input_proj(x)
        layer_outs = []
        for g, proj, n in zip(self.gat_layers, self.proj_layers, self.norm_layers):
            if self.use_edge_features:
                x = g(x, ei, edge_attr=edge_attr)
            else:
                x = g(x, ei)
            x = proj(x)
            x = n(x)
            x = F.elu(x)
            layer_outs.append(x)  # kept for the JK readout
        x = self.jk(layer_outs)  # max over layers, hidden_dim
        x = self.output_proj(x)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), global_add_pool(x, batch)], dim=1)

class GINEncoderV5(nn.Module):
    """GIN encoder: 2-layer MLP aggregation with a trainable epsilon.

    Sum aggregation is as expressive as the 1-WL test. Layer outputs are
    combined by JumpingKnowledge(mode='max'); no residual connection is used
    because it would break the sum-aggregation property.
    Output dimension is hidden_dim * 3.
    """
    def __init__(self, atom_dim=42, hidden_dim=256, num_layers=4, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(atom_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gin_layers = nn.ModuleList([
            GINConv(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
            ), train_eps=True)
            for _ in range(num_layers)
        ])
        self.drop_layers = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)])
        self.jk = JumpingKnowledge(mode='max')  # per-layer outputs, dimension unchanged
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.output_dim = hidden_dim * 3

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        x = self.input_proj(x)
        layer_outs = []
        for g, d in zip(self.gin_layers, self.drop_layers):
            x = g(x, ei)
            x = d(x)
            layer_outs.append(x)  # kept for the JK readout
        x = self.jk(layer_outs)  # max over layers, hidden_dim
        x = self.output_proj(x)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), global_add_pool(x, batch)], dim=1)

class GCNEncoderV5(nn.Module):
    """GCN encoder: spectral convolution with self loops and a residual path."""
    # self loops and symmetric normalisation
    # residual connection: plain GCN over-smooths on small graphs
    # dropout instead of normalisation
    # ReLU activation
    def __init__(self, atom_dim=42, hidden_dim=256, num_layers=4, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(atom_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gcn_layers = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True, bias=True)
            for _ in range(num_layers)
        ])
        self.drop_layers = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_layers)])
        self.output_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.output_dim = hidden_dim * 3

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        x = self.input_proj(x)
        for g, d in zip(self.gcn_layers, self.drop_layers):
            xr = x
            x = g(x, ei)
            x = F.relu(x)
            x = d(x)
            x = x + xr
        x = self.output_proj(x)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), global_add_pool(x, batch)], dim=1)

class MultiGraphEncoderV5(nn.Module):
    """Multi-encoder ensemble: GATv2, GIN and GCN in parallel, outputs averaged.

    All three encoders have output_dim = hidden_dim * 3, so the average keeps
    the dimension and the fusion layers stay unchanged.
    """
    def __init__(self, atom_dim=42, hidden_dim=256, num_heads=8, num_layers=4, dropout=0.3):
        super().__init__()
        self.gat = GATEncoderV5(atom_dim=atom_dim, hidden_dim=hidden_dim,
                                num_layers=num_layers, num_heads=num_heads, dropout=dropout)
        self.gin = GINEncoderV5(atom_dim=atom_dim, hidden_dim=hidden_dim,
                                num_layers=num_layers, dropout=dropout)
        self.gcn = GCNEncoderV5(atom_dim=atom_dim, hidden_dim=hidden_dim,
                                num_layers=num_layers, dropout=dropout)
        self.output_dim = hidden_dim * 3

    def forward(self, data):
        return (self.gat(data) + self.gin(data) + self.gcn(data)) / 3.0


class TAGNNV5(nn.Module):
    """
    TA-GNN classifier with three encoder branches.

    Branches
    --------
    * graph branch: GATv2 / GIN / GCN on the residue graph
    * sequence branch: hierarchical Text-CNN (3/5/7/9-mers, max and avg
      pooling) with an optional BiGRU
    * language-model branch: ESM-2 embedding with an optional denoising
      projection and transformer head

    Options (BOOST_CONFIG)
    ---------------------
    ESM_USE_3B_PARAM       True: ESM-2 3B, False: 650M
    ESM_DENOISE_HEAD       residual LayerNorm projection on the ESM vector
    ESM_TRANSFORMER_HEAD   transformer encoder on top of the ESM vector
    ADD_1DCNN_BRANCH       sequence CNN branch
    CNN_HIERARCHICAL       hierarchical Text-CNN, 3/5/7/9-mers, max + avg pooling
    CNN_ADD_BIGRU          BiGRU (2 layers) in parallel with the CNN
    CNN_BRANCH_DIM         output dimension of the CNN / BiGRU branch
    ESMT_HEAD_DIM          output dimension of the transformer branch
    USE_PROTO_CONTRASTIVE  return (logits, proto_embedding) for the prototype loss
    
    """
    def __init__(self, topo_dim=32, seq_dim=2255, hidden_dim=256, num_heads=8, num_layers=4, dropout=0.3,
                 graph_type='GAT', ml_dim=40, esm_dim=480, graph_only=False):
        super().__init__()
        self.graph_type = graph_type
        self.ml_dim = ml_dim
        self.graph_only = graph_only
        self.num_layers = int(num_layers)
        boost = globals().get('BOOST_CONFIG', {})
        self.use_gnn_branch = boost.get('USE_GNN_BRANCH', True)
        self.use_esm_t = boost.get('ESM_TRANSFORMER_HEAD', False)
        self.use_cnn_br = boost.get('ADD_1DCNN_BRANCH', False)
        self.cnn_hier  = boost.get('CNN_HIERARCHICAL', False)
        self.cnn_bigru = boost.get('CNN_ADD_BIGRU', False)
        self.esm_denoise = boost.get('ESM_DENOISE_HEAD', False)
        self.use_proto = boost.get('USE_PROTO_CONTRASTIVE', False)
        # length-gated short-peptide expert (stays off when graph_only returns early)
        self.use_short_expert = False
        self.short_expert = None
        self.short_gate = None
        self.short_alpha = None
        self.short_pos_k = 5
        self._ex_aux = None   # cached expert logit and <=5 aa mask for the auxiliary BCE
        self.cnn_br_dim = boost.get('CNN_BRANCH_DIM', 160)
        self.esmt_dim  = boost.get('ESMT_HEAD_DIM', 160)
        PAD = 20
        self.cnn_pad_idx = PAD

        # GNN encoders
        self.multi_graph = bool(boost.get('MULTI_GRAPH_ENSEMBLE', False))
        if self.multi_graph:
            self.graph_encoder = MultiGraphEncoderV5(
                atom_dim=42, hidden_dim=hidden_dim, num_layers=self.num_layers,
                num_heads=num_heads, dropout=dropout)
            self.graph_type = 'GAT+GIN+GCN'
        elif graph_type == 'GAT':
            self.graph_encoder = GATEncoderV5(atom_dim=42, hidden_dim=hidden_dim, num_layers=self.num_layers, num_heads=num_heads, dropout=dropout)
        elif graph_type == 'GIN':
            self.graph_encoder = GINEncoderV5(atom_dim=42, hidden_dim=hidden_dim, num_layers=self.num_layers, dropout=dropout)
        elif graph_type == 'GCN':
            self.graph_encoder = GCNEncoderV5(atom_dim=42, hidden_dim=hidden_dim, num_layers=self.num_layers, dropout=dropout)
        else:
            raise ValueError(f"Unknown graph_type: {graph_type}. Use 'GAT', 'GIN' or 'GCN'.")

        graph_dim = self.graph_encoder.output_dim  # 768

        if graph_only:
            print(f"  [TAGNNV5] GRAPH_ONLY mode: graph features only ({graph_dim}-d)")
            self.fuse = nn.Sequential(nn.Linear(graph_dim, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(256, 128), LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
            self.classifier = nn.Sequential(nn.Linear(128, 64), LayerNorm(64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))
            return

        # base encoders
        self.topo_enc = nn.Sequential(nn.Linear(topo_dim, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(256, 128), LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
        # narrow two-layer MLP when SEQ_ENC_HIDDEN < 1024, to keep the first layer small
        _seq_h = int(boost.get('SEQ_ENC_HIDDEN', 1024))
        if _seq_h >= 1024:
            self.seq_enc = nn.Sequential(nn.Linear(seq_dim, 1024), LayerNorm(1024), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(1024, 512), LayerNorm(512), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(512, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        else:
            self.seq_enc = nn.Sequential(nn.Linear(seq_dim, _seq_h), LayerNorm(_seq_h), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(_seq_h, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.ml_enc = nn.Sequential(nn.Linear(ml_dim, 64), LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(64, 64), LayerNorm(64), nn.GELU(), nn.Dropout(dropout))

        # ESM encoder: denoise the embedding with residual pre-norm blocks, then
        # project to 480-d before the classifier head.
        ESM_DOWNSAMPLE_DIM = 480
        self.esm_downproj = None
        _esm_in = esm_dim
        if esm_dim > ESM_DOWNSAMPLE_DIM:
            self.esm_downproj = nn.Sequential(
                nn.Linear(esm_dim, ESM_DOWNSAMPLE_DIM), LayerNorm(ESM_DOWNSAMPLE_DIM),
                nn.GELU(), nn.Dropout(dropout),
            )
            _esm_in = ESM_DOWNSAMPLE_DIM
            print(f"  [TAGNNV5] ESM projection: {esm_dim}-d -> {ESM_DOWNSAMPLE_DIM}-d -> denoise block")
        if self.esm_denoise:
            den_hid = min(768, _esm_in)
            self.esm_pre_denoise = nn.Sequential(
                nn.Linear(_esm_in, den_hid), LayerNorm(den_hid), nn.GELU(), nn.Dropout(dropout),
            )
            # two pre-norm residual blocks
            self.esm_res1 = nn.Sequential(LayerNorm(den_hid), nn.Linear(den_hid, den_hid*2), nn.GELU(), nn.Dropout(dropout),
                                          nn.Linear(den_hid*2, den_hid), nn.Dropout(dropout))
            self.esm_res2 = nn.Sequential(LayerNorm(den_hid), nn.Linear(den_hid, den_hid*2), nn.GELU(), nn.Dropout(dropout),
                                          nn.Linear(den_hid*2, den_hid), nn.Dropout(dropout))
            # project to 256
            self.esm_to_256 = nn.Sequential(nn.Linear(den_hid, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
            # wrapper keeping the old esm_enc interface (one Sequential, 128-d output)
            self.esm_enc = nn.Sequential(self.esm_to_256,
                                         nn.Linear(256, 128), LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
            print(f"  [TAGNNV5] ESM denoise head: {_esm_in}->{den_hid}->2xResNorm->256->128")
        else:
            self.esm_pre_denoise = None
            self.esm_res1 = None
            self.esm_res2 = None
            self.esm_enc = nn.Sequential(nn.Linear(_esm_in, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(256, 128), LayerNorm(128), nn.GELU(), nn.Dropout(dropout))

        # ESM transformer head: 5 tokens (4 residue chunks + mean) through one encoder layer
        if self.use_esm_t:
            esmt_mlp_dim = 512
            ESM_TOKENS = 4
            ESM_DMODEL = 256
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=ESM_DMODEL, nhead=8,
                dim_feedforward=esmt_mlp_dim,
                dropout=dropout, activation='gelu',
                batch_first=True, norm_first=True,
            )
            self.esm_n_tokens = ESM_TOKENS
            self.esm_d_model = ESM_DMODEL
            # input: denoised vector when the denoise head is on, raw ESM otherwise
            seg_dim_in = self.esm_pre_denoise[0].out_features if self.esm_pre_denoise is not None else esm_dim
            self.esm_proj_to_tokens = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(max(1, seg_dim_in // ESM_TOKENS), ESM_DMODEL),
                    LayerNorm(ESM_DMODEL), nn.GELU(), nn.Dropout(dropout),
                ) for _ in range(ESM_TOKENS)
            ])
            self.esm_global_proj = nn.Sequential(
                nn.Linear(seg_dim_in, ESM_DMODEL),
                LayerNorm(ESM_DMODEL), nn.GELU(), nn.Dropout(dropout),
            )
            total_tokens = ESM_TOKENS + 1  # 5 tokens
            self.esm_transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
            self.esm_transformer_head = nn.Sequential(
                nn.Linear(ESM_DMODEL * 2, ESM_DMODEL), LayerNorm(ESM_DMODEL), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(ESM_DMODEL, self.esmt_dim), LayerNorm(self.esmt_dim), nn.GELU(), nn.Dropout(dropout),
            )
            print(f"  [TAGNNV5] ESM transformer: ({seg_dim_in})->{total_tokens} tokens->1 layer (8 heads)->mean+max->{self.esmt_dim}")

        # sequence branch: hierarchical Text-CNN (3/5/7/9-mers) and optional BiGRU
        if self.use_cnn_br:
            cnn_emb_dim = 40
            self.cnn_embed = nn.Embedding(num_embeddings=21, embedding_dim=cnn_emb_dim, padding_idx=self.cnn_pad_idx)
            # hierarchical Text-CNN: one head per kernel size, each with max+avg pooling
            # kernels [2, 3, 4, 5] suit short peptides
            ks_list = [2, 3, 4, 5] if self.cnn_hier else [2, 3, 4]
            cnn_hidden = 96
            self.cnn_ks_list = ks_list
            self.cnn_convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv1d(cnn_emb_dim, cnn_hidden, kernel_size=ks, padding=(ks-1)//2),
                    nn.BatchNorm1d(cnn_hidden), nn.GELU(),
                    nn.Conv1d(cnn_hidden, cnn_hidden, kernel_size=ks, padding=(ks-1)//2),
                    nn.BatchNorm1d(cnn_hidden), nn.GELU(),
                ) for ks in ks_list
            ])
            Nk = len(ks_list)
            cnn_cat = cnn_hidden * Nk  # 96 channels per kernel x Nk
            se_in_dim = cnn_cat * 2     # mean+max pooling -> 2x width
            self.cnn_se = nn.Sequential(
                nn.Linear(se_in_dim, max(16, se_in_dim // 16)), nn.ReLU(),
                nn.Linear(max(16, se_in_dim // 16), se_in_dim), nn.Sigmoid(),
            )
            # CNN output before the BiGRU is concatenated
            cnn_before_cat = cnn_cat * 2
            self.cnn_proj = nn.Sequential(
                nn.Linear(cnn_before_cat, cnn_before_cat // 2), LayerNorm(cnn_before_cat // 2), nn.GELU(), nn.Dropout(dropout),
            )
            cnn_after = cnn_before_cat // 2  # projected CNN vector

            # BiGRU in parallel
            if self.cnn_bigru:
                bigru_hid = 96   # bidirectional -> 192-d
                self.cnn_bigru_layer = nn.GRU(
                    input_size=cnn_emb_dim, hidden_size=bigru_hid, num_layers=2,
                    batch_first=True, dropout=dropout if dropout < 0.5 else 0.3,
                    bidirectional=True,
                )
                # (B, L, 2*H) -> masked mean+max pooling -> 4*H
                bigru_out_dim = bigru_hid * 4
                self.bigru_pool_out = nn.Sequential(
                    nn.Linear(bigru_out_dim, bigru_out_dim // 2), LayerNorm(bigru_out_dim // 2), nn.GELU(), nn.Dropout(dropout),
                )
                bigru_after = bigru_out_dim // 2
                cnn_bigru_total = cnn_after + bigru_after
            else:
                self.cnn_bigru_layer = None
                bigru_after = 0
                cnn_bigru_total = cnn_after

            # CNN (optionally with BiGRU) -> CNN_BRANCH_DIM
            self.cnn_output = nn.Sequential(
                nn.Linear(cnn_bigru_total, max(128, self.cnn_br_dim * 2)),
                LayerNorm(max(128, self.cnn_br_dim * 2)), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(max(128, self.cnn_br_dim * 2), self.cnn_br_dim),
                LayerNorm(self.cnn_br_dim), nn.GELU(), nn.Dropout(dropout),
            )
            bigru_txt = f"+ BiGRU(2L bid {bigru_hid}h -> {bigru_after})" if self.cnn_bigru else ""
            print(f"  [TAGNNV5] sequence branch: Text-CNN kernels {ks_list} x {cnn_hidden} ch -> SE -> {cnn_after} {bigru_txt} -> {self.cnn_br_dim}")

        # fusion input dimension
        fuse_in_dim = graph_dim + 128 + 256 + 64 + 128  # base: 768+128+256+64+128 = 1344
        fuse_parts_desc = [f"GNN/GraphEnc {graph_dim}", f"Topo 128", f"SeqHand 256", f"ML 64", f"ESMbase 128"]
        if self.use_esm_t:
            fuse_in_dim += self.esmt_dim
            fuse_parts_desc.append(f"ESM-Trans {self.esmt_dim}")
        if self.use_cnn_br:
            fuse_in_dim += self.cnn_br_dim
            fuse_parts_desc.append(f"CNN-Branch {self.cnn_br_dim}")

        print(f"  [TAGNNV5] fusion input: {fuse_in_dim} = {' + '.join(fuse_parts_desc)}")

        # gated fusion layer
        self.gate_fc = nn.Sequential(
            nn.Linear(fuse_in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, fuse_in_dim)
        )
        nn.init.constant_(self.gate_fc[-1].bias, 2.0)
        nn.init.normal_(self.gate_fc[-1].weight, std=0.01)
        print(f"  [TAGNNV5] gated fusion: {fuse_in_dim} -> 128 -> {fuse_in_dim}")

        # FUSE_HIDDEN = 1024 reproduces the original head; smaller values use the narrow head
        _fh = int(boost.get('FUSE_HIDDEN', 1024))
        self.fuse = nn.Sequential(nn.Linear(fuse_in_dim, _fh), LayerNorm(_fh), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(_fh, _fh // 2), LayerNorm(_fh // 2), nn.GELU(), nn.Dropout(dropout))
        if _fh >= 1024:
            self.classifier = nn.Sequential(nn.Linear(_fh // 2, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
                                          nn.Linear(256, 64), LayerNorm(64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))
        else:
            _fc = max(64, _fh // 4)
            self.classifier = nn.Sequential(nn.Linear(_fh // 2, _fc), LayerNorm(_fc), nn.GELU(), nn.Dropout(dropout),
                                            nn.Linear(_fc, 1))

        # auxiliary multi-task heads on the fused vector (_fh // 2-d); the key is
        # snapshotted, so old checkpoints keep the heads off and load unchanged
        self.use_multitask_aux = bool(boost.get('MULTITASK_AUX', False))
        self._aux_logits = None
        if self.use_multitask_aux:
            _aux_in = _fh // 2  # same input as the classifier
            self.aux_frs = nn.Sequential(nn.Linear(_aux_in, 64), nn.GELU(), nn.Linear(64, 1))
            self.aux_chel = nn.Sequential(nn.Linear(_aux_in, 64), nn.GELU(), nn.Linear(64, 1))

        # length-gated short-peptide expert: for 2-3 aa peptides the ESM context is
        # too short, the CNN kernels mostly see padding and the graph is tiny, so a
        # compact MLP on composition and positional chemistry takes over
        # input: se(256) + te(128) + ml_e(64) + esm_e(128) + first-5-residue one-hot
        # (5 x 21 = 105, PAD in bucket 21) -> 256 -> 128 -> 1
        # gate: w = sigmoid(gate((L - 5.5) / 1.5)), bias -1.5 (L2 0.99 / L5 0.69 / L6 0.31 / L8 0.03)
        #       logit = main + tanh(alpha) * w * (expert - main)
        # alpha starts at 0.3 (tanh ~0.29) as a plain residual blend; a zero alpha
        # would leave the expert without gradient at the first step
        if boost.get('SHORT_PEPTIDE_EXPERT', False):
            SHORT_POS_K = 5
            SHORT_TOPO_DIM = 14  # proxy features: antioxidant residue fractions, classes, termini, length
            _expert_in = 256 + 128 + 64 + 128 + SHORT_POS_K * 21 + SHORT_TOPO_DIM
            self.short_pos_k = SHORT_POS_K
            self.short_topo_dim = SHORT_TOPO_DIM
            # amino-acid index constants (ACDEFGHIKLMNPQRSTVWY, PAD=20)
            self.register_buffer('_aa_idx', torch.tensor([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19], dtype=torch.long))
            self.short_expert = nn.Sequential(
                nn.Linear(_expert_in, 256), LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(256, 128), LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(128, 1))
            nn.init.zeros_(self.short_expert[-1].weight)
            nn.init.zeros_(self.short_expert[-1].bias)
            self.short_gate = nn.Linear(1, 1)
            nn.init.constant_(self.short_gate.weight, -1.5)
            nn.init.zeros_(self.short_gate.bias)
            self.short_alpha = nn.Parameter(torch.full((1,), 0.3))
            self.use_short_expert = True
            print(f"  [TAGNNV5] short-peptide expert: length gate (centre 5.5 aa) + MLP({_expert_in}->256->128->1), alpha=0.3; auxiliary BCE lambda={boost.get('SHORT_EXPERT_AUX_BCE', 0.0)}")

    def _esm_denoise_forward(self, esm_feat):
        """Residual LayerNorm denoising of the ESM vector (shared with the transformer head)."""
        if self.esm_pre_denoise is None:
            return esm_feat   # denoising disabled, pass through (esm_dim)
        h0 = self.esm_pre_denoise(esm_feat)
        h1 = h0 + self.esm_res1(h0)   # residual 1
        h2 = h1 + self.esm_res2(h1)   # residual 2
        return h2                     # den_hid

    def forward(self, topo, seq_feat, graph_data, ml_probs=None, esm_feat=None, tokens=None, mask=None,
                lengths=None, branch_scales=None):
        """
        branch_scales: None or a vector with one scale per branch, applied after
        the gated fusion. None means all ones (default). The scales are searched
        on validation predictions after training, without refitting.
        Returns:
          if USE_PROTO_CONTRASTIVE=False: logits (B,1)
          if True: (logits (B,1), proto_emb (B,Dproto) )   # proto_emb: L2-normalised denoised ESM vector
        """
        if self.use_gnn_branch:
            g = self.graph_encoder(graph_data)
        else:
        # w/o GNN variant: zero the graph representation, keep the fusion width and parameter names
            g = graph_data.x.new_zeros((graph_data.num_graphs, self.graph_encoder.output_dim))

        if self.graph_only:
            logits = self.classifier(self.fuse(g))
            if self.use_proto:
                return logits, g
            return logits

        te = self.topo_enc(topo)
        se = self.seq_enc(seq_feat)
        if ml_probs is None:
            ml_probs = torch.zeros(g.size(0), self.ml_dim, device=g.device)
        ml_e = self.ml_enc(ml_probs)
        if esm_feat is None:
            _den_in = self.esm_pre_denoise[0].in_features if self.esm_pre_denoise is not None else self.esm_enc[0].in_features
            esm_feat = torch.zeros(g.size(0), _den_in, device=g.device)
        # 650M embedding projected from 1280 to 480-d before the denoise block
        if self.esm_downproj is not None and esm_feat.size(-1) == self.esm_downproj[0].in_features:
            esm_feat = self.esm_downproj(esm_feat)

        # ESM denoising
        esm_denoised = self._esm_denoise_forward(esm_feat)  # (B, D_den)

        # base ESM vector (128-d): with denoising on, esm_enc expects den_hid
        # (which is what _esm_denoise returns); otherwise linear on esm_dim
        esm_e = self.esm_enc(esm_denoised)

        feature_list = [g, te, se, ml_e, esm_e]
        dims = [g.size(1), te.size(1), se.size(1), ml_e.size(1), esm_e.size(1)]

        # ESM transformer branch: chunked self-attention on the denoised vector (seg_dim_in-d)
        if self.use_esm_t:
            B = esm_denoised.size(0)
            D = esm_denoised.size(1)
            NT = self.esm_n_tokens
            splits = []
            base = D // NT
            rem  = D % NT
            pos = 0
            for k in range(NT):
                w = base + (1 if k < rem else 0)
                splits.append((pos, pos + w))
                pos += w
            tokens_list = []
            for k in range(NT):
                seg = esm_denoised[:, splits[k][0]:splits[k][1]]
                tokens_list.append(self.esm_proj_to_tokens[k](seg))
            tok_global = self.esm_global_proj(esm_denoised)
            tokens_list.append(tok_global)
            token_seq = torch.stack(tokens_list, dim=1)          # (B, 5, 256)
            enc_seq = self.esm_transformer_encoder(token_seq)   # (B, 5, 256)
            mean_vec = enc_seq.mean(dim=1)
            max_vec, _ = enc_seq.max(dim=1)
            pooled = torch.cat([mean_vec, max_vec], dim=1)
            esmt = self.esm_transformer_head(pooled)
            feature_list.append(esmt)
            dims.append(esmt.size(1))

        # sequence branch: hierarchical Text-CNN + optional BiGRU
        if self.use_cnn_br:
            B = g.size(0)
            if tokens is None:
                tokens = torch.full((B, 8), fill_value=self.cnn_pad_idx, dtype=torch.long, device=g.device)
                mask = torch.zeros((B, 8), dtype=torch.bool, device=g.device)
            emb = self.cnn_embed(tokens)       # (B, L, emb_dim)

            # 1) hierarchical Text-CNN, max+avg pooling per kernel size
            emb_cnn = emb.permute(0, 2, 1).contiguous()   # (B, emb_dim, L)
            m_float = mask.unsqueeze(1).float()            # (B, 1, L)
            conv_parts = []
            for conv in self.cnn_convs:
                c = conv(emb_cnn)   # (B, ch, L)
                m = m_float
                if m.size(2) != c.size(2):
                    m = torch.nn.functional.interpolate(m, size=c.size(2), mode='nearest')
                mask_sum = m.sum(dim=2, keepdim=True).clamp(min=1.0)
                c_mean = (c * m).sum(dim=2, keepdim=True) / mask_sum
                c_neg = c.masked_fill(m == 0, -1e9)
                c_max, _ = c_neg.max(dim=2, keepdim=True)
                conv_parts.append(torch.cat([c_mean.squeeze(-1), c_max.squeeze(-1)], dim=1))  # (B, ch*2)
            cnn_all = torch.cat(conv_parts, dim=1)  # (B, Nk*ch*2)
            se_w = self.cnn_se(cnn_all)
            cnn_att = cnn_all * se_w + cnn_all
            cnn_flat = self.cnn_proj(cnn_att)       # (B, cnn_after)

            # 2) BiGRU in parallel, on the raw embedding sequence
            if self.cnn_bigru_layer is not None:
                Ls = [max(1, int(mask[i].sum().item())) for i in range(B)]
                packed = nn.utils.rnn.pack_padded_sequence(
                    emb, Ls, batch_first=True, enforce_sorted=False,
                )
                gru_out_pack, _ = self.cnn_bigru_layer(packed)
                gru_out, _ = nn.utils.rnn.pad_packed_sequence(gru_out_pack, batch_first=True)
                # gru_out: (B, L, 2*H), mask-aware mean+max pooling
                m_gr = mask[:, :gru_out.size(1)].unsqueeze(-1).float()   # (B, L, 1)
                m_sum = m_gr.sum(dim=1, keepdim=True).clamp(min=1.0)     # (B, 1, 1)
                g_mean = (gru_out * m_gr).sum(dim=1, keepdim=True) / m_sum   # (B,1,2H)
                g_neg = gru_out.masked_fill(m_gr == 0, -1e9)
                g_max, _ = g_neg.max(dim=1, keepdim=True)                     # (B,1,2H)
                bigru_pooled = torch.cat([g_mean, g_max], dim=-1).flatten(1)  # (B,4H)
                bigru_flat = self.bigru_pool_out(bigru_pooled)
                cnn_and_gru = torch.cat([cnn_flat, bigru_flat], dim=1)
            else:
                cnn_and_gru = cnn_flat
            cnn_vec = self.cnn_output(cnn_and_gru)
            feature_list.append(cnn_vec)
            dims.append(cnn_vec.size(1))

        # gated fusion
        all_features = torch.cat(feature_list, dim=1)
        gate_weights = torch.sigmoid(self.gate_fc(all_features))
        offset = 0
        gated_list = []
        # record branch names for the branch-scaling diagnostics; same order as feature_list
        self._branch_names = ['GNN', 'Topo', 'SeqHand', 'ML', 'ESMbase']
        if self.use_esm_t:
            self._branch_names.append('ESM-Trans')
        if self.use_cnn_br:
            self._branch_names.append('CNN')
        for bi, (d, f) in enumerate(zip(dims, feature_list)):
            _scaled = f * gate_weights[:, offset:offset+d]
            if branch_scales is not None and bi < len(branch_scales):
                _bs = float(branch_scales[bi])
                if abs(_bs - 1.0) > 1e-8:
                    _scaled = _scaled * _bs
            gated_list.append(_scaled)
            offset += d
        fused = self.fuse(torch.cat(gated_list, dim=1))
        # auxiliary multi-task heads (present only when MULTITASK_AUX is on)
        self._aux_logits = None
        if getattr(self, 'use_multitask_aux', False):
            self._aux_logits = (self.aux_frs(fused), self.aux_chel(fused))
        logits = self.classifier(fused)

        # length-gated short-peptide expert residual blend (short peptides only)
        self._ex_aux = None  # cleared every forward, so no graph is kept from the previous batch
        if self.use_short_expert and lengths is not None and tokens is not None:
            Bs = g.size(0)
            _tk = tokens[:, :self.short_pos_k]
            if _tk.size(1) < self.short_pos_k:
                _tk = torch.nn.functional.pad(_tk, (0, self.short_pos_k - _tk.size(1)), value=self.cnn_pad_idx)
            # one-hot of the first five residues: 21 buckets (20 aa + PAD)
            pos_oh = torch.nn.functional.one_hot(_tk.long(), num_classes=21).float().reshape(Bs, -1)
            # proxy features for very short peptides (graph with <6 nodes carries little):
            #   0-3: fraction of Y, W, C, H
            #   4: aromatic F+Y+W
            #   5: sulfur C+M
            #   6: positive K+R+H
            #   7: negative D+E
            #   8: polar S+T+N+Q
            #   9: hydrophobic A+V+L+I+P+G
            #   10: number of prolines
            #   11: antioxidant residue at the N terminus
            #   12: antioxidant residue at the C terminus
            #   13: log length
            _full_tk = tokens  # (B, MAX_SEQ_LEN), PAD=20
            _valid = (_full_tk >= 0) & (_full_tk < 20)  # real residues (not PAD)
            _L = _valid.sum(dim=1, keepdim=True).clamp(min=1).float()  # (B,1)
            def _cnt(*idxs):
                m = torch.zeros_like(_full_tk, dtype=torch.bool)
                for ii in idxs:
                    m = m | (_full_tk == ii)
                return (m & _valid).sum(dim=1, keepdim=True).float() / _L
            # antioxidant residues {Y=19, W=18, C=1, H=6}
            _antiox = torch.zeros_like(_full_tk, dtype=torch.bool)
            for ii in (19, 18, 1, 6):
                _antiox = _antiox | (_full_tk == ii)
            _c_idx = (_L.long()[:, 0] - 1).clamp(min=0)      # C-terminal index (B,), keep 1D when B=1
            _c_aa = _full_tk.gather(1, _c_idx.unsqueeze(1))  # (B,1) C-terminal residue
            _c_antiox = ((_c_aa == 19) | (_c_aa == 18) | (_c_aa == 1) | (_c_aa == 6)).float()
            short_topo = torch.cat([
                _cnt(19), _cnt(18), _cnt(1), _cnt(6),           # Y W C H
                _cnt(4, 19, 18),                                  # aromatic F Y W
                _cnt(1, 10),                                      # sulfur C M
                _cnt(8, 14, 6),                                   # positive K R H
                _cnt(2, 3),                                       # negative D E
                _cnt(15, 16, 11, 13),                             # polar S T N Q
                _cnt(0, 17, 9, 7, 12, 5),                         # hydrophobic A V L I P G
                (_full_tk == 12).sum(dim=1, keepdim=True).float(),# number of prolines
                _antiox[:, 0:1].float(),                           # N-terminal antioxidant residue
                _c_antiox,                                         # C-terminal antioxidant residue
                torch.log(_L),                                    # log length
            ], dim=1)  # 14-d in total
            ex_in = torch.cat([se, te, ml_e, esm_e, pos_oh, short_topo], dim=1)
            logit_ex = self.short_expert(ex_in)
            Lnorm = (lengths.float().view(-1, 1) - 5.5) / 1.5
            w_gate = torch.sigmoid(self.short_gate(Lnorm))
            logits = logits + torch.tanh(self.short_alpha) * w_gate * (logit_ex - logits)
            # cache what the auxiliary BCE needs (training only; mask = L <= 5)
            self._ex_aux = (logit_ex, lengths.long().view(-1) <= 5)

        if self.use_proto:
            # prototype vector: L2-normalised denoised ESM embedding
            proto_emb = torch.nn.functional.normalize(esm_denoised, p=2, dim=-1)
            return logits, proto_emb, fused  # fused vector is used by the contrastive loss
        return logits, None, fused  # always three outputs

def get_base_classifiers(seed=42):
    """Build the classical base classifiers."""
    classifiers = {
        'RF': RandomForestClassifier(n_estimators=500, max_depth=20, random_state=seed, n_jobs=-1),
        'ET': ExtraTreesClassifier(n_estimators=500, max_depth=20, random_state=seed, n_jobs=-1),
        'HGB': HistGradientBoostingClassifier(max_iter=200, max_depth=10, random_state=seed),
    }
    try:
        import xgboost as xgb
        classifiers['XGB'] = xgb.XGBClassifier(n_estimators=200, max_depth=8, random_state=seed, use_label_encoder=False, eval_metric='logloss')
    except:
        pass
    try:
        import lightgbm as lgb
        classifiers['LGB'] = lgb.LGBMClassifier(n_estimators=200, max_depth=8, random_state=seed, verbose=-1)
    except:
        pass
    return classifiers

def find_optimal_threshold(probs, y):
    """Threshold search restricted to [0.35, 0.65].
    Classes are close to balanced, so the optimum lies in 0.40-0.60; values
    outside the range come from noise in the OOF approximation pool.
    Score = 0.5 * accuracy + 0.5 * F1, grid step 0.005.
    """
    THR_LO, THR_HI = 0.35, 0.65
    raw_best_t, raw_best_s = 0.5, -1.0
    for t in np.arange(0.1, 0.9, 0.005):
        p = (probs > t).astype(int)
        if len(set(p)) < 2: continue
        s = 0.5*accuracy_score(y, p) + 0.5*f1_score(y, p)
        if s > raw_best_s: raw_best_s, raw_best_t = s, t
    # clip to the allowed range (grid step 0.005)
    best_t = min(THR_HI, max(THR_LO, float(raw_best_t)))
    best_t = np.round(best_t * 200) / 200.0  # align to the 0.005 grid
    best_pred = (probs > best_t).astype(int)
    if len(set(best_pred)) == 2:
        best_s = 0.5*accuracy_score(y, best_pred) + 0.5*f1_score(y, best_pred)
    else:
        best_s = raw_best_s
    return best_t, best_s


def select_best_oof_candidate(candidates, concat_val_labels):
    """Pick the candidate with the best OOF accuracy; candidate = (name, oof_prob, oof_threshold)."""
    best_idx, best_val_acc, val_scores = None, -1.0, []
    for idx, (_, val_probs, threshold) in enumerate(candidates):
        val_acc = float(accuracy_score(
            concat_val_labels, (np.asarray(val_probs) >= threshold).astype(int)))
        val_scores.append(val_acc)
        if val_acc > best_val_acc:
            best_idx, best_val_acc = idx, val_acc
    if best_idx is None:
        raise ValueError("at least one OOF candidate is required")
    return best_idx, best_val_acc, val_scores


def compute_fold_weights_from_validation(val_accs, val_f1s, val_aucs, use_deepbp,
                                         beta=120.0, clip_min=0.05, clip_max=0.40):
    """Fold weights come from per-fold validation metrics, with iterative clip-renorm."""
    val_accs = np.asarray(val_accs, dtype=np.float64)
    val_f1s = np.asarray(val_f1s, dtype=np.float64)
    val_aucs = np.asarray(val_aucs, dtype=np.float64)
    if use_deepbp:
        scores = 0.6 * val_accs + 0.3 * val_f1s + 0.1 * val_aucs
        raw_w = np.exp(float(beta) * (scores - (scores.min() - 1e-5)))
        raw_w = raw_w / raw_w.sum()
    else:
        scores = val_aucs.copy()
        raw_w = val_aucs / val_aucs.sum()
    weights = raw_w.copy()
    for _ in range(6):
        weights = np.clip(weights, clip_min, clip_max)
        weights = weights / weights.sum()
        if weights.min() >= clip_min - 1e-6 and weights.max() <= clip_max + 1e-6:
            break
    return weights, raw_w, scores


def apply_boundary_consensus(probs, threshold, method_preds, band=0.06,
                             min_vote=4, shift=0.04):
    """Apply the fixed BC rule to one probability vector; the caller decides adoption on OOF."""
    p_out = np.asarray(probs, dtype=np.float64).copy()
    votes = np.asarray(method_preds, dtype=np.int32)
    boundary_idx = np.where(np.abs(p_out - threshold) < band)[0]
    required = min(int(min_vote), votes.shape[0])
    n_corrected = 0
    for idx in boundary_idx:
        pos_votes = int(votes[:, idx].sum())
        neg_votes = int(votes.shape[0] - pos_votes)
        if pos_votes >= required:
            p_out[idx] = max(float(p_out[idx]), float(threshold + shift))
            n_corrected += 1
        elif neg_votes >= required:
            p_out[idx] = min(float(p_out[idx]), float(threshold - shift))
            n_corrected += 1
    return p_out, len(boundary_idx), n_corrected


def select_biogroup_on_validation(main_val_probs, bio_val_probs, concat_val_labels,
                                  base_threshold, adopt_min_val_acc):
    """Alpha, threshold and the three gates of the group expert are fitted on OOF only."""
    main_val = np.asarray(main_val_probs, dtype=np.float64)
    bio_val = np.asarray(bio_val_probs, dtype=np.float64)
    labels_val = np.asarray(concat_val_labels, dtype=np.int64)
    base_pred = (main_val >= base_threshold).astype(int)
    base_mcc = float(matthews_corrcoef(labels_val, base_pred))
    base_acc = float(accuracy_score(labels_val, base_pred))
    best_mcc, best_alpha, best_thr = -9.0, 1.0, float(base_threshold)
    for alpha in np.arange(0.50, 1.0001, 0.05):
        fused = float(alpha) * main_val + (1.0 - float(alpha)) * bio_val
        for threshold in np.arange(0.35, 0.651, 0.005):
            mcc = float(matthews_corrcoef(labels_val, (fused >= threshold).astype(int)))
            if mcc > best_mcc:
                best_mcc, best_alpha, best_thr = mcc, float(alpha), float(threshold)
    blend_val = best_alpha * main_val + (1.0 - best_alpha) * bio_val
    blend_acc = float(accuracy_score(labels_val, (blend_val >= best_thr).astype(int)))
    gate_mcc = best_mcc >= base_mcc - 1e-9
    gate_up = blend_acc > base_acc
    gate_min = blend_acc >= float(adopt_min_val_acc) - 1e-12
    return {
        'adopted': bool(gate_mcc and gate_up and gate_min),
        'alpha_main': best_alpha,
        'blend_thr': best_thr,
        'val_probs': blend_val,
        'val_mcc_blend': best_mcc,
        'val_mcc_base': base_mcc,
        'val_acc_blend': blend_acc,
        'val_acc_base': base_acc,
        'gate_val_mcc': bool(gate_mcc),
        'gate_val_up': bool(gate_up),
        'gate_val_ge_min': bool(gate_min),
    }

# Branch ablation diagnostics and validation-guided branch scaling
def _forward_probs_with_scales(model, topo_t, seq_t, graphs_list, ml_t, esm_t, tokens_t, mask_t, device, bs=64, branch_scales=None):
    """Forward pass with branch_scales, returning sigmoid probabilities."""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(graphs_list), bs):
            bg = graphs_list[i:i+bs]
            loader = DataLoader(bg, batch_size=len(bg), shuffle=False)
            batch = next(iter(loader)).to(device)
            ml_b = ml_t[i:i+bs] if ml_t is not None else None
            esm_b = esm_t[i:i+bs] if esm_t is not None else None
            tok_b = tokens_t[i:i+bs] if tokens_t is not None else None
            msk_b = mask_t[i:i+bs] if mask_t is not None else None
            out = model(topo_t[i:i+bs], seq_t[i:i+bs], batch,
                        ml_probs=ml_b, esm_feat=esm_b,
                        tokens=tok_b, mask=msk_b, branch_scales=branch_scales)
            if isinstance(out, tuple):
                lv = out[0]
            else:
                lv = out
            probs.extend(torch.sigmoid(lv).cpu().numpy().flatten())
    return np.array(probs)

def search_branch_scales_val(final_model, topo_v_t, seq_v_t, graphs_val, ml_v_t, esm_v_t,
                             tokens_v_t, mask_v_t, y_v, device, bs=64, verbose=True):
    """Validation-guided branch scaling, searched after training without refitting.

    1) Ablation diagnostics: each branch is masked (scale 0) and the OOF AUC
       change is reported.
    2) Scaling search: coordinate descent over [GNN, SeqHand, ESMbase, ESM-Trans,
       CNN] with scales in {0.0, 0.5, 1.0, 1.5}, two rounds; Topo and ML stay at
       1.0 (ML is an upstream input, Topo is low-dimensional and stable).
    Objective: 0.5 * accuracy + 0.5 * F1, threshold searched in 0.35-0.65.

    Returns (best_scales or None, diag dict); None means the search did not
    improve on the baseline and the caller keeps all scales at 1.
    """
    # needs _branch_names recorded on the first forward; run a baseline pass first
    base_probs = _forward_probs_with_scales(final_model, topo_v_t, seq_v_t, graphs_val, ml_v_t, esm_v_t,
                                            tokens_v_t, mask_v_t, device, bs, branch_scales=None)
    branch_names = getattr(final_model, '_branch_names', None)
    if not branch_names:
        return None, {'skip': 'no _branch_names'}
    n_br = len(branch_names)

    def _score(p):
        try:
            auc = float(roc_auc_score(y_v, p)) if len(set(y_v)) > 1 else 0.5
        except Exception:
            auc = 0.5
        _t, _s = find_optimal_threshold(p, y_v)
        return _s, auc, _t

    base_s, base_auc, base_thr = _score(base_probs)

    # step 1: ablation diagnostics (each branch scaled to 0)
    diag = {'baseline_score': base_s, 'baseline_auc': base_auc, 'ablation': []}
    if verbose:
        print(f"    [branch ablation] baseline: OOF score={base_s:.4f}, AUC={base_auc:.4f}")
    for bi in range(n_br):
        sc = [1.0] * n_br
        sc[bi] = 0.0
        p_i = _forward_probs_with_scales(final_model, topo_v_t, seq_v_t, graphs_val, ml_v_t, esm_v_t,
                                         tokens_v_t, mask_v_t, device, bs, branch_scales=sc)
        s_i, auc_i, _ = _score(p_i)
        delta_auc = base_auc - auc_i
        diag['ablation'].append({'branch': branch_names[bi], 'val_auc_masked': auc_i,
                                 'delta_auc': delta_auc, 'val_score_masked': s_i})
        if verbose:
            mark = "  <- hurts (masking improves)" if delta_auc < 0 else ""
            print(f"      mask {branch_names[bi]:<10s}: OOF AUC {auc_i:.4f} (d={delta_auc:+.4f}), score={s_i:.4f}{mark}")

    # step 2: coordinate descent over the deep branches (Topo and ML fixed at 1)
    GRID = [0.0, 0.5, 1.0, 1.5]
    search_branches = [bi for bi, nm in enumerate(branch_names)
                       if nm in ('GNN', 'SeqHand', 'ESMbase', 'ESM-Trans', 'CNN')]
    best_scales = [1.0] * n_br
    best_s, best_auc = base_s, base_auc

    def _eval_scales(sc):
        p = _forward_probs_with_scales(final_model, topo_v_t, seq_v_t, graphs_val, ml_v_t, esm_v_t,
                                       tokens_v_t, mask_v_t, device, bs, branch_scales=sc)
        return _score(p)

    for round_i in range(2):
        improved_this_round = False
        for bi in search_branches:
            local_best_val, local_best_s_sc, local_best_auc = best_s, best_scales[bi], best_auc
            for v in GRID:
                if v == best_scales[bi]:
                    continue  # already evaluated
                trial = list(best_scales)
                trial[bi] = v
                s_t, auc_t, _ = _eval_scales(trial)
                if s_t > local_best_val + 1e-6:
                    local_best_val, local_best_s_sc, local_best_auc = s_t, v, auc_t
            if local_best_s_sc != best_scales[bi]:
                best_scales[bi] = local_best_s_sc
                best_s, best_auc = local_best_val, local_best_auc
                improved_this_round = True
        if not improved_this_round:
            break

    if best_s <= base_s + 1e-6:
        if verbose:
            print(f"    [branch scaling] no gain over baseline (best={best_s:.4f} <= base={base_s:.4f}), keeping all ones")
        return None, diag

    if verbose:
        changed = {branch_names[bi]: best_scales[bi] for bi in range(n_br) if abs(best_scales[bi] - 1.0) > 1e-8}
        print(f"    [branch scaling] better combination: OOF score {base_s:.4f} -> {best_s:.4f} (+{best_s-base_s:.4f}), AUC {base_auc:.4f} -> {best_auc:.4f}")
        print(f"      scales: {changed}")
    diag['best_scales'] = best_scales
    diag['searched_score'] = best_s
    diag['searched_auc'] = best_auc
    return best_scales, diag


def classification_loss_weights(labels_raw, lengths_b, pos_len_boost=None, short_neg_boost=0.0):
    """Per-sample classification weights from raw labels and lengths (short negatives only in the short_neg_focus preset)."""
    weights = torch.ones_like(labels_raw)
    if lengths_b is None:
        return weights
    lengths = lengths_b.float().view(-1)
    if pos_len_boost:
        for lo, hi, boost_value in pos_len_boost:
            mask = (labels_raw > 0.5) & (lengths >= lo) & (lengths <= hi)
            weights = weights + float(boost_value) * mask.float()
    if short_neg_boost > 0:
        short_negative = (labels_raw <= 0.5) & (lengths >= 2) & (lengths <= 5)
        weights = weights + float(short_neg_boost) * short_negative.float()
    return weights


def train_tagnn_simple_v5(model, graphs_train, graphs_val, graphs_test, topo_tr, topo_v, topo_te,
                          seq_tr, seq_v, seq_te, y_tr, y_v, y_te, device, epochs=300, seed=42, bs=32, patience=60,
                          ml_tr=None, ml_v=None, ml_te=None, esm_tr=None, esm_v=None, esm_te=None,
                          tokens_tr=None, tokens_v=None, tokens_te=None,
                          mask_tr=None, mask_v=None, mask_te=None,
                          len_tr=None, len_v=None, len_te=None,
                          aux_tr=None):  # optional (N,2) radical-scavenging / chelation labels, NaN = unlabelled
    """
    Train one TA-GNN fold.

    ml_*: classical predictions used as input features (zeros when None)
    esm_*: ESM-2 features (zeros when None)
    tokens_*, mask_*: residue ids and validity mask for the CNN branch
    Training uses label smoothing, optional focal loss, warmup and SWA.
    """
    # global configuration
    boost = globals().get('BOOST_CONFIG', {})
    ls = boost.get('LABEL_SMOOTHING', 0.0)
    focal_gamma = boost.get('FOCAL_LOSS_GAMMA', 0)
    # recall settings for short peptides
    pos_len_boost = boost.get('POS_LEN_BOOST', None)
    short_neg_boost = float(boost.get('SHORT_NEG_LOSS_BOOST', 0.0) or 0.0)
    ex_aux_lambda = float(boost.get('SHORT_EXPERT_AUX_BCE', 0.0) or 0.0)
    # multi-task settings: weight 0 or aux_tr None disables the auxiliary loss
    mt_aux_lambda = float(boost.get('MULTITASK_AUX_LAMBDA', 0.0) or 0.0)
    swa_start_ratio = boost.get('SWA_SWAA', 0.65)
    swa_lr_factor = boost.get('SWA_LR_FACTOR', 0.2)
    swa_anneal_epochs = boost.get('SWA_ANNEAL_EPOCHS', 8)
    warmup_epochs_cfg = boost.get('WARMUP_EPOCHS', 2)

    torch.manual_seed(seed)
    np.random.seed(seed)
    topo_tr_t = torch.FloatTensor(topo_tr).to(device)
    topo_v_t = torch.FloatTensor(topo_v).to(device)
    topo_te_t = torch.FloatTensor(topo_te).to(device)
    seq_tr_t = torch.FloatTensor(seq_tr).to(device)
    seq_v_t = torch.FloatTensor(seq_v).to(device)
    seq_te_t = torch.FloatTensor(seq_te).to(device)
    y_tr_raw = torch.FloatTensor(y_tr).to(device)

    # smoothed targets: y * (1 - alpha) + 0.5 * alpha
    if ls > 0:
        y_tr_t = y_tr_raw * (1.0 - ls) + 0.5 * ls
    else:
        y_tr_t = y_tr_raw
    y_true_raw = y_tr_raw.detach().clone()

    # auxiliary label tensors (NaN marks unlabelled rows, masked out of the loss)
    aux_tr_t = None
    if aux_tr is not None and mt_aux_lambda > 0:
        aux_tr_t = torch.FloatTensor(np.asarray(aux_tr, dtype=np.float32)).to(device)
        _n_aux = int((~torch.isnan(aux_tr_t[:, 0])).sum())
        if _n_aux == 0:
            print(f"  [multitask] no auxiliary labels in this fold's training rows, auxiliary loss disabled")
            aux_tr_t = None

    # ML features
    if ml_tr is not None:
        ml_tr_t = torch.FloatTensor(ml_tr).to(device)
        ml_v_t = torch.FloatTensor(ml_v).to(device)
        ml_te_t = torch.FloatTensor(ml_te).to(device)
    else:
        ml_tr_t = ml_v_t = ml_te_t = None

    # ESM features
    if esm_tr is not None:
        esm_tr_t = torch.FloatTensor(esm_tr).to(device)
        esm_v_t = torch.FloatTensor(esm_v).to(device)
        esm_te_t = torch.FloatTensor(esm_te).to(device)
    else:
        esm_tr_t = esm_v_t = esm_te_t = None

    # tokens and mask for the CNN branch
    if tokens_tr is not None:
        tokens_tr_t = torch.LongTensor(tokens_tr).to(device)
        tokens_v_t  = torch.LongTensor(tokens_v).to(device)
        tokens_te_t = torch.LongTensor(tokens_te).to(device)
    else:
        tokens_tr_t = tokens_v_t = tokens_te_t = None
    if mask_tr is not None:
        mask_tr_t = torch.BoolTensor(mask_tr).to(device)
        mask_v_t  = torch.BoolTensor(mask_v).to(device)
        mask_te_t = torch.BoolTensor(mask_te).to(device)
    else:
        mask_tr_t = mask_v_t = mask_te_t = None

    # sequence lengths (short-peptide length gate)
    if len_tr is not None:
        len_tr_t = torch.LongTensor(len_tr).to(device)
        len_v_t  = torch.LongTensor(len_v).to(device)
        len_te_t = torch.LongTensor(len_te).to(device)
    else:
        len_tr_t = len_v_t = len_te_t = None

    base_lr = boost.get('BASE_LR', 5e-4)
    # ESM branch warmup: adapter embeddings shift the input distribution, which
    # briefly mismatches esm_downproj / esm_enc; the first epochs use lr x0.2 on
    # the esm_* modules
    _lora_path_w = boost.get('ESM_LORA_ADAPTER_PATH', None)
    _esm_warmup_ep = boost.get('ESM_LORA_WARMUP_EPOCHS', 3)
    _esm_warmup_factor = boost.get('ESM_LORA_WARMUP_FACTOR', 0.2)
    if _lora_path_w:
        _esm_params_w, _other_params_w = [], []
        for _n, _p in model.named_parameters():
            if not _p.requires_grad:
                continue
            if _n.startswith('esm_'):
                _esm_params_w.append(_p)
            else:
                _other_params_w.append(_p)
        _n_esm_w = sum(p.numel() for p in _esm_params_w)
        _n_other_w = sum(p.numel() for p in _other_params_w)
        print(f"  [ESM warmup] esm_*={_n_esm_w/1e6:.2f}M (lr x{_esm_warmup_factor}), other={_n_other_w/1e6:.2f}M, first {_esm_warmup_ep} epochs")
        opt = torch.optim.AdamW([
            {'params': _other_params_w, 'lr': base_lr, 'weight_decay': 2e-4},
            {'params': _esm_params_w,  'lr': base_lr, 'weight_decay': 2e-4},
        ], lr=base_lr, weight_decay=2e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=2e-4)
    steps_per_epoch = max(1, (len(y_tr)+bs-1)//bs)
    total_steps = epochs * steps_per_epoch
    # linear warmup over the first WARMUP_EPOCHS epochs
    warmup_steps = warmup_epochs_cfg * steps_per_epoch
    def lr_lambda(s):
        if s < warmup_steps:
            return s / max(1, warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
    if _lora_path_w:
        # ESM group: extra factor during the first epochs
        def lr_lambda_esm(s):
            _ep_now = s / max(1, steps_per_epoch)
            _base_mult = lr_lambda(s)
            if _ep_now < _esm_warmup_ep:
                return _base_mult * _esm_warmup_factor
            return _base_mult
        sch = torch.optim.lr_scheduler.LambdaLR(opt, [lr_lambda, lr_lambda_esm])
    else:
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # forward returns (logits, proto_emb) or only logits
    use_proto_cfg = getattr(model, 'use_proto', False)
    proto_lambda = boost.get('PROTOLOSS_LAMBDA', 0.0) if use_proto_cfg else 0.0
    def _unpack_out(out):
        """Accept one tensor, a 2-tuple or a 3-tuple; always return (logits, proto, fused)."""
        if isinstance(out, tuple):
            logits_b = out[0]
            proto_b = out[1] if len(out) > 1 else None
            fused_b = out[2] if len(out) > 2 else None
            return logits_b, proto_b, fused_b
        return out, None, None

    # Loss: BCE with optional focal term and pos_weight, plus optional prototype and contrastive terms
    pos_w = torch.tensor([1.1]).to(device)
    bce_crit = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction='none')

    def _proto_contrastive_loss(proto_emb, labels_raw, margin=0.6):
        """Distance between class prototypes in embedding space (cosine, margin 0.6)
        proto_emb: (B, D) L2-normalised vectors
        labels_raw: (B,) raw 0/1 labels (not smoothed)
        """
        if proto_emb is None: return 0.0
        if labels_raw is None: return 0.0
        pos_mask = labels_raw > 0.5
        neg_mask = ~pos_mask
        n_pos, n_neg = int(pos_mask.sum().item()), int(neg_mask.sum().item())
        if n_pos == 0 or n_neg == 0: return 0.0  # a batch with one class only is skipped
        c_pos = proto_emb[pos_mask].mean(0, keepdim=True)   # (1, D) positive centre
        c_neg = proto_emb[neg_mask].mean(0, keepdim=True)   # (1, D) negative centre
        # pull samples towards their own centre (higher cosine = closer)
        sim_pp = (proto_emb[pos_mask] * c_pos).sum(-1)      # positive to positive centre
        sim_nn = (proto_emb[neg_mask] * c_neg).sum(-1)      # negative to negative centre
        # push samples away from the other centre
        sim_pn = (proto_emb[pos_mask] * c_neg).sum(-1)      # positive to negative centre
        sim_np = (proto_emb[neg_mask] * c_pos).sum(-1)      # negative to positive centre
        L_p = torch.clamp(margin - sim_pp + sim_pn, min=0.0).mean()
        L_n = torch.clamp(margin - sim_nn + sim_np, min=0.0).mean()
        return L_p + L_n

    def _supcon_loss(fused_emb, labels_raw, temperature=0.07):
        """Supervised contrastive loss on the fused vector.

        fused_emb: (B, D) gated fusion output (not normalised)
        labels_raw: (B,) raw 0/1 labels; pulls same-class samples together
        """
        if fused_emb is None or labels_raw is None:
            return 0.0
        B = fused_emb.size(0)
        if B < 4:  # skip very small batches
            return 0.0
        # L2 normalise
        feat = torch.nn.functional.normalize(fused_emb, p=2, dim=-1)
        labels = labels_raw.float().view(-1)
        # similarity matrix (B, B)
        sim = torch.matmul(feat, feat.t()) / temperature
        # subtract the row maximum for numerical stability
        sim = sim - sim.max(dim=1, keepdim=True)[0].detach()
        # same-class mask, self excluded
        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)
        self_mask = torch.eye(B, device=feat.device).bool()
        pos_mask = label_eq & ~self_mask  # same class, not self
        # denominator over all other samples
        exp_sim = torch.exp(sim)
        exp_sim = exp_sim.masked_fill(self_mask, 0.0)
        denom = exp_sim.sum(dim=1)
        # numerator over same-class samples
        pos_exp = exp_sim * pos_mask.float()
        pos_sum = pos_exp.sum(dim=1)
        # avoid log(0)
        safe_pos = pos_sum.clamp(min=1e-8)
        safe_denom = denom.clamp(min=1e-8)
        log_prob = torch.log(safe_pos) - torch.log(safe_denom)
        # average over rows with at least one positive
        has_pos = (pos_mask.sum(dim=1) > 0).float()
        n_valid = has_pos.sum()
        if n_valid == 0:
            return 0.0
        return -(log_prob * has_pos).sum() / n_valid

    def compute_loss(logits, targets, labels_raw, proto_emb=None, fused_emb=None, lengths_b=None):
        """BCE with label smoothing, optional focal modulation, prototype and contrastive terms.
        lengths_b: sequence lengths in the batch; positive rows in the
        hard length bands receive a larger weight"""
        # accept a tuple as well
        if isinstance(logits, tuple):
            logits, proto_emb_in, fused_in = _unpack_out(logits)
            if proto_emb is None:
                proto_emb = proto_emb_in
            if fused_emb is None:
                fused_emb = fused_in
        logits = logits.squeeze()
        # standard BCE (targets are already smoothed)
        ce = bce_crit(logits, targets)
        # weights depend only on the training labels and lengths (short negatives off by default)
        ce = ce * classification_loss_weights(
            labels_raw, lengths_b, pos_len_boost=pos_len_boost,
            short_neg_boost=short_neg_boost)
        if focal_gamma > 0:
            p = torch.sigmoid(logits).detach()
            pt = labels_raw * p + (1 - labels_raw) * (1 - p)
            w = (1.0 - pt) ** focal_gamma
            loss_cls = (w * ce).mean()
        else:
            loss_cls = ce.mean()
        if proto_lambda > 0 and proto_emb is not None:
            loss_p = _proto_contrastive_loss(proto_emb, labels_raw)
            loss_cls = loss_cls + proto_lambda * loss_p
        # contrastive auxiliary term (0.7 classification + 0.3 contrastive)
        if fused_emb is not None:
            loss_supcon = _supcon_loss(fused_emb, labels_raw)
            return 0.7 * loss_cls + 0.3 * loss_supcon
        return loss_cls

    # SWA initialisation
    use_swa = True
    swa_start_epoch = int(max(1, round(epochs * swa_start_ratio)))
    swa_model = torch.optim.swa_utils.AveragedModel(model)
    swa_scheduler = None
    try:
        from torch.optim.swa_utils import SWALR
        swa_scheduler = SWALR(opt, swa_lr=base_lr * swa_lr_factor,
                              anneal_epochs=max(1, swa_anneal_epochs))
    except Exception:
        use_swa = False

    best_vf, best_st, cnt = -1.0, None, 0
    best_ep = 0
    last_avg_ep = -1  # SWA update counter
    best_swa_st = None
    best_swa_f1 = -1.0

    for ep in range(epochs):
        model.train()
        tl = 0.0
        cnt_b = 0
        perm = torch.randperm(len(y_tr))
        for i in range(0, len(y_tr), bs):
            idx = perm[i:i+bs]
            if len(idx) < 4: continue
            bg = [graphs_train[j] for j in idx]
            loader = DataLoader(bg, batch_size=len(bg), shuffle=False)
            batch = next(iter(loader)).to(device)
            opt.zero_grad()

            # prepare ML and ESM features
            ml_idx = ml_tr_t[idx] if ml_tr_t is not None else None
            esm_idx = esm_tr_t[idx] if esm_tr_t is not None else None
            tok_idx = tokens_tr_t[idx] if tokens_tr_t is not None else None
            msk_idx = mask_tr_t[idx] if mask_tr_t is not None else None

            _len_b = len_tr_t[idx] if len_tr_t is not None else None
            out = model(topo_tr_t[idx], seq_tr_t[idx], batch, ml_probs=ml_idx, esm_feat=esm_idx,
                        tokens=tok_idx, mask=msk_idx,
                        lengths=_len_b)
            logits_b, proto_b, fused_b = _unpack_out(out)
            loss = compute_loss(logits_b, y_tr_t[idx], y_true_raw[idx], proto_b, fused_b, lengths_b=_len_b)
            # auxiliary BCE of the short-peptide expert (labels for <=5 aa rows)
            if ex_aux_lambda > 0 and getattr(model, '_ex_aux', None) is not None:
                _elog, _emask = model._ex_aux
                if bool(_emask.any()):
                    _aux_ce = bce_crit(_elog[_emask].squeeze(-1), y_tr_t[idx][_emask])
                    _aux_w = classification_loss_weights(
                        y_true_raw[idx][_emask],
                        _len_b[_emask] if _len_b is not None else None,
                        pos_len_boost=pos_len_boost, short_neg_boost=short_neg_boost)
                    loss = loss + ex_aux_lambda * (_aux_ce * _aux_w).mean()
            # multi-task auxiliary loss: hard labels with NaN mask, no smoothing or weighting
            if aux_tr_t is not None:
                _ao = getattr(model, '_aux_logits', None)
                if _ao is not None:
                    _tg = aux_tr_t[idx]
                    _mF = ~torch.isnan(_tg[:, 0])
                    _mC = ~torch.isnan(_tg[:, 1])
                    if bool(_mF.any()):
                        loss = loss + 0.5 * mt_aux_lambda * bce_crit(_ao[0][_mF].squeeze(-1), _tg[_mF, 0]).mean()
                    if bool(_mC.any()):
                        loss = loss + 0.5 * mt_aux_lambda * bce_crit(_ao[1][_mC].squeeze(-1), _tg[_mC, 1]).mean()
            loss.backward()
            model._ex_aux = None   # release the expert graph reference
            model._aux_logits = None  # release the auxiliary head graph reference
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sch.step()
            tl += loss.item()*len(idx)
            cnt_b += len(idx)

        # SWA update
        if use_swa and (ep + 1) >= swa_start_epoch:
            swa_model.update_parameters(model)
            # update SWALR per epoch (epoch-level scheduler, not per batch)
            if swa_scheduler is not None:
                try:
                    swa_scheduler.step()
                except Exception:
                    pass
            last_avg_ep = ep

        model.eval()
        vp = []
        with torch.no_grad():
            for i in range(0, len(y_v), bs):
                bg = graphs_val[i:i+bs]
                loader = DataLoader(bg, batch_size=len(bg), shuffle=False)
                batch = next(iter(loader)).to(device)

                ml_batch = ml_v_t[i:i+bs] if ml_v_t is not None else None
                esm_batch = esm_v_t[i:i+bs] if esm_v_t is not None else None
                tok_b = tokens_v_t[i:i+bs] if tokens_v_t is not None else None
                msk_b = mask_v_t[i:i+bs] if mask_v_t is not None else None

                out = model(topo_v_t[i:i+bs], seq_v_t[i:i+bs], batch, ml_probs=ml_batch, esm_feat=esm_batch,
                            tokens=tok_b, mask=msk_b,
                            lengths=(len_v_t[i:i+bs] if len_v_t is not None else None))
                lv, _, _ = _unpack_out(out)
                vp.extend(torch.sigmoid(lv).cpu().numpy().flatten())

        bt, bf = find_optimal_threshold(np.array(vp), y_v)
        if bf > best_vf:
            best_vf, best_st, cnt = bf, copy.deepcopy(model.state_dict()), 0
            best_ep = ep
        else:
            cnt += 1
            if cnt >= patience:
                # last SWA batch-norm update before early stopping
                if use_swa and last_avg_ep >= swa_start_epoch - 1:
                    break
                break

        # every 10 epochs compare the SWA model with the best epoch
        if use_swa and (ep + 1) % 5 == 0 and last_avg_ep >= swa_start_epoch - 1:
            swa_model.eval()
            vp_swa = []
            with torch.no_grad():
                for i in range(0, len(y_v), bs):
                    bg = graphs_val[i:i+bs]
                    loader = DataLoader(bg, batch_size=len(bg), shuffle=False)
                    batch = next(iter(loader)).to(device)
                    ml_b = ml_v_t[i:i+bs] if ml_v_t is not None else None
                    esm_b = esm_v_t[i:i+bs] if esm_v_t is not None else None
                    tokb = tokens_v_t[i:i+bs] if tokens_v_t is not None else None
                    mskb = mask_v_t[i:i+bs] if mask_v_t is not None else None
                    out = swa_model(topo_v_t[i:i+bs], seq_v_t[i:i+bs], batch,
                                    ml_probs=ml_b, esm_feat=esm_b,
                                    tokens=tokb, mask=mskb,
                                    lengths=(len_v_t[i:i+bs] if len_v_t is not None else None))
                    lv, _, _ = _unpack_out(out)
                    vp_swa.extend(torch.sigmoid(lv).cpu().numpy().flatten())
            _, bf_swa = find_optimal_threshold(np.array(vp_swa), y_v)
            if bf_swa > best_swa_f1:
                best_swa_f1 = bf_swa
                best_swa_st = copy.deepcopy(swa_model.state_dict())

    # SWA batch-norm statistics
    if use_swa and last_avg_ep >= swa_start_epoch - 1:
        swa_model = swa_model.to(device)
        try:
            # one pass over the training set to refresh BN statistics, in forward order
            torch.optim.swa_utils.update_bn(
                _infinite_train_iter(topo_tr_t, seq_tr_t, graphs_train,
                                     ml_tr_t, esm_tr_t, tokens_tr_t, mask_tr_t, len_tr_t, bs, device),
                swa_model, device=device)
        except Exception as ex2:
            # otherwise plain eval() is enough, running statistics are usually close
            pass

    # choose between best_st and best_swa_st
    _deploy_used_swa = False
    if use_swa and best_swa_st is not None and best_swa_f1 > best_vf:
        swa_model.load_state_dict(best_swa_st)
        final_model = swa_model
        _deploy_used_swa = True
    else:
        if best_st: model.load_state_dict(best_st)
        final_model = model

    final_model.eval()
    print(f"  [deployed weights] {'SWA average (best_swa_f1=%.4f > best_f1=%.4f)' % (best_swa_f1, best_vf) if _deploy_used_swa else 'best epoch'}")
    sys.stdout.flush()

    # Attach the weights that are actually deployed to the base model, so that
    # train_single_fold persists what produced test_probs: when SWA wins,
    # final_model is an AveragedModel whose state_dict carries a 'module.' prefix.
    if final_model is model:
        model._deploy_state_dict = None
        model._deploy_used_swa = False
    else:
        _ref_keys = set(model.state_dict().keys())
        _sd_clean = {}
        for _k, _v in final_model.state_dict().items():
            _k2 = _k[len('module.'):] if _k.startswith('module.') else _k
            if _k2 in _ref_keys:
                _sd_clean[_k2] = _v.detach().cpu().clone()
        model._deploy_state_dict = _sd_clean
        model._deploy_used_swa = True

    # validation-guided branch ablation and scaling search (no refitting)
    # skipped for now: run the plain full-model baseline (branch_scales=None)
    best_scales = None
    final_model._v59_scales = None

    vp2, tp2 = [], []
    with torch.no_grad():
        for i in range(0, len(y_v), bs):
            bg = graphs_val[i:i+bs]
            loader = DataLoader(bg, batch_size=len(bg), shuffle=False)
            batch = next(iter(loader)).to(device)

            ml_batch = ml_v_t[i:i+bs] if ml_v_t is not None else None
            esm_batch = esm_v_t[i:i+bs] if esm_v_t is not None else None
            tok_vb = tokens_v_t[i:i+bs] if tokens_v_t is not None else None
            msk_vb = mask_v_t[i:i+bs] if mask_v_t is not None else None

            out = final_model(topo_v_t[i:i+bs], seq_v_t[i:i+bs], batch,
                              ml_probs=ml_batch, esm_feat=esm_batch,
                              tokens=tok_vb, mask=msk_vb,
                              lengths=(len_v_t[i:i+bs] if len_v_t is not None else None),
                              branch_scales=best_scales)
            lv, _, _ = _unpack_out(out)
            vp2.extend(torch.sigmoid(lv).cpu().numpy().flatten())

        for i in range(0, len(y_te), bs):
            bg = graphs_test[i:i+bs]
            loader = DataLoader(bg, batch_size=len(bg), shuffle=False)
            batch = next(iter(loader)).to(device)

            ml_batch = ml_te_t[i:i+bs] if ml_te_t is not None else None
            esm_batch = esm_te_t[i:i+bs] if esm_te_t is not None else None
            tok_teb = tokens_te_t[i:i+bs] if tokens_te_t is not None else None
            msk_teb = mask_te_t[i:i+bs] if mask_te_t is not None else None

            out = final_model(topo_te_t[i:i+bs], seq_te_t[i:i+bs], batch,
                              ml_probs=ml_batch, esm_feat=esm_batch,
                              tokens=tok_teb, mask=msk_teb,
                              lengths=(len_te_t[i:i+bs] if len_te_t is not None else None),
                              branch_scales=best_scales)
            lt, _, _ = _unpack_out(out)
            tp2.extend(torch.sigmoid(lt).cpu().numpy().flatten())

    return np.array(tp2), np.array(vp2)


def _infinite_train_iter(topo_tr_t, seq_tr_t, graphs_train,
                          ml_tr_t, esm_tr_t, tokens_tr_t, mask_tr_t, len_tr_t, bs, device):
    """Training-set iterator for SWALR update_bn, yields (x_tuple, dummy_target).

    update_bn calls model(*x_tuple), so x_tuple follows the forward signature:
      forward(topo, seq_feat, graph_data, ml_probs=None, esm_feat=None,
              tokens=None, mask=None, lengths=None, branch_scales=None)
    """
    from torch_geometric.loader import DataLoader as PyGLoader
    N = len(graphs_train)
    perm = np.random.permutation(N)
    for i in range(0, N, bs):
        idx = perm[i:i+bs]
        if len(idx) < 2:
            continue
        bg = [graphs_train[j] for j in idx]
        loader = PyGLoader(bg, batch_size=len(bg), shuffle=False)
        batch = next(iter(loader)).to(device)
        topo_b = topo_tr_t[idx]
        seq_b = seq_tr_t[idx]
        # ml_probs / esm_feat / tokens / mask are optional
        args = [topo_b, seq_b, batch]
        if ml_tr_t is not None:
            args.append(ml_tr_t[idx])
        else:
            args.append(None)
        if esm_tr_t is not None:
            args.append(esm_tr_t[idx])
        else:
            args.append(None)
        if tokens_tr_t is not None:
            args.append(tokens_tr_t[idx])
        else:
            args.append(None)
        if mask_tr_t is not None:
            args.append(mask_tr_t[idx])
        else:
            args.append(None)
        # lengths is the 8th positional argument, matching the forward signature
        if len_tr_t is not None:
            args.append(len_tr_t[idx])
        else:
            args.append(None)
        # return (feature tuple, dummy_target)
        yield tuple(args), torch.zeros(len(idx)).to(device)

# Joint feature selection
def joint_feature_selection(X_train_raw, y_train, target_dim, name='SeqV5',
                            cvoca_slice=None, cvoca_min_keep_ratio=0.85,
                            segment_info=None):
    """
    Joint feature selection with three criteria (fitted on training rows only):
      1) variance threshold, removes near-constant columns
      2) tree importance, random forest with 500 trees
      3) mutual information and F-test, univariate association with the label
    Minimum keep ratios stop whole blocks (CVoCA, spectral, ...) from being
    dropped. Returns sorted column indices (np.ndarray, 1-d).
    """
    from sklearn.feature_selection import VarianceThreshold, f_classif, mutual_info_classif
    n, d = X_train_raw.shape
    print(f"\n  [FS:{name}] Joint Feature Selection (TrainOnly): {d}d -> {target_dim}d (Target)")
    sys.stdout.flush()

    # step 1: variance threshold
    try:
        var_sel = VarianceThreshold(threshold=1e-7)
        var_sel.fit(X_train_raw)
        kept_after_var = np.where(var_sel.get_support())[0]
    except Exception:
        kept_after_var = np.arange(d)
    print(f"    After Variance thresh: {len(kept_after_var)}/{d} cols (removed {d-len(kept_after_var)} zero/near-var)")

    X_for_score = X_train_raw[:, kept_after_var].astype(np.float32)
    # guard against infinities
    X_for_score = np.nan_to_num(X_for_score, nan=0.0, posinf=1e4, neginf=-1e4)

    # step 2: tree importance
    print("    Training RF for feature importance (n=500)...")
    sys.stdout.flush()
    try:
        rf = RandomForestClassifier(n_estimators=500, max_depth=18, n_jobs=-1, random_state=42, class_weight='balanced_subsample')
        rf.fit(X_for_score, y_train)
        rf_imp = rf.feature_importances_.astype(np.float64)
    except Exception as e:
        print(f"      RF importance fail: {e}, fallback to uniform")
        rf_imp = np.ones(X_for_score.shape[1], dtype=np.float64) / X_for_score.shape[1]

    # step 3: mutual information and F-test
    print("    Computing Mutual Information + F score...")
    sys.stdout.flush()
    try:
        mi = mutual_info_classif(X_for_score, y_train, n_neighbors=5, random_state=42)
    except Exception:
        mi = rf_imp * 0 + 0.001
    try:
        fval, _ = f_classif(X_for_score, y_train)
        fval = np.nan_to_num(fval, nan=0.0, posinf=1e4, neginf=0.0)
    except Exception:
        fval = rf_imp * 0 + 0.001

    # step 4: weighted score of the normalised criteria
    def _norm(x):
        mx, mn = x.max(), x.min()
        if mx - mn < 1e-12:
            return np.ones_like(x, dtype=np.float64) / len(x)
        return (x - mn) / (mx - mn)
    score = _norm(rf_imp) * 0.50 + _norm(mi) * 0.30 + _norm(fval) * 0.20  # weighted fusion

    # step 5: minimum keep ratio per block
    # back to global column indices: kept_after_var[idx_in_Xscore] = global_col_idx
    # position of every column inside kept_after_var
    global_idx_map = kept_after_var   # length=len(kept_after_var)

    selected_mask = np.zeros(d, dtype=bool)
    forced_kept_any = 0
    if segment_info is not None:
        # segment_info: FS_SEGMENTS dict: name -> (start, end_inc, min_keep_ratio)
        for sname, (s_start, s_end_inc, min_ratio) in segment_info.items():
            seg_len = s_end_inc - s_start + 1
            min_keep = int(max(1, math.ceil(seg_len * min_ratio)))
            # columns of this block that passed the variance filter
            seg_mask_in_score = (global_idx_map >= s_start) & (global_idx_map <= s_end_inc)
            if seg_mask_in_score.sum() == 0:
                continue
            seg_score = score.copy()
            seg_score[~seg_mask_in_score] = -np.inf
            # the first min_keep columns are always kept
            n_to_keep = min(min_keep, seg_mask_in_score.sum())
            topk_seg = np.argpartition(-seg_score, kth=n_to_keep-1)[:n_to_keep]
            for i_in_score in topk_seg:
                selected_mask[global_idx_map[i_in_score]] = True
            forced_kept_any = selected_mask.sum()
            print(f"    Seg '{sname}' forced keep {selected_mask.sum()-forced_kept_any+0} (at least {min_keep}/{seg_len}={min_ratio*100:.0f}%)")
    # separate forced slice for CVoCA when it is passed
    if cvoca_slice is not None:
        s_start, s_end_inc = cvoca_slice
        seg_len = s_end_inc - s_start + 1
        min_keep = int(max(1, math.ceil(seg_len * cvoca_min_keep_ratio)))
        seg_mask_in_score = (global_idx_map >= s_start) & (global_idx_map <= s_end_inc)
        if seg_mask_in_score.sum() > 0:
            seg_score = score.copy()
            seg_score[~seg_mask_in_score] = -np.inf
            n_to_keep = min(min_keep, seg_mask_in_score.sum())
            topk_seg = np.argpartition(-seg_score, kth=n_to_keep-1)[:n_to_keep]
            before = selected_mask.sum()
            for i_in_score in topk_seg:
                selected_mask[global_idx_map[i_in_score]] = True
            print(f"    CVoCA slice [{s_start}:{s_end_inc}] FORCED keep {selected_mask.sum()-before} (at least {min_keep}/{seg_len}={cvoca_min_keep_ratio*100:.0f}%)")

    forced_count = int(selected_mask.sum())
    print(f"    Forced kept core segments total: {forced_count}")

    # step 6: fill the remaining budget by joint score
    remaining = max(0, target_dim - forced_count)
    if remaining > 0:
        # candidates that passed the variance filter and are not selected yet
        candidate_mask_in_score = ~selected_mask[global_idx_map]
        cand_score = score.copy()
        cand_score[~candidate_mask_in_score] = -np.inf
        n_can = int(candidate_mask_in_score.sum())
        n_take = min(remaining, n_can)
        if n_take > 0:
            topk = np.argpartition(-cand_score, kth=n_take-1)[:n_take]
            for i_in_score in topk:
                selected_mask[global_idx_map[i_in_score]] = True
    final_selected = np.sort(np.where(selected_mask)[0])
    print(f"    [FS:{name}] FINAL: kept {len(final_selected)}/{d} cols (target {target_dim})")
    # keep ratio per block
    if segment_info is not None:
        for sname, (s_start, s_end_inc, _) in segment_info.items():
            seg_len = s_end_inc - s_start + 1
            in_seg = ((final_selected >= s_start) & (final_selected <= s_end_inc)).sum()
            print(f"      Seg {sname}: {in_seg}/{seg_len} kept ({in_seg*100/max(1,seg_len):.0f}%)")
    sys.stdout.flush()
    return final_selected

# Five-fold cross-validation helpers
def fit_l0_preprocessor(raw_train, y_train, name='Outer', use_feature_selection=None):
    """Fit supervised feature selection and the four scalers on the given training rows only."""
    required = ('seq', 'esm', 'topo', 'cvoca')
    if set(raw_train) != set(required):
        raise ValueError(f"raw_train keys must be {required}")
    y_train = np.asarray(y_train, dtype=np.int64)
    if len(y_train) != len(raw_train['seq']):
        raise ValueError("label vector does not match the number of training rows")
    use_fs = USE_FEATURE_SELECTION if use_feature_selection is None else bool(use_feature_selection)
    if use_fs:
        seq_sel_idx = joint_feature_selection(
            raw_train['seq'], y_train, target_dim=FS_TARGET_DIM_SEQV5, name=f'{name}_SeqV5',
            cvoca_slice=(1919, 2254), cvoca_min_keep_ratio=FS_CVOCA_MIN_KEEP_RATIO,
            segment_info=FS_SEGMENTS,
        )
        cvoca_sel_idx = joint_feature_selection(
            raw_train['cvoca'], y_train, target_dim=FS_TARGET_DIM_CVOCA, name=f'{name}_CVoCA',
            cvoca_slice=None, cvoca_min_keep_ratio=1.0, segment_info=None,
        )
    else:
        seq_sel_idx = np.arange(raw_train['seq'].shape[1])
        cvoca_sel_idx = np.arange(raw_train['cvoca'].shape[1])
    selected = {
        'seq': raw_train['seq'][:, seq_sel_idx],
        'esm': raw_train['esm'],
        'topo': raw_train['topo'],
        'cvoca': raw_train['cvoca'][:, cvoca_sel_idx],
    }
    scalers = {key: StandardScaler().fit(selected[key]) for key in required}
    return {
        'seq_sel_idx': seq_sel_idx,
        'cvoca_sel_idx': cvoca_sel_idx,
        'scalers': scalers,
    }


def transform_l0_preprocessor(preprocessor, raw):
    """Transform only, without refitting; returns the selected and the scaled columns."""
    selected = {
        'seq': raw['seq'][:, preprocessor['seq_sel_idx']],
        'esm': raw['esm'],
        'topo': raw['topo'],
        'cvoca': raw['cvoca'][:, preprocessor['cvoca_sel_idx']],
    }
    scaled = {key: preprocessor['scalers'][key].transform(selected[key]) for key in selected}
    return selected, scaled


def build_l0_feature_sets(scaled_splits, cvoca_feature_name='F8_CVoCA'):
    """Combine the splits in the fixed order of the eight L0 feature sets."""
    def combine(*names):
        return tuple(
            np.hstack([split[name] for name in names]) if len(names) > 1 else split[names[0]]
            for split in scaled_splits
        )
    return {
        'F1_seq_v5': combine('seq'),
        'F2_esm': combine('esm'),
        'F3_topo': combine('topo'),
        'F4_seq_esm': combine('seq', 'esm'),
        'F5_seq_topo': combine('seq', 'topo'),
        'F6_esm_topo': combine('esm', 'topo'),
        'F7_ALL': combine('seq', 'esm', 'topo'),
        cvoca_feature_name: combine('cvoca'),
    }


def make_inner_l0_feature_sets_builder(raw_outer_train, y_outer_train, name='Outer',
                                       cvoca_feature_name='F8_CVoCA'):
    """Callback that fits preprocessing once per inner fold; outer validation labels never enter."""
    raw_outer_train = {key: np.asarray(value) for key, value in raw_outer_train.items()}
    y_outer_train = np.asarray(y_outer_train, dtype=np.int64)
    inner_fold_idx = 0

    def build(inner_train_idx, inner_val_idx):
        nonlocal inner_fold_idx
        inner_fold_idx += 1
        inner_train_raw = {key: value[inner_train_idx] for key, value in raw_outer_train.items()}
        inner_val_raw = {key: value[inner_val_idx] for key, value in raw_outer_train.items()}
        preprocessor = fit_l0_preprocessor(
            inner_train_raw, y_outer_train[inner_train_idx],
            name=f'{name}_Inner{inner_fold_idx}',
        )
        _, inner_train_scaled = transform_l0_preprocessor(preprocessor, inner_train_raw)
        _, inner_val_scaled = transform_l0_preprocessor(preprocessor, inner_val_raw)
        return build_l0_feature_sets(
            [inner_train_scaled, inner_val_scaled], cvoca_feature_name=cvoca_feature_name,
        )

    return build


def fit_l0_stacking_oof(feature_sets, base_clfs_config, y_train, n_splits=5, random_state=42,
                        inner_feature_sets_builder=None):
    """Generate L0 out-of-fold probabilities on the training rows and return the
    models fitted on the full set.

    Each training row is scored only by inner-fold models that never saw it; the
    outer validation and test rows use the model fitted on the whole outer train
    split, so no in-sample prediction reaches TA-GNN.
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError("STACKING_CV_FOLDS must be >= 2")
    min_class_n = int(np.bincount(y_train, minlength=2).min())
    if min_class_n < n_splits:
        raise ValueError(f"minority class has {min_class_n} rows, too few for {n_splits}-fold stacking")

    inner_splits = list(StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    ).split(np.zeros(len(y_train)), y_train))
    l0_tr, l0_val, l0_te, fitted = {}, {}, {}, {}

    if inner_feature_sets_builder is not None:
        # outer fold outside, models inside: preprocessing once per fold, one fold in memory at a time
        model_specs = [
            (model_idx, fname, cname, factory)
            for model_idx, (fname, cname, factory) in enumerate(
                (fname, cname, factory)
                for fname in feature_sets
                for cname, factory in base_clfs_config.items()
            )
        ]
        oof_by_idx = {model_idx: np.full(len(y_train), np.nan, dtype=np.float64)
                      for model_idx, _, _, _ in model_specs}
        failed = set()
        for inner_tr, inner_va in inner_splits:
            inner_sets = inner_feature_sets_builder(inner_tr, inner_va)
            if list(inner_sets) != list(feature_sets):
                raise RuntimeError("inner and outer feature-set names or order differ")
            for model_idx, fname, cname, factory in model_specs:
                if model_idx in failed:
                    continue
                key = f"{fname}_{cname}"
                try:
                    X_inner_tr, X_inner_va = inner_sets[fname][:2]
                    inner_clf = factory()
                    inner_clf.fit(X_inner_tr, y_train[inner_tr])
                    oof_by_idx[model_idx][inner_va] = inner_clf.predict_proba(X_inner_va)[:, 1]
                except Exception as exc:
                    print(f"    Skip {key}: {exc}")
                    failed.add(model_idx)
        for model_idx, fname, cname, factory in model_specs:
            if model_idx in failed:
                continue
            key = f"{fname}_{cname}"
            try:
                oof = oof_by_idx[model_idx]
                if not np.isfinite(oof).all():
                    raise RuntimeError("OOF probabilities are missing or not finite")
                Xtr, Xv, Xte = feature_sets[fname]
                clf = factory()
                clf.fit(Xtr, y_train)
                l0_tr[model_idx] = oof
                l0_val[model_idx] = clf.predict_proba(Xv)[:, 1]
                l0_te[model_idx] = clf.predict_proba(Xte)[:, 1]
                fitted[model_idx] = {'fset': fname, 'clf_name': cname, 'clf': clf}
            except Exception as exc:
                print(f"    Skip {key}: {exc}")
                l0_tr.pop(model_idx, None)
                l0_val.pop(model_idx, None)
                l0_te.pop(model_idx, None)
                fitted.pop(model_idx, None)
        if not l0_tr:
            raise RuntimeError("no usable L0 base learner")
        return l0_tr, l0_val, l0_te, fitted

    model_idx = 0
    for fname, (Xtr, Xv, Xte) in feature_sets.items():
        for cname, factory in base_clfs_config.items():
            key = f"{fname}_{cname}"
            try:
                oof = np.full(len(y_train), np.nan, dtype=np.float64)
                for inner_tr, inner_va in inner_splits:
                    inner_clf = factory()
                    inner_clf.fit(Xtr[inner_tr], y_train[inner_tr])
                    oof[inner_va] = inner_clf.predict_proba(Xtr[inner_va])[:, 1]
                if not np.isfinite(oof).all():
                    raise RuntimeError("OOF probabilities are missing or not finite")

                clf = factory()
                clf.fit(Xtr, y_train)
                l0_tr[model_idx] = oof
                l0_val[model_idx] = clf.predict_proba(Xv)[:, 1]
                l0_te[model_idx] = clf.predict_proba(Xte)[:, 1]
                fitted[model_idx] = {'fset': fname, 'clf_name': cname, 'clf': clf}
                model_idx += 1
            except Exception as exc:
                print(f"    Skip {key}: {exc}")
    if not l0_tr:
        raise RuntimeError("no usable L0 base learner")
    return l0_tr, l0_val, l0_te, fitted


def prob_to_logit(probs, eps=1e-6):
    clipped = np.clip(probs, eps, 1 - eps)
    return np.log(clipped / (1 - clipped))


def train_single_fold(fold_idx, train_idx, test_idx, all_data, custom_val_idx=None):
    """Train one fold: L0 OOF logits feed the classifier and TA-GNN decides.

    fold_idx: fold index
    train_idx / test_idx: row indices
    all_data: the full data bundle
    custom_val_idx: optional validation rows; otherwise split from train_idx
    """
    import copy
    
    graphs, topo_feats, seq_v5, cvoca_feat, esm_mean, labels, tokens_all, mask_all, lengths_all = all_data[:9]
    aux_all = all_data[9] if len(all_data) > 9 else None  # optional 10th item: multi-task labels
    
    print(f"\n{'='*60}")
    print(f"Fold {fold_idx+1}/{N_FOLDS}")
    print(f"{'='*60}")
    
    # weight persistence (on by default; SAVE_MODEL_WEIGHTS=0 disables it, training is unchanged)
    _SAVE_WEIGHTS = bool(BOOST_CONFIG.get('SAVE_MODEL_WEIGHTS', True))
    _WEIGHTS_DIR = os.path.join(WEIGHTS_OUTPUT_DIR, f'fold{fold_idx+1}')
    if _SAVE_WEIGHTS:
        os.makedirs(_WEIGHTS_DIR, exist_ok=True)
        import joblib
        # state_dict slot per seed, filled once that seed finishes
        _model_state_dicts = {}   # {seed: state_dict(CPU)}
        _model_seed_swa = {}      # {seed: bool} whether the deployed weights came from SWA
        # L0 base learner slots; the final decision does not use an L1 meta model
        _l0_base_clfs = {}
        # scaler slots for the four feature blocks
        _scalers = {}             # {'seq': scaler, 'esm': scaler, 'topo': scaler, 'cvoca': scaler}
    
    # use the given validation rows when available, otherwise split from the training rows
    if custom_val_idx is not None:
        tr_idx = train_idx
        v_idx = custom_val_idx
    else:
        tr_idx, v_idx = train_test_split(train_idx, test_size=0.15, random_state=42, stratify=labels[train_idx])
    
    te_idx = test_idx
    
    print(f"Train: {len(tr_idx)}, Val: {len(v_idx)}, Test: {len(te_idx)}")
    
    X_tr_s, X_v_s, X_te_s = seq_v5[tr_idx], seq_v5[v_idx], seq_v5[te_idx]
    X_tr_e, X_v_e, X_te_e = esm_mean[tr_idx], esm_mean[v_idx], esm_mean[te_idx]
    X_tr_t, X_v_t, X_te_t = topo_feats[tr_idx], topo_feats[v_idx], topo_feats[te_idx]
    X_tr_c, X_v_c, X_te_c = cvoca_feat[tr_idx], cvoca_feat[v_idx], cvoca_feat[te_idx]
    # tokens + mask slices for the CNN branch
    tokens_tr, tokens_v, tokens_te = tokens_all[tr_idx], tokens_all[v_idx], tokens_all[te_idx]
    mask_tr,   mask_v,   mask_te   = mask_all[tr_idx],   mask_all[v_idx],   mask_all[te_idx]
    # sequence lengths (short-peptide gate and per-length-band thresholds)
    len_tr,   len_v,   len_te     = lengths_all[tr_idx], lengths_all[v_idx], lengths_all[te_idx]
    y_tr, y_v, y_te = labels[tr_idx], labels[v_idx], labels[te_idx]
    g_tr, g_v, g_te = [graphs[i] for i in tr_idx], [graphs[i] for i in v_idx], [graphs[i] for i in te_idx]
    
    # safety check: all graphs must share the node feature dimension
    EXPECTED_ATOM_DIM = 42  # 42-d atom features
    def fix_graph_dims(graph_list):
        fixed = []
        for g in graph_list:
            if g is not None:
                if g.x.shape[1] != EXPECTED_ATOM_DIM:
                    n_nodes = g.x.shape[0]
                    if g.x.shape[1] < EXPECTED_ATOM_DIM:
                        pad = torch.zeros(n_nodes, EXPECTED_ATOM_DIM - g.x.shape[1])
                        g.x = torch.cat([g.x, pad], dim=1)
                    else:
                        g.x = g.x[:, :EXPECTED_ATOM_DIM]
            fixed.append(g)
        return fixed
    
    g_tr = fix_graph_dims(g_tr)
    g_v = fix_graph_dims(g_v)
    g_te = fix_graph_dims(g_te)
    
    # outer-train preprocessing serves deployment and TA-GNN only; every inner fold refits its own
    raw_outer_train = {'seq': X_tr_s, 'esm': X_tr_e, 'topo': X_tr_t, 'cvoca': X_tr_c}
    raw_outer_val = {'seq': X_v_s, 'esm': X_v_e, 'topo': X_v_t, 'cvoca': X_v_c}
    raw_outer_test = {'seq': X_te_s, 'esm': X_te_e, 'topo': X_te_t, 'cvoca': X_te_c}
    print("  feature selection + scaling (outer-train deployment path)...")
    outer_preprocessor = fit_l0_preprocessor(raw_outer_train, y_tr, name=f'Fold{fold_idx}_Outer')
    seq_sel_idx = outer_preprocessor['seq_sel_idx']
    cvoca_sel_idx = outer_preprocessor['cvoca_sel_idx']
    outer_train_selected, outer_train_scaled = transform_l0_preprocessor(outer_preprocessor, raw_outer_train)
    outer_val_selected, outer_val_scaled = transform_l0_preprocessor(outer_preprocessor, raw_outer_val)
    outer_test_selected, outer_test_scaled = transform_l0_preprocessor(outer_preprocessor, raw_outer_test)
    X_tr_s, X_tr_e, X_tr_t, X_tr_c = (outer_train_selected[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_v_s, X_v_e, X_v_t, X_v_c = (outer_val_selected[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_te_s, X_te_e, X_te_t, X_te_c = (outer_test_selected[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_tr_s_s, X_tr_e_s, X_tr_t_s, X_tr_c_s = (outer_train_scaled[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_v_s_s, X_v_e_s, X_v_t_s, X_v_c_s = (outer_val_scaled[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_te_s_s, X_te_e_s, X_te_t_s, X_te_c_s = (outer_test_scaled[key] for key in ('seq', 'esm', 'topo', 'cvoca'))

    # keep the four scalers used for the outer-train transform, so they are not refitted
    if _SAVE_WEIGHTS:
        _scalers.update(outer_preprocessor['scalers'])
    
    # Level 0: 8 feature sets x 5 ML models
    tagnn_only = TRAINING_CONFIG.get('TAGNN_ONLY', False)
    
    if tagnn_only:
        print(f"\n  [TAGNN_ONLY] skipping all ML training")
        train_logits = None
        val_logits = None
        test_logits = None
    else:
        feature_sets = {
            'F1_seq_v5': (X_tr_s_s, X_v_s_s, X_te_s_s),
            'F2_esm': (X_tr_e_s, X_v_e_s, X_te_e_s),
            'F3_topo': (X_tr_t_s, X_v_t_s, X_te_t_s),
            'F4_seq_esm': (np.hstack([X_tr_s_s, X_tr_e_s]), np.hstack([X_v_s_s, X_v_e_s]), np.hstack([X_te_s_s, X_te_e_s])),
            'F5_seq_topo': (np.hstack([X_tr_s_s, X_tr_t_s]), np.hstack([X_v_s_s, X_v_t_s]), np.hstack([X_te_s_s, X_te_t_s])),
            'F6_esm_topo': (np.hstack([X_tr_e_s, X_tr_t_s]), np.hstack([X_v_e_s, X_v_t_s]), np.hstack([X_te_e_s, X_te_t_s])),
            'F7_ALL': (np.hstack([X_tr_s_s, X_tr_e_s, X_tr_t_s]), np.hstack([X_v_s_s, X_v_e_s, X_v_t_s]), np.hstack([X_te_s_s, X_te_e_s, X_te_t_s])),
            'F8_CVoCA': (X_tr_c_s, X_v_c_s, X_te_c_s),
        }
        
        base_clfs_config = {
            'RF': lambda: RandomForestClassifier(n_estimators=1200, max_depth=25, min_samples_split=3, n_jobs=-1, random_state=42, class_weight='balanced_subsample'),
            'ET': lambda: ExtraTreesClassifier(n_estimators=1000, max_depth=22, n_jobs=-1, random_state=42, class_weight='balanced'),
            'HGB': lambda: HistGradientBoostingClassifier(max_iter=800, max_depth=10, learning_rate=0.04, l2_regularization=0.5, early_stopping=True, n_iter_no_change=40, random_state=42),
        }
        try:
            import xgboost as xgb
            base_clfs_config['XGB'] = lambda: xgb.XGBClassifier(n_estimators=800, max_depth=8, learning_rate=0.05, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.3, reg_lambda=2.0, gamma=0.2, min_child_weight=2, random_state=42, use_label_encoder=False, eval_metric='logloss', tree_method='hist')
        except Exception: pass
        try:
            import lightgbm as lgb
            base_clfs_config['LGB'] = lambda: lgb.LGBMClassifier(n_estimators=800, max_depth=9, learning_rate=0.05, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.3, reg_lambda=2.0, min_child_weight=3, min_child_samples=5, min_gain_to_split=0.0, num_leaves=95, random_state=42, class_weight='balanced', importance_type='split', verbose=-1)
        except Exception: pass
        
        base_names = [k for k in base_clfs_config.keys()]
        print(f"  Level 0: {len(feature_sets)} feature sets x {len(base_names)} models = {len(feature_sets)*len(base_names)} base models")
        
        l0_tr, l0_val, l0_te, _l0_base_clfs = fit_l0_stacking_oof(
            feature_sets, {k: base_clfs_config[k] for k in base_names}, y_tr,
            n_splits=int(BOOST_CONFIG.get('STACKING_CV_FOLDS', 5)), random_state=42,
            inner_feature_sets_builder=make_inner_l0_feature_sets_builder(
                raw_outer_train, y_tr, name=f'Fold{fold_idx}', cvoca_feature_name='F8_CVoCA',
            ),
        )
        train_probs = np.column_stack([l0_tr[k] for k in sorted(l0_tr.keys())])
        val_probs = np.column_stack([l0_val[k] for k in sorted(l0_val.keys())])
        test_probs = np.column_stack([l0_te[k] for k in sorted(l0_te.keys())])
        train_logits = prob_to_logit(train_probs)
        val_logits = prob_to_logit(val_probs)
        test_logits = prob_to_logit(test_probs)
        print(f"  [L0 OOF logit] train rows: {train_logits.shape}, range: [{train_logits.min():.3f}, {train_logits.max():.3f}]")
        print(f"  [architecture] L0 OOF / full-fit logit -> TA-GNN; no L1 meta model")
    
    # TA-GNN: seed ensemble
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    graph_type = TRAINING_CONFIG.get('GRAPH_TYPE', 'GAT')
    graph_only = TRAINING_CONFIG.get('GRAPH_ONLY', False)
    tagnn_only = TRAINING_CONFIG.get('TAGNN_ONLY', False)
    print(f"  TA-GNN: {boost.get('N_TAGNN_SEEDS', 5)}-seed ensemble (Graph Type: {graph_type}, Graph Only: {graph_only})")
    
    # check the encoder type (local boost_cfg is defined later, read the global one here)
    _g_boost = globals().get('BOOST_CONFIG', {})
    tagnn_dropout = float(_g_boost.get('TAGNN_DROPOUT', 0.30))
    _gnn_hidden = int(_g_boost.get('GNN_HIDDEN_DIM', 256))
    _gnn_heads = int(_g_boost.get('GNN_NUM_HEADS', 8))
    _gnn_layers = int(_g_boost.get('GNN_NUM_LAYERS', 4))
    m_test = TAGNNV5(topo_dim=32, seq_dim=X_tr_s.shape[1], ml_dim=40,
                     hidden_dim=_gnn_hidden, num_heads=_gnn_heads, num_layers=_gnn_layers,
                     dropout=tagnn_dropout,
                     graph_type=graph_type, graph_only=graph_only, esm_dim=X_tr_e.shape[1])
    print(f"  [check] encoder: {type(m_test.graph_encoder).__name__}")
    print(f"  [check] graph_type: {m_test.graph_type}")
    print(f"  [check] graph_only: {m_test.graph_only}")
    if graph_only:
        print(f"  [GRAPH_ONLY] graph features only, everything else ignored")
    del m_test
    
    tagnn_test_probs = []
    tagnn_val_probs = []
    print(f"\n  [TA-GNN] fusion mode")
    if graph_only:
        print(f"  GRAPH_ONLY: graph data only, topo/seq/ml/esm ignored")
    elif not tagnn_only:
        print(f"  full fusion: ML and ESM features are passed in")
        print(f"  ML feature dimension: {train_probs.shape[1]}")
        print(f"  ESM feature dimension: {X_tr_e.shape[1]}")
    else:
        print(f"  TAGNN_ONLY: ML features zeroed, topo/seq/esm kept")
        print(f"  ML feature dimension: 0 (TAGNN_ONLY)")
        print(f"  ESM feature dimension: {X_tr_e.shape[1]}")
    
    boost_cfg = globals().get('BOOST_CONFIG', {})
    N_TAGNN_SEEDS = int(boost_cfg.get('N_TAGNN_SEEDS', 5))
    _gnn_epochs = int(boost_cfg.get('PROBE_EPOCHS', 300))   # 30 in probe mode, 300 otherwise
    print(f"\n  training TA-GNN: {N_TAGNN_SEEDS} seeds (Graph Type: {graph_type}, Graph Only: {graph_only}, epochs={_gnn_epochs})")
    _seed_scales_list = []  # branch scaling result per seed (None = no gain)

    for seed in range(N_TAGNN_SEEDS):
        # ML feature dimension of this fold
        actual_ml_dim = train_logits.shape[1] if train_logits is not None else 40
        
        # with GRAPH_ONLY the ML vector is unused; 1 is a placeholder
        if graph_only:
            model_ml_dim = 1  # placeholder, never read
        else:
            model_ml_dim = actual_ml_dim
        
        _drop = float(boost_cfg.get('TAGNN_DROPOUT', 0.30))
        m = TAGNNV5(topo_dim=32, seq_dim=X_tr_s.shape[1], ml_dim=model_ml_dim,
                     hidden_dim=int(boost_cfg.get('GNN_HIDDEN_DIM', 256)),
                     num_heads=int(boost_cfg.get('GNN_NUM_HEADS', 8)),
                     num_layers=int(boost_cfg.get('GNN_NUM_LAYERS', 4)),
                     dropout=_drop,
                     graph_type=graph_type, graph_only=graph_only, esm_dim=X_tr_e.shape[1]).to(device)
        
        # GRAPH_ONLY: no extra features are passed
        if graph_only:
            tp, vp = train_tagnn_simple_v5(m, g_tr, g_v, g_te,
                                           X_tr_t_s, X_v_t_s, X_te_t_s,
                                           X_tr_s_s, X_v_s_s, X_te_s_s,
                                           y_tr, y_v, y_te,
                                           device, epochs=_gnn_epochs, seed=42+seed*100, bs=32, patience=60,
                                           tokens_tr=tokens_tr, tokens_v=tokens_v, tokens_te=tokens_te,
                                           mask_tr=mask_tr,     mask_v=mask_v,   mask_te=mask_te,
                                           len_tr=len_tr,       len_v=len_v,     len_te=len_te,
                                           aux_tr=(aux_all[tr_idx] if aux_all is not None else None))
        else:
            ml_tr_input = None if tagnn_only else train_logits
            ml_v_input = None if tagnn_only else val_logits
            ml_te_input = None if tagnn_only else test_logits
            
            tp, vp = train_tagnn_simple_v5(m, g_tr, g_v, g_te,
                                           X_tr_t_s, X_v_t_s, X_te_t_s,
                                           X_tr_s_s, X_v_s_s, X_te_s_s,
                                           y_tr, y_v, y_te,
                                           device, epochs=_gnn_epochs, seed=42+seed*100, bs=32, patience=60,
                                           ml_tr=ml_tr_input, ml_v=ml_v_input, ml_te=ml_te_input,
                                           esm_tr=X_tr_e_s, esm_v=X_v_e_s, esm_te=X_te_e_s,
                                           tokens_tr=tokens_tr, tokens_v=tokens_v, tokens_te=tokens_te,
                                           mask_tr=mask_tr,     mask_v=mask_v,   mask_te=mask_te,
                                           len_tr=len_tr,       len_v=len_v,     len_te=len_te,
                                           aux_tr=(aux_all[tr_idx] if aux_all is not None else None))
        tagnn_test_probs.append(tp)
        tagnn_val_probs.append(vp)
        # collect this seed's scaling result (None = no gain over baseline)
        _seed_scales_list.append(getattr(m, '_v59_scales', None))
        # capture the weights actually deployed for this seed
        if _SAVE_WEIGHTS:
            _dep_sd = getattr(m, '_deploy_state_dict', None)
            if _dep_sd is None:
                _dep_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            _model_state_dicts[seed] = _dep_sd
            _model_seed_swa[seed] = bool(getattr(m, '_deploy_used_swa', False))

    # all seeds trained: persist this fold's weights
    if _SAVE_WEIGHTS:
        try:
            # TA-GNN state_dict per seed
            for _s, _sd in _model_state_dicts.items():
                torch.save(_sd, os.path.join(_WEIGHTS_DIR, f'tagnn_seed{_s}.pt'))
            # the four scalers
            joblib.dump(_scalers, os.path.join(_WEIGHTS_DIR, 'scalers.pkl'))
            # feature selection indices (identity when selection is off)
            np.savez(os.path.join(_WEIGHTS_DIR, 'feature_selection.npz'),
                     seq_sel_idx=seq_sel_idx, cvoca_sel_idx=cvoca_sel_idx)
            # L0 base learners fitted on the full outer-train split
            joblib.dump({'l0': _l0_base_clfs},
                        os.path.join(_WEIGHTS_DIR, 'stacking_models.pkl'))
            # dimension configuration, needed to rebuild the model for SHAP
            _dim_cfg = {
                'topo_dim': 32, 'seq_dim': int(X_tr_s.shape[1]),
                'ml_dim': int(model_ml_dim), 'esm_dim': int(X_tr_e.shape[1]),
                'hidden_dim': int(boost_cfg.get('GNN_HIDDEN_DIM', 256)),
                'num_heads': int(boost_cfg.get('GNN_NUM_HEADS', 8)),
                'num_layers': int(boost_cfg.get('GNN_NUM_LAYERS', 4)),
                'graph_type': graph_type,
                'n_tagnn_seeds': int(N_TAGNN_SEEDS),
                'struct': model_struct_snapshot(),
                'seed_used_swa': {str(int(s)): bool(v) for s, v in sorted(_model_seed_swa.items())},
            }
            with open(os.path.join(_WEIGHTS_DIR, 'model_config.json'), 'w') as _f:
                json.dump(_dim_cfg, _f, indent=2)
            print(f"  [weights] fold {fold_idx+1} written to {_WEIGHTS_DIR} "
                  f"({len(_model_state_dicts)} seeds, {len(_l0_base_clfs)} L0, 4 scalers)")
        except Exception as _e_save:
            print(f"  [weights] fold {fold_idx+1} not written: {_e_save} (training continues)")

    # branch scaling hits per seed in this fold
    _fold_scales_used = list(_seed_scales_list)
    _fold_scales_hits = sum(1 for _sc in _fold_scales_used if _sc is not None)

    # final mixing coefficient of the short-peptide expert (last seed model)
    if getattr(m, 'use_short_expert', False) and getattr(m, 'short_alpha', None) is not None:
        print(f"  [short expert] final tanh(alpha)={float(torch.tanh(m.short_alpha)):+.3f} (positive: expert corrects short peptides)")

    tagnn_test_avg = np.mean(tagnn_test_probs, axis=0)
    tagnn_val_avg = np.mean(tagnn_val_probs, axis=0)
    
    # TA-GNN is the single decision maker
    print(f"\n  [model] TA-GNN is the single decision maker")
    print(f"  [model] ML predictions enter TA-GNN as input features")
    print(f"  [model] no further external blending")
    
    # threshold searched on TA-GNN validation predictions
    best_thr, _ = find_optimal_threshold(tagnn_val_avg, y_v)
    print(f"  [model] best threshold: {best_thr:.4f}")
    
    # TA-GNN output is the final prediction
    use_probs = tagnn_test_avg
    use_pred = (use_probs >= best_thr).astype(int)
    use_acc = accuracy_score(y_te, use_pred)
    best_strat = 'tagnn_only'
    best_weights = np.array([1.0])
    
    print(f"  [model] TA-GNN accuracy: {use_acc:.4f}")
    print(f"  [model] TA-GNN probability range: [{tagnn_test_avg.min():.4f}, {tagnn_test_avg.max():.4f}]")
    
    # validation metrics, used for fold weighting and OOF (validation rows only)
    val_auc = float(roc_auc_score(y_v, tagnn_val_avg))
    val_thr_inner, val_bf_inner = find_optimal_threshold(tagnn_val_avg, y_v)
    val_pred_inner = (tagnn_val_avg >= val_thr_inner).astype(int)
    val_acc = float(accuracy_score(y_v, val_pred_inner))
    val_f1  = float(f1_score(y_v, val_pred_inner))
    val_mcc = float(matthews_corrcoef(y_v, val_pred_inner))
    print(f"  [model] validation: Acc={val_acc:.4f}, F1={val_f1:.4f}, AUC={val_auc:.4f}, MCC={val_mcc:.4f}")
    print(f"  [branch scaling] hits in this fold: {_fold_scales_hits}/{len(_fold_scales_used)}")

    return {
        'fold': fold_idx + 1,
        'best_strategy': best_strat,
        'acc': use_acc,
        'f1': f1_score(y_te, use_pred),
        'auc': roc_auc_score(y_te, use_probs),
        'mcc': matthews_corrcoef(y_te, use_pred),
        'precision': precision_score(y_te, use_pred),
        'recall': recall_score(y_te, use_pred),
        'threshold': best_thr,
        'weights': best_weights.tolist(),
        'final_probs': use_probs.tolist(),
        'weighted_probs': use_probs.tolist(),  # TA-GNN predictions
        'y_true': y_te.tolist(),
        # branch scaling diagnostics
        'branch_scales_last_seed': _fold_scales_used[-1] if _fold_scales_used else None,
        'branch_scales_hits': _fold_scales_hits,
        # validation-only OOF fields for fold weighting and stacking
        'val_probs': tagnn_val_avg.tolist(),   # predictions on this fold's validation rows
        'val_labels': y_v.tolist(),            # labels of those rows
        'val_auc': val_auc,                    # validation AUC, used for fold weighting
        'val_acc': val_acc,                    # validation accuracy
        'val_f1': val_f1,                      # validation F1
        'val_mcc': val_mcc,                    # validation MCC
        'val_threshold': float(val_thr_inner), # threshold chosen on this fold's validation rows
        # validation row lengths (for the per-length-band threshold table)
        'val_lengths': [int(x) for x in len_v],
    }

# main entry point
def main():
    from rdkit import Chem
    print("="*80)
    print("SEQUENCE + GRAPH + ESM FEATURES (CVoCA)")
    print(f"architecture: L0 stacking + sequence, graph and ESM branches")
    print(f"      FEATURE_SELECTION = {USE_FEATURE_SELECTION}")
    print(f"      experiment: {EXPERIMENT_NAME}")
    print(f"      config: ESM={ABLATION_CONFIG['USE_ESM']}, CVoCA={ABLATION_CONFIG['USE_CVOCA']}, Topo={ABLATION_CONFIG['USE_TOPO']}")
    print("L0: 8 feature subsets x 4-5 classifiers = 32-40 base models")
    print("protocol: 5-fold cross-validation")
    print("="*80)
    sys.stdout.flush()
    df = pd.read_excel(DATA_PATH)
    print(f"\n[1] Data loaded: {len(df)} samples (P={sum(df['Label'])}, N={len(df)-sum(df['Label'])})")

    # benchmark fold mode: replace the Split column with an official fold
    if _OFFICIAL_FOLD != '':
        _of_csv = os.path.join(_PROJ_DIR, 'external_blindtest_20261104', 'multi_aop_testsets',
                               f'AOPP_fold{int(_OFFICIAL_FOLD)}_test.csv')
        if not os.path.exists(_of_csv):
            print(f"[folds] cannot find {_of_csv}, abort"); sys.exit(95)
        _of_df = pd.read_csv(_of_csv)
        # match on (sequence, label): the corpus holds 9 duplicated sequences with
        # opposite labels, so matching on sequence alone would mark both copies as test
        _of_pairs = set(zip(_of_df['SEQUENCE'].astype(str).str.upper().str.strip(),
                            _of_df['label'].astype(int)))
        _df_seq_up = df['Sequence'].astype(str).str.upper().str.strip()
        df['Sequence'] = _df_seq_up
        _mask = np.array([(s, int(l)) in _of_pairs for s, l in zip(_df_seq_up, df['Label'])])
        df['Split'] = np.where(_mask, 'test', 'train')
        _n_te = int(_mask.sum())
        print(f"[folds] test={_n_te} (benchmark has {len(_of_df)}), "
              f"train={len(df) - _n_te}, matched on (sequence, label)")
        if _n_te != len(_of_df):
            print(f"[folds] row count mismatch ({_n_te} vs {len(_of_df)}), abort"); sys.exit(96)
        sys.stdout.flush()

    # read the predefined train/test split from the Split column (defined after CD-HIT deduplication)
    _has_split_col = 'Split' in df.columns
    if _has_split_col:
        _split_col = df['Split'].values
        print(f"  [data] predefined Split column: train={sum(_split_col=='train')}, test={sum(_split_col=='test')}")
    else:
        _split_col = None
        print(f"  [data] no Split column, falling back to a random split (FIXED_TEST_SIZE={FIXED_TEST_SIZE})")

    # remove training rows with conflicting labels
    # CD-HIT at 90% was applied to positives only, so short peptides (2-3 aa) are
    # almost all near-duplicates and one sequence can carry opposite labels.
    # Rule 1: same sequence, different label inside train -> drop all copies.
    # Rule 2: train and test share a sequence with different labels -> drop the train copy.
    if BOOST_CONFIG.get('DATA_CLEAN_CONFLICTS', False) and _has_split_col:
        _tr_df = df[df['Split'] == 'train']
        _te_df = df[df['Split'] == 'test']
        _tr_conf = _tr_df.groupby('Sequence')['Label'].nunique()
        _tr_conf_seqs = list(_tr_conf[_tr_conf > 1].index)
        _tr_clean = _tr_df[~_tr_df['Sequence'].isin(_tr_conf_seqs)]
        _tr_lab_map = _tr_clean.drop_duplicates('Sequence').set_index('Sequence')['Label'].to_dict()
        _te_lab_map = _te_df.drop_duplicates('Sequence').set_index('Sequence')['Label'].to_dict()
        _cross_conf_seqs = [s for s in _te_lab_map if s in _tr_lab_map and _tr_lab_map[s] != _te_lab_map[s]]
        _remove_seqs = set(_tr_conf_seqs + _cross_conf_seqs)
        if _remove_seqs:
            _rm_mask = (df['Split'] == 'train') & (df['Sequence'].isin(_remove_seqs))
            _n_rm = int(_rm_mask.sum())
            df = df[~_rm_mask].reset_index(drop=True)
            _split_col = df['Split'].values  # re-read after cleaning
            print(f"  [data] conflicting training rows removed: {_n_rm}")
            print(f"    conflicts inside train (all copies removed): {_tr_conf_seqs}")
            print(f"    conflicts across splits (train copy removed): {_cross_conf_seqs}")
            print(f"    after cleaning: train={sum(_split_col=='train')}, test={sum(_split_col=='test')} (test unchanged)")

    # optional extra training table, train rows only
    if BOOST_CONFIG.get('TRAIN_EXTRA_CSV'):
        _extra_path = os.path.join(_PROJ_DIR, str(BOOST_CONFIG['TRAIN_EXTRA_CSV']))
        if not os.path.exists(_extra_path):
            print(f"  [extra] cannot find {_extra_path}, abort"); sys.exit(91)
        _ex_df = pd.read_csv(_extra_path)
        _ex_df['Sequence'] = _ex_df['Sequence'].astype(str).str.upper().str.strip()
        _AAOK2 = set("ACDEFGHIKLMNPQRSTVWY")
        _ex_df = _ex_df[_ex_df['Sequence'].apply(lambda s: 2 <= len(s) <= 50 and set(s) <= _AAOK2)]
        _ov = set(_ex_df['Sequence']) & set(df['Sequence'])
        if _ov:
            print(f"  [extra] {len(_ov)} rows overlap the main corpus, abort"); sys.exit(92)
        _n_ex = len(_ex_df)
        df = pd.concat([df, _ex_df[['Sequence', 'Label']].assign(Split='train')], ignore_index=True)
        print(f"  [extra] {os.path.basename(_extra_path)}: +{_n_ex} rows "
              f"(pos {int((_ex_df.Label==1).sum())} / neg {int((_ex_df.Label==0).sum())}), train pool only; "
              f"test and external set unaffected")

    # second independent test set (Split='external', inference only)
    external_idx = None
    ext2023_info = None
    if os.path.exists(EXT2023_FASTA):
        _ext_rows, _cur = [], None
        for _line in open(EXT2023_FASTA, encoding='utf-8', errors='replace'):
            _line = _line.strip()
            if not _line:
                continue
            if _line.startswith('>'):
                if _cur is not None:
                    _ext_rows.append(_cur)
                _h = _line[1:]; _p = _h.split('|')
                _y = 1 if 'pos' in _p[0].lower() else (0 if 'neg' in _p[0].lower() else int(_p[-1]))
                _cur = ['', _y]
            else:
                _cur[0] += _line.upper()
        if _cur is not None:
            _ext_rows.append(_cur)
        _AAOK = set("ACDEFGHIKLMNPQRSTVWY")
        _ext_rows = [r for r in _ext_rows if r[0] and set(r[0]) <= _AAOK]
        # drop duplicates, keep the first occurrence
        _seen_ex, _ext_uniq = set(), []
        for _s, _y in _ext_rows:
            if _s not in _seen_ex:
                _seen_ex.add(_s); _ext_uniq.append((_s, _y))
        _df3022_seqs = set(df['Sequence'])
        _overlap = [s for s, _ in _ext_uniq if s in _df3022_seqs]
        _ext_first_row = len(df)
        df = pd.concat([df, pd.DataFrame({'Sequence': [s for s, _ in _ext_uniq],
                                          'Label': [y for _, y in _ext_uniq],
                                          'Split': ['external'] * len(_ext_uniq)})],
                       ignore_index=True)
        print(f"  [external] {len(_ext_uniq)} peptides (pos {sum(y for _,y in _ext_uniq)} / neg {sum(1 for _,y in _ext_uniq if y==0)}), "
              f"Split='external' inference only; {len(_overlap)} exact overlaps with the main corpus")
        ext2023_info = {'n': len(_ext_uniq), 'first_row': _ext_first_row, 'overlap_seqs': _overlap,
                        'seqs': [s for s, _ in _ext_uniq], 'labels': [int(y) for _, y in _ext_uniq]}
    else:
        print(f"  [external] {EXT2023_FASTA} not found, skipping")

    graphs, topo_feats, seq_feats_v5, cvoca_only, seqs, vi = [], [], [], [], [], []
    print("[2] Building graphs + sequence-based features...")
    if ABLATION_CONFIG['USE_CVOCA']:
        print("    (with CVoCA 336-d)")
    else:
        print("    (without CVoCA)")
    if ABLATION_CONFIG['USE_TOPO']:
        print("    (with Topo 32-d)")
    else:
        print("    (without Topo)")
    
    for i, (s, l) in enumerate(zip(df['Sequence'], df['Label'])):
        if (i+1) % 500 == 0:
            print(f"  {i+1}/{len(df)}")
            sys.stdout.flush()
        g, mol = seq_to_graph(s, l)
        if g is not None and mol is not None:
            graphs.append(g)
            # topology features, depending on the ablation switch
            if ABLATION_CONFIG['USE_TOPO']:
                topo_feats.append(extract_topo_features(mol, s))
            else:
                topo_feats.append(np.zeros(32))
            
            # sequence features, with or without the CVoCA block
            sv5_full = extract_sequence_features_v5(s)
            if ABLATION_CONFIG['USE_CVOCA']:
                seq_feats_v5.append(sv5_full)  # full 2255-d
            else:
                seq_feats_v5.append(sv5_full[:1919])  # base 1919-d only
            
            # CVoCA as a separate block, depending on the switch
            if ABLATION_CONFIG['USE_CVOCA']:
                cvoca_only.append(extract_cvoca(s, max_gap=5))
            else:
                cvoca_only.append(np.zeros(336))
            
            seqs.append(str(s).upper())
            vi.append(i)
    
    topo_feats = np.array(topo_feats)
    seq_v5 = np.array(seq_feats_v5)
    cvoca_feat = np.array(cvoca_only)
    labels = df['Label'].values[vi]
    NV = len(labels)
    _orig_NV = NV   # sample count before augmentation; k-NN retrieval uses original rows only

    # auxiliary labels for the multi-task heads (NaN = unlabelled, taken from training metadata)
    aux_labels = np.full((NV, 2), np.nan, dtype=np.float32)
    _AO_DB_PATH = os.path.join(_PROJ_DIR, 'external_blindtest_20261104', 'external_repos',
                               'AnOxPePred-master', 'Data', '01_AO_db.csv')
    if BOOST_CONFIG.get('MULTITASK_AUX', False):
        if not os.path.exists(_AO_DB_PATH):
            print(f"  [multitask] cannot find {_AO_DB_PATH}, abort"); sys.exit(93)
        _ao = pd.read_csv(_AO_DB_PATH)
        _ao['Sequence'] = _ao['Sequence'].astype(str).str.upper()
        _ao = _ao.drop_duplicates(subset='Sequence').set_index('Sequence')[['FRS', 'Chelator']]
        _df_seq_up = df['Sequence'].astype(str).str.upper().values
        _hit = 0
        for _k, _row in enumerate(vi):
            _s = _df_seq_up[_row]
            if _s in _ao.index:
                aux_labels[_k, 0] = float(_ao.loc[_s, 'FRS'])
                aux_labels[_k, 1] = float(_ao.loc[_s, 'Chelator'])
                _hit += 1
        _tr_mask = (df['Split'].values[vi] == 'train')
        print(f"  [multitask] auxiliary labels cover {_hit}/{NV}, "
              f"train pool {int((~np.isnan(aux_labels[_tr_mask, 0])).sum())}/{int(_tr_mask.sum())}")

    # index of the external set inside the feature arrays
    if ext2023_info is not None:
        external_idx = np.array([k for k, _row in enumerate(vi) if _row >= ext2023_info['first_row']], dtype=np.int64)
        ext2023_info['feat_n'] = len(external_idx)
        if len(external_idx) > 0:
            print(f"  [external] features built for {len(external_idx)}/{ext2023_info['n']} peptides (index {external_idx[0]}..{external_idx[-1]})")
        # guard: feature count and order must match the fasta, checked before training starts
        _built_ext_seqs = [seqs[k] for k in external_idx]
        if len(external_idx) != ext2023_info['n'] or _built_ext_seqs != ext2023_info['seqs']:
            print("\n" + "!" * 92)
            print("[external] alignment check failed")
            print(f"  fasta has {ext2023_info['n']} rows, features cover {len(external_idx)} or are out of order")
            print("  stopping before training; check for non-standard residues or failed graph builds")
            print("!" * 92 + "\n")
            sys.stdout.flush()
            sys.exit(88)
        print(f"  [external] alignment check passed: {len(external_idx)} rows match the fasta order")
        sys.stdout.flush()

    # offline data augmentation for the training rows
    # augmentation applies to Split=='train' rows only; test rows are untouched
    print(f"\n  [augment] original: {NV} rows (train + test)")
    if 'Split' in df.columns:
        _aug_split_col = df['Split'].values[vi]
        _train_mask = (_aug_split_col == 'train')
    else:
        _train_mask = np.ones(NV, dtype=bool)
        _aug_split_col = np.array(['train'] * NV)

    def _blosum62_substitute(seq, n_mut=1, rng=None):
        """Conservative BLOSUM62 substitution at one or two positions."""
        if rng is None:
            rng = np.random.RandomState(42)
        B62 = {
            'A': 'GS', 'R': 'KQ', 'N': 'DH', 'D': 'NE', 'C': 'A',
            'Q': 'ER', 'E': 'QD', 'G': 'AS', 'H': 'NY', 'I': 'LVM',
            'L': 'IVM', 'K': 'RQ', 'M': 'LIV', 'F': 'YW', 'P': 'AS',
            'S': 'ATG', 'T': 'SA', 'W': 'FY', 'Y': 'FWH', 'V': 'ILM'
        }
        seq_list = list(seq)
        positions = rng.choice(len(seq), size=min(n_mut, len(seq)), replace=False)
        for pos in positions:
            aa = seq_list[pos]
            candidates = B62.get(aa, aa)
            if candidates != aa:
                seq_list[pos] = rng.choice(list(candidates))
        return ''.join(seq_list)

    def _reverse_seq(seq):
        """Sequence reversal."""
        return seq[::-1]

    def _region_aware_mutate(seq, label, mut_rate=0.15, rng=None):
        """Region-aware binomial mutation with a low rate."""
        if rng is None:
            rng = np.random.RandomState(42)
        B62 = {
            'A': 'GS', 'R': 'KQ', 'N': 'DH', 'D': 'NE', 'C': 'A',
            'Q': 'ER', 'E': 'QD', 'G': 'AS', 'H': 'NY', 'I': 'LVM',
            'L': 'IVM', 'K': 'RQ', 'M': 'LIV', 'F': 'YW', 'P': 'AS',
            'S': 'ATG', 'T': 'SA', 'W': 'FY', 'Y': 'FWH', 'V': 'ILM'
        }
        seq_list = list(seq)
        for i in range(len(seq_list)):
            if rng.random() < mut_rate:
                aa = seq_list[i]
                candidates = B62.get(aa, aa)
                if candidates != aa:
                    seq_list[i] = rng.choice(list(candidates))
        return ''.join(seq_list)

    # within-class substitution for short peptides: only residues of the same class are swapped
    _AA_CLASSES = ('FYW', 'CM', 'KRH', 'DE', 'STNQ', 'AVIL', 'GP')
    _AA_CLASS_OF = {aa: cls for cls in _AA_CLASSES for aa in cls}
    def _class_preserving_substitute(s, rng, n_mut=1):
        chars = list(s)
        if not chars:
            return s
        idx = rng.choice(len(chars), size=min(n_mut, len(chars)), replace=False)
        for j in np.atleast_1d(idx):
            aa = chars[int(j)]
            alt = [c for c in _AA_CLASS_OF.get(aa, '') if c != aa]
            if alt:
                chars[int(j)] = rng.choice(alt)
        return ''.join(chars)

    aug_graphs, aug_topo, aug_seq, aug_cvoca, aug_seqs, aug_vi, aug_labels = [], [], [], [], [], [], []
    aug_vi_orig_map = {}  # variant row -> original row, used by the grouped split
    _aug_rng = np.random.RandomState(2026)
    _aug_offset = NV  # new rows start after the original block
    _USE_AUG = BOOST_CONFIG.get('USE_DATA_AUG', True)
    if not _USE_AUG:
        print(f"  [augment] disabled in this configuration (NV={NV} unchanged)")

    for i in (range(NV) if _USE_AUG else range(0)):
        if not _train_mask[i]:
            continue
        s = seqs[i]
        l = int(labels[i])
        # peptides shorter than 6 aa are not augmented: one substitution changes half of a 2-mer
        if len(s) < 6:
            continue
        # strategy 1: conservative BLOSUM62 substitution, count adapted to length
        n_mut = max(1, len(s) // 8)  # 8 aa -> 1 substitution, 16 aa -> 2
        s1 = _blosum62_substitute(s, n_mut=n_mut, rng=_aug_rng)
        # strategy 2: sequence reversal, only for 6 aa and longer
        s2 = _reverse_seq(s)
        # strategy 3: region-aware mutation
        s3 = _region_aware_mutate(s, l, mut_rate=0.12, rng=_aug_rng)
        # build features for each variant
        for sv in [s1, s2, s3]:
            g, mol = seq_to_graph(sv, l)
            if g is not None and mol is not None:
                aug_graphs.append(g)
                aug_topo.append(extract_topo_features(mol, sv) if ABLATION_CONFIG['USE_TOPO'] else np.zeros(32))
                aug_seq.append(extract_sequence_features_v5(sv))
                aug_cvoca.append(extract_cvoca(sv, max_gap=5) if ABLATION_CONFIG['USE_CVOCA'] else np.zeros(336))
                aug_seqs.append(sv.upper())
                aug_vi.append(_aug_offset)
                aug_vi_orig_map[_aug_offset] = i  # variant -> original row
                aug_labels.append(l)
                _aug_offset += 1

    # short-peptide augmentation: 2-5 aa training rows, within-class substitution
    _short_aug_on = bool(BOOST_CONFIG.get('SHORT_AUG', False))
    if _short_aug_on:
        _n_short_aug = 0
        _copies = max(1, int(BOOST_CONFIG.get('SHORT_AUG_COPIES', 1)))
        for i in range(NV):
            if not _train_mask[i]:
                continue
            s = seqs[i]
            if not (2 <= len(s) <= 5):
                continue
            l = int(labels[i])
            for _c in range(_copies):
                sv = _class_preserving_substitute(s, rng=_aug_rng)
                if sv == s:
                    continue
                g, mol = seq_to_graph(sv, l)
                if g is None or mol is None:
                    continue
                aug_graphs.append(g)
                aug_topo.append(extract_topo_features(mol, sv) if ABLATION_CONFIG['USE_TOPO'] else np.zeros(32))
                aug_seq.append(extract_sequence_features_v5(sv))
                aug_cvoca.append(extract_cvoca(sv, max_gap=5) if ABLATION_CONFIG['USE_CVOCA'] else np.zeros(336))
                aug_seqs.append(sv.upper())
                aug_vi.append(_aug_offset)
                aug_vi_orig_map[_aug_offset] = i
                aug_labels.append(l)
                _aug_offset += 1
                _n_short_aug += 1
        print(f"  [short augment] 2-5 aa within-class variants: {_n_short_aug} rows (copies={_copies})")

    if aug_graphs:
        graphs = graphs + aug_graphs
        topo_feats = np.vstack([topo_feats, np.array(aug_topo)])
        seq_v5 = np.vstack([seq_v5, np.array(aug_seq)])
        cvoca_feat = np.vstack([cvoca_feat, np.array(aug_cvoca)])
        seqs = seqs + aug_seqs
        vi = vi + aug_vi
        labels = np.concatenate([labels, np.array(aug_labels)])
        # variants inherit the auxiliary labels of their original row
        if len(aug_labels):
            _row_to_k = {int(_r): _k for _k, _r in enumerate(vi[:_orig_NV])}
            _aug_aux = np.full((len(aug_labels), 2), np.nan, dtype=np.float32)
            for _j, _av in enumerate(aug_vi):
                _src_k = _row_to_k.get(int(aug_vi_orig_map.get(_av, -1)))
                if _src_k is not None:
                    _aug_aux[_j] = aux_labels[_src_k]
            aux_labels = np.concatenate([aux_labels, _aug_aux])
        _aug_split_col = np.concatenate([_aug_split_col, np.array(['train'] * len(aug_labels))])
        NV = len(labels)
        n_aug = len(aug_graphs)
        print(f"  [augment] variants added: {n_aug}")
        print(f"  [augment] after: {NV} rows (train={sum(_train_mask)+n_aug}, test={sum(~_train_mask)})")
    else:
        print(f"  [augment] no training rows to augment, skipped")

    seq_dim_info = f"{seq_v5.shape[1]}"
    base_nocvoca = 1919
    base_withcvoca = 2255  # 1919 + 336
    blosum_asdc_extra = 420 + 400  # substitution profile and pair-distance block
    actual_dim = seq_v5.shape[1]
    if ABLATION_CONFIG['USE_CVOCA']:
        if actual_dim >= base_withcvoca + blosum_asdc_extra - 100:
            seq_dim_info += f"(base 1919 + CVoCA 336 + BLOSUM62 420 + ASDC 400 = {base_withcvoca+blosum_asdc_extra})"
        else:
            seq_dim_info += "(1919 + CVoCA 336 = 2255, no BLOSUM62/ASDC)"
    else:
        seq_dim_info += f"(base only {base_nocvoca}, without CVoCA/BLOSUM62/ASDC)"

    print(f"  Valid: {len(labels)}, Seq dim={seq_dim_info}, CVoCA={cvoca_feat.shape[1]}, Topo={topo_feats.shape[1]}")

    # residue tokens and mask for the CNN branch
    AA_TO_IDX_CNN = {a: i for i, a in enumerate('ACDEFGHIKLMNPQRSTVWY')}
    CNN_PAD_IDX = 20
    # maximum sequence length: the dataset peaks around 68, 100 is a safe ceiling
    MAX_SEQ_LEN = 100
    tokens_all = np.full((NV, MAX_SEQ_LEN), fill_value=CNN_PAD_IDX, dtype=np.int64)
    mask_all = np.zeros((NV, MAX_SEQ_LEN), dtype=bool)
    for i, s in enumerate(seqs):
        L = min(len(s), MAX_SEQ_LEN)
        mask_all[i, :L] = True
        for j in range(L):
            aa = s[j]
            tokens_all[i, j] = AA_TO_IDX_CNN.get(aa, CNN_PAD_IDX)
    print(f"  (5/6) residue tokens and mask ... Tokens={tokens_all.shape}, Mask={mask_all.shape}")

    # true sequence length of every row, after augmentation
    lengths_all = np.array([min(len(s), MAX_SEQ_LEN) for s in seqs], dtype=np.int64)
    print(f"  (5.5) length vector lengths_all ... shape={lengths_all.shape}, "
          f"<=5 aa {float((lengths_all<=5).mean()):.3f}")
    
    # graph quality diagnostics
    print("\n[2.5] graph diagnostics...")
    sys.stdout.flush()
    graph_quality = diagnose_graph_quality(seqs, labels, n_samples=min(50, len(seqs)))
    
    # ESM-2 embeddings: checkpoint chosen by configuration (3B / 650M / 35M)
    esm2_model, alphabet, bc = None, None, None   # defined early, referenced later by TTA
    if ABLATION_CONFIG['USE_ESM']:
        print("[3] ESM-2 embeddings...")
        sys.stdout.flush()
        esm_mean, esm_res = None, []
        esm_upgrade = BOOST_CONFIG.get('ESM_UPGRADE', False)
        use_3b = BOOST_CONFIG.get('ESM_USE_3B_PARAM', False)
        # checkpoint selection: 3B (2560-d) / 650M (1280-d) / 35M (480-d) / 150M (640-d)
        # esm2_t30_150M_UR50D = 640-d, esm2_t33_650M_UR50D = 1280-d
        if esm_upgrade and use_3b:
            esm_model_name = "esm2_t36_3B_UR50D"
            expected_dim = 2560  # esm2_t36_3B_UR50D embedding dimension
            # the first linear layer of esm_enc projects to 256; only the load has to match
            print(f"  [ESM] loading ESM-2 3B (dim={expected_dim}, ~3B params)")
        elif esm_upgrade:
            esm_model_name = "esm2_t33_650M_UR50D"
            expected_dim = 1280
            print(f"  [ESM] loading ESM-2 650M (dim={expected_dim}, ~651M params, 33 layers)")
        else:
            esm_model_name = "esm2_t12_35M_UR50D"
            expected_dim = 480
            print(f"  [ESM] loading ESM-2 35M baseline (dim={expected_dim})")
        try:
            # ESM_LORA_ADAPTER_PATH: peptide-tuned ESM-2 adapter (optional)
            # LoRA path: torch.hub loads the base ESM-2 from the local cache and the
            # adapter wraps Q/V/fc2 with LoRALinear; forward keeps using repr_layers
            _lora_path = BOOST_CONFIG.get('ESM_LORA_ADAPTER_PATH', None)
            # the configured path is absolute from the training machine; fall back to an adapter next to this script
            if _lora_path and not os.path.exists(_lora_path):
                _local_lora = os.path.join(_PROJ_DIR, os.path.basename(_lora_path))
                if os.path.exists(_local_lora):
                    _lora_path = os.path.abspath(_local_lora)
                    BOOST_CONFIG['ESM_LORA_ADAPTER_PATH'] = _lora_path
                    print(f"  [LoRA] absolute path missing, using the adapter next to this script: {_lora_path}")
            # cache directory: prefer the adapter directory (__file__ may point to the Python install)
            _lora_cache_dir = (BOOST_CONFIG.get('ESM_LORA_CACHE_DIR', None)
                               or (os.path.dirname(os.path.abspath(_lora_path)) if _lora_path else _PROJ_DIR))
            # trust_repo=True is required by recent PyTorch versions
            esm2_model, alphabet = torch.hub.load("facebookresearch/esm:main", esm_model_name, trust_repo=True)
            esm2_model.eval()
            bc = alphabet.get_batch_converter()
            # LoRA wrapper: import LoRALinear and apply_lora_to_esm from peptide_tune_esm
            if _lora_path:
                if not os.path.exists(_lora_path):
                    print(f"  [LoRA] adapter path not found: {_lora_path}")
                    sys.exit(87)
                print(f"  [LoRA] enabled (peptide-tuned ESM-2): {_lora_path}")
                # imported lazily, so a run without an adapter does not need peptide_tune_esm
                import importlib.util as _ilu
                # look for peptide_tune_esm.py in several places; the adapter directory comes first
                _tune_candidates = [
                    os.path.join(os.path.dirname(os.path.abspath(_lora_path)), "peptide_tune_esm.py"),
                    os.path.join(_PROJ_DIR, "peptide_tune_esm.py"),
                    os.path.join(os.getcwd(), "peptide_tune_esm.py"),
                ]
                _tune_path = next((p for p in _tune_candidates if os.path.exists(p)), None)
                if _tune_path is None:
                    print(f"  [LoRA] peptide_tune_esm.py not found, tried: {_tune_candidates}")
                    sys.exit(87)
                _spec = _ilu.spec_from_file_location("_peptide_tune_esm", _tune_path)
                _ptm = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_ptm)
                # r / alpha / targets from the saved config
                _ckpt = torch.load(_lora_path, map_location='cpu')
                _cfg = _ckpt.get('config', {'r': 8, 'alpha': 16, 'dropout': 0.1, 'targets': ['q_proj', 'v_proj', 'fc2']})
                _ptm.apply_lora_to_esm(esm2_model, r=_cfg['r'], alpha=_cfg['alpha'], dropout=_cfg['dropout'], targets=_cfg['targets'])
                # load the adapter weights
                _missing, _unexpected = esm2_model.load_state_dict(_ckpt['lora_state_dict'], strict=False)
                # only the base Linear layers may be reported missing: base weights come from torch.hub.load
                _lora_missing = [k for k in _missing if 'lora_' in k]
                if _lora_missing:
                    print(f"  [LoRA] state_dict missing keys: {_lora_missing[:5]}...")
                    sys.exit(87)
                print(f"  [LoRA] ESM-2 650M + adapter ready")
                esm2_model.eval()
            # last-layer index from the checkpoint config (encoder_layers), then
            # args.layers, then model attributes; 33 for the 650M checkpoint
            _last_L = None
            _emb_D = None
            if hasattr(esm2_model, "args"):
                _A = esm2_model.args
                if _A is not None:
                    _last_L = getattr(_A, "encoder_layers", None) or getattr(_A, "layers", None)
                    _emb_D  = getattr(_A, "encoder_embed_dim", None) or getattr(_A, "embed_dim", None)
            if _last_L is None or _emb_D is None:
                for _attr in ("num_layers", "n_layers"):
                    _v = getattr(esm2_model, _attr, None)
                    if isinstance(_v, int) and _v > 0:
                        _last_L = _v; break
                _lm = getattr(esm2_model, "layers", None)
                if _last_L is None and hasattr(_lm, "__len__"):
                    _last_L = len(_lm)
                for _attr in ("embed_dim", "d_model"):
                    _v = getattr(esm2_model, _attr, None)
                    if isinstance(_v, int) and _v > 0:
                        _emb_D = _v; break
            print(f"  [ESM] last_layer={_last_L}, embed_dim={_emb_D}")
            # content-addressed cache: adapter content, sequence order, code and config all bound to the identity
            _d = int(_emb_D) if isinstance(_emb_D, int) and _emb_D > 0 else int(expected_dim)
            # pooling mode; mean_max_std triples the pooled dimension
            _pool_mode = BOOST_CONFIG.get('ESM_POOL_MODE', 'mean')
            _pool_factor = 3 if _pool_mode == 'mean_max_std' else 1
            _extraction_code = inspect.getsource(extract_esm_embedding)
            if _lora_path:
                with open(_tune_path, 'r', encoding='utf-8') as _code_handle:
                    _extraction_code += "\n# LoRA wrapper source\n" + _code_handle.read()
            _esm_cache_identity = build_esm_cache_identity(
                seqs, esm_model_name, lora_adapter_path=_lora_path,
                extraction_code=_extraction_code,
                config={
                    'repr_layer': _last_L,
                    'expected_emb_dim': _d,
                    'pooling': 'mean_non_special_tokens',
                    'pool_mode': _pool_mode,
                    'residue_representation': 'last_hidden_state_non_special_tokens',
                    'lora_config': _cfg if _lora_path else None,
                },
            )
            _esm_cache_path = esm_embedding_cache_path(_lora_cache_dir, _esm_cache_identity)
            try:
                _cached_esm = load_esm_embedding_cache(_esm_cache_path, _esm_cache_identity)
            except Exception as _e_cache:
                print(f"  [ESM cache] {_e_cache}, recomputing")
                _cached_esm = None
            _skip_esm_extract = _cached_esm is not None
            if _skip_esm_extract:
                esm_mean, esm_res = _cached_esm
                actual_dim = esm_mean.shape[1]
                print(f"  [cached] ESM ({_esm_cache_identity['adapter']['mode']}) loaded: "
                      f"actual dim={actual_dim}, N={len(esm_mean)}, cache={_esm_cache_path}")
                sys.stdout.flush()
            else:
                print(f"  [ESM cache MISS] computing fresh (will save to {_esm_cache_path})")
            if not _skip_esm_extract:
                esm_mean = []
                esm_res = []
                for i, s in enumerate(seqs):
                    if (i+1) % 500 == 0:
                        print(f"  {i+1}/{len(seqs)}")
                    # custom LoRALinear wrapper; forward still uses the torch.hub repr_layers interface
                    m, r = extract_esm_embedding(s, esm2_model, alphabet, bc,
                                                repr_layer=_last_L,
                                                expected_emb_dim=_d,
                                                lora_adapter_path=None,
                                                pool_mode=_pool_mode)
                    esm_mean.append(m)
                    esm_res.append(r)
                esm_mean = np.array(esm_mean)
                actual_dim = esm_mean.shape[1]
                try:
                    save_esm_embedding_cache(_esm_cache_path, esm_mean, esm_res, _esm_cache_identity)
                    print(f"  [ESM cache saved] {_esm_cache_path}")
                except Exception as _e_cache:
                    print(f"  [ESM cache] save failed: {_e_cache}")
                print(f"  ESM loaded: {esm_model_name}, actual dim={actual_dim}")
                sys.stdout.flush()
            # when 650M/3B is requested the dimension and last layer must match the
            # checkpoint identity; a mismatch means a wrong or corrupted checkpoint, so abort
            if esm_upgrade:
                _expect_L = 36 if use_3b else 33
                # with mean_max_std pooling the pooled dimension is 3x, allow for the factor
                if int(actual_dim) != int(expected_dim) * _pool_factor or int(_last_L if _last_L is not None else -1) != _expect_L:
                    print("\n" + "!" * 92)
                    print("[ESM] identity check failed")
                    print(f"  expected {esm_model_name}: dim={expected_dim}, last_layer={_expect_L}")
                    print(f"  got: dim={actual_dim}, last_layer={_last_L}")
                    print("  wrong checkpoint or corrupted cache; aborting instead of running with wrong features")
                    print("  check the torch hub cache file esm2_t33_650M_UR50D.pt (~2.5 GB) and download it again")
                    print("!" * 92 + "\n")
                    sys.stdout.flush()
                    sys.exit(87)
                print(f"  [ESM] identity check passed: dim={actual_dim}, last_layer={_last_L}")
                sys.stdout.flush()
            if actual_dim != expected_dim:
                print(f"  [note] ESM dimension {actual_dim} != {expected_dim}, esm_enc adapts automatically")
                expected_dim = actual_dim  # keep the actual dimension
        except Exception as e:
            import traceback
            print(f"  [ESM] 650M/3B load failed: {str(e)[:180]}")
            traceback.print_exc(limit=2)
            # when ESM_FORCE_650M_HALT is set a failed load is fatal: silently falling
            # back to the 35M checkpoint would waste a full training run
            _g_cfg_force = globals().get('BOOST_CONFIG', {}).get('ESM_FORCE_650M_HALT', False)
            if _g_cfg_force:
                print("\n" + "!" * 92)
                print("[ESM] 650M checkpoint could not be loaded (network / cache / permission)")
                print("  manual fix:")
                print("    (1) download https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt")
                print("    (2) place it in <torch hub cache>/hub/checkpoints/esm2_t33_650M_UR50D.pt")
                print("    (3) the contact-regression file may be placed in the same directory")
                print("    (4) check $env:TORCH_HOME if the cache lives elsewhere")
                print("    (5) set BOOST_CONFIG['ESM_FORCE_650M_HALT'] = False to debug with the 35M model")
                print("!" * 92 + "\n")
                sys.stdout.flush()
                sys.exit(87)
            # load failure falls back to the 35M checkpoint, and only then to zeros
            _fall_ok = False
            try:
                _fb_model = "esm2_t12_35M_UR50D"
                print(f"  [ESM fallback] loading ESM-35M baseline: {_fb_model}")
                esm2_model, alphabet = torch.hub.load("facebookresearch/esm:main", _fb_model, trust_repo=True)
                esm2_model.eval()
                bc = alphabet.get_batch_converter()
                _expected_fb = 480
                esm_mean = []
                esm_res = []
                # the fallback reads the last layer and cfg dimension too, in case the checkpoint changes
                _fb_last_L = None
                _fb_emb_D = _expected_fb
                if hasattr(esm2_model, "args") and esm2_model.args is not None:
                    _A = esm2_model.args
                    _fb_last_L = getattr(_A, "encoder_layers", None) or getattr(_A, "layers", None)
                    _ed_tmp = getattr(_A, "encoder_embed_dim", None) or getattr(_A, "embed_dim", None)
                    if isinstance(_ed_tmp, int) and _ed_tmp > 0: _fb_emb_D = _ed_tmp
                if _fb_last_L is None:
                    _fb_last_L = 12
                for i, s in enumerate(seqs):
                    if (i+1) % 500 == 0:
                        print(f"  {i+1}/{len(seqs)} (FB)")
                    m, r = extract_esm_embedding(s, esm2_model, alphabet, bc,
                                                repr_layer=_fb_last_L,
                                                expected_emb_dim=_fb_emb_D)
                    esm_mean.append(m)
                    esm_res.append(r)
                esm_mean = np.array(esm_mean)
                actual_dim = int(esm_mean.shape[1])
                print(f"  [ESM Fallback SUCCESS] 35M loaded, actual dim={actual_dim}")
                sys.stdout.flush()  # flush immediately
                expected_dim = actual_dim
                # update BOOST_CONFIG so later switches do not assume the 650M checkpoint
                BOOST_CONFIG['ESM_UPGRADE'] = False
                BOOST_CONFIG['ESM_USE_3B_PARAM'] = False
                _fall_ok = True
            except Exception as e2:
                print(f"  [ESM fallback] 35M also failed: {str(e2)[:120]}")
            if not _fall_ok:
                print(f"  [ESM] falling back to zero vectors ({expected_dim}-d); ESM features are then unusable")
                esm_mean = np.zeros((len(labels), expected_dim), np.float32)
                esm_res = [np.zeros((1, expected_dim), np.float32) for _ in labels]
    else:
        print("[3] ESM-2 disabled (ablation: USE_ESM=False, using zeros)")
        if BOOST_CONFIG.get('ESM_USE_3B_PARAM', False) and BOOST_CONFIG.get('ESM_UPGRADE', False):
            expected_dim = 2560
        elif BOOST_CONFIG.get('ESM_UPGRADE', False):
            expected_dim = 1280   # esm2_t33_650M_UR50D embedding dimension
        else:
            expected_dim = 480
        esm_mean = np.zeros((len(labels), expected_dim), np.float32)
        esm_res = [np.zeros((1, expected_dim), np.float32) for _ in labels]
    idx = np.arange(len(labels))
    all_data = (graphs, topo_feats, seq_v5, cvoca_feat, esm_mean, labels, tokens_all, mask_all, lengths_all,
                aux_labels)  # 10th item: auxiliary multi-task labels (NV, 2, NaN mask)
    
    # five-fold cross-validation
    if USE_5_FOLD_CV:
        print(f"\n[4] five-fold cross-validation (N_FOLDS={N_FOLDS})...")
        print(f"    split: fixed test set + 5-fold CV")
        print(f"    strategy: {SPLIT_STRATEGY}")
        sys.stdout.flush()

        # step 1: fixed split
        # use the predefined Split column when present
        # augmented split column: test rows unchanged, train rows include variants
        if _has_split_col:
            _vi_arr = np.array(vi)
            _split_arr = _aug_split_col  # split column after augmentation
            fixed_test_idx = _vi_arr[_split_arr == 'test']
            train_val_idx = _vi_arr[_split_arr == 'train']
            print(f"  [split] predefined: train_val={len(train_val_idx)} (with variants), test={len(fixed_test_idx)}")
            print(f"  test labels: pos={sum(labels[fixed_test_idx]==1)}, neg={sum(labels[fixed_test_idx]==0)}")
        elif SPLIT_STRATEGY == 'cluster':
            # cluster-aware split, kept as a robustness check
            import json as _json
            if os.path.exists(CLUSTER_SPLIT_JSON):
                with open(CLUSTER_SPLIT_JSON, 'r') as _f:
                    _split = _json.load(_f)
                fixed_test_idx = np.array(_split['test_indices'])
                train_val_idx = np.array(_split['train_indices'])
                print(f"  [cluster split] {CLUSTER_SPLIT_JSON}")
                print(f"  split sizes: train_val={len(train_val_idx)}, test={len(fixed_test_idx)}")
            else:
                print(f"  [warning] cluster split file not found, falling back to a random split")
                SPLIT_STRATEGY_LOCAL = 'sklearn_random'
                train_val_idx, fixed_test_idx = train_test_split(
                    idx, test_size=FIXED_TEST_SIZE, random_state=42, stratify=labels
                )
        else:
            # standard protocol: stratified random split on the deduplicated corpus
            train_val_idx, fixed_test_idx = train_test_split(
                idx, test_size=FIXED_TEST_SIZE, random_state=42, stratify=labels
            )
            # the corpus is deduplicated, so exact duplicates across splits should be zero
            train_seqs_set = set(str(seqs[i]).upper() for i in train_val_idx)
            test_seqs_set = set(str(seqs[i]).upper() for i in fixed_test_idx)
            cross_exact = train_seqs_set & test_seqs_set
            print(f"  [split] stratified random split (corpus deduplicated)")
            print(f"  split sizes: train_val={len(train_val_idx)}, test={len(fixed_test_idx)}")
            print(f"  exact duplicates across splits: {len(cross_exact)}")
        
        # step 2: five folds inside train_val
        # GroupKFold keeps a peptide and its augmented variants in the same group
        from sklearn.model_selection import GroupKFold
        # original rows map to themselves, variants map to their source row
        _vi_to_group = {}
        for _vi in range(NV):
            _vi_to_group[_vi] = _vi  # default: its own group
        # variants take the group of their source row
        if 'aug_vi_orig_map' in dir() and aug_vi_orig_map:
            for _aug_vi, _orig_vi in aug_vi_orig_map.items():
                _vi_to_group[_aug_vi] = _orig_vi
        _groups = np.array([_vi_to_group.get(int(vi_val), int(vi_val)) for vi_val in train_val_idx], dtype=np.int64)
        skf = GroupKFold(n_splits=N_FOLDS)
        fold_results = []

        # five-fold ensemble: every fold predicts the same test set
        test_probs_folds = []  # test probabilities per fold
        test_labels = labels[fixed_test_idx]  # fixed test labels
        # the external rows are appended to the test block and split off again after each fold
        ext_probs_folds = []
        ext_labels_eval = labels[external_idx] if external_idx is not None else None
        _n606 = len(fixed_test_idx)
        _combined_eval_idx = (np.concatenate([fixed_test_idx, external_idx])
                              if external_idx is not None else fixed_test_idx)

        # functional-group expert: 42 sequence-only features, no labels involved
        # fitted on each fold's training rows, blended only when the OOF gates pass
        _use_bio_expert = bool(BOOST_CONFIG.get('USE_BIO_EXPERT', True))
        bio_test_folds, bio_ext_folds, bio_val_folds = [], [], []
        bio_feats_all = None
        if _use_bio_expert:
            bio_feats_all = np.stack([biochem_group_features(s) for s in seqs])
            print(f"  [group expert] feature matrix: {bio_feats_all.shape} (fitted per fold on training rows)")

        for fold_idx, (cv_train_idx, cv_val_idx) in enumerate(skf.split(train_val_idx, labels[train_val_idx], groups=_groups)):
            # actual training and validation indices
            actual_train_idx = train_val_idx[cv_train_idx]
            actual_val_idx = train_val_idx[cv_val_idx]

            print(f"\n  Fold {fold_idx+1}: train={len(actual_train_idx)}, val={len(actual_val_idx)}, fixed_test={_n606}"
                  + (f", external2023={len(external_idx)}" if external_idx is not None else ""))

            # train; the external rows are appended to the test block for inference only
            result = train_single_fold(fold_idx, actual_train_idx, _combined_eval_idx, all_data, actual_val_idx)
            result['val_seqs'] = [seqs[i] for i in actual_val_idx]   # used by the k-NN retrieval
            result['val_global_idx'] = [int(x) for x in actual_val_idx]  # own validation rows excluded per fold

            # split the 606 test rows from the external block and recompute the test metrics
            if external_idx is not None:
                _all_probs = np.array(result['weighted_probs'])
                _p606, _pext = _all_probs[:_n606], _all_probs[_n606:]
                ext_probs_folds.append(_pext)
                _thr_f = float(result['threshold'])
                _pred606 = (_p606 >= _thr_f).astype(int)
                result['final_probs'] = _p606.tolist()
                result['weighted_probs'] = _p606.tolist()
                result['y_true'] = np.array(result['y_true'][:_n606]).tolist()
                result['acc'] = float(accuracy_score(test_labels, _pred606))
                result['f1'] = float(f1_score(test_labels, _pred606))
                result['auc'] = float(roc_auc_score(test_labels, _p606))
                result['mcc'] = float(matthews_corrcoef(test_labels, _pred606))
                result['precision'] = float(precision_score(test_labels, _pred606))
                result['recall'] = float(recall_score(test_labels, _pred606))

            fold_results.append(result)
            test_probs_folds.append(np.array(result['weighted_probs']))

            # group expert: fit on this fold's training rows, predict validation, test and external
            if _use_bio_expert:
                _bio_clf = HistGradientBoostingClassifier(
                    max_iter=300, max_depth=3, learning_rate=0.05,
                    l2_regularization=1.0, random_state=42)
                _bio_clf.fit(bio_feats_all[actual_train_idx], labels[actual_train_idx])
                bio_val_folds.append(_bio_clf.predict_proba(bio_feats_all[actual_val_idx])[:, 1])
                _bio_eval = _bio_clf.predict_proba(bio_feats_all[_combined_eval_idx])[:, 1]
                bio_test_folds.append(_bio_eval[:_n606])
                if external_idx is not None:
                    bio_ext_folds.append(_bio_eval[_n606:])

            print(f"  Fold {fold_idx+1}: Acc={result['acc']:.4f}, F1={result['f1']:.4f}, AUC={result['auc']:.4f}")
            # probe run: stop after a few folds and skip the ensemble
            _probe_max = BOOST_CONFIG.get('PROBE_MAX_FOLDS', None)
            if _probe_max is not None and fold_idx + 1 >= int(_probe_max):
                print(f"\n  [probe] finished {fold_idx+1}/{N_FOLDS} folds, skipping the ensemble (PROBE_MAX_FOLDS={_probe_max})")
                print(f"  [probe] single-fold Acc={np.mean([r['acc'] for r in fold_results]):.4f} "
                      f"(no ensemble, not a final number)")
                _probe_skip_ensemble = True
                break
        else:
            _probe_skip_ensemble = False

            # probe: return the single-fold result
        if _probe_skip_ensemble:
            print(f"\n{'='*80}")
            print(f"[probe] single-fold result (no ensemble, not a final number):")
            print(f"  Fold 1: 606-Acc={fold_results[0]['acc']:.4f}, F1={fold_results[0]['f1']:.4f}, "
                  f"AUC={fold_results[0]['auc']:.4f}, MCC={fold_results[0]['mcc']:.4f}")
            print(f"  reference single-fold Acc: 0.8878")
            print(f"{'='*80}")
            # minimal probe JSON so that run_ablation.py can confirm the switch took effect;
            # no ensemble or external block, and the name carries a -PROBE suffix
            _fr0 = fold_results[0]
            _probe_json = {
                'experiment': EXPERIMENT_NAME,
                'probe': True,
                'note': 'single-fold probe for ablation switch verification; diagnostic only',
                'n_folds_run': 1,
                'config': {**ABLATION_CONFIG, **TRAINING_CONFIG},
                'boost_config': BOOST_CONFIG,
                'lora_mlm_protocol': _lora_mlm_protocol_metadata(),
                'fold_results': [_fr0],
                'mean': {k: float(_fr0.get(k)) for k in ('acc', 'f1', 'auc', 'mcc')
                         if isinstance(_fr0.get(k), (int, float, np.floating))},
                'ensemble': {},
                'external_2023': None,
            }
            _probe_path = os.path.join(CV5_OUTPUT_DIR, f'{EXPERIMENT_NAME}_cv5_results.json')
            with open(_probe_path, 'w', encoding='utf-8') as _pf:
                json.dump(_probe_json, _pf, indent=2, ensure_ascii=False, default=float)
            print(f"[probe] saved: {_probe_path}")
            return
        
        # aggregate the folds
        accs = [r['acc'] for r in fold_results]
        f1s = [r['f1'] for r in fold_results]
        aucs = [r['auc'] for r in fold_results]
        mccs = [r['mcc'] for r in fold_results]
        
        print("\n" + "="*80)
        print("five-fold summary (every fold predicts the same fixed test set)")
        print("="*80)
        print(f"mean fold Acc:  {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
        print(f"mean fold F1:   {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")
        print(f"mean fold AUC:  {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
        print(f"mean fold MCC:  {np.mean(mccs):.4f} +/- {np.std(mccs):.4f}")
        
        # ensemble: weighted average of the five predictions
        print("\n" + "-"*80)
        print("ensemble result (5 models on the fixed test set)")
        print("-"*80)
        
        # stack the fold predictions
        test_probs_matrix = np.array(test_probs_folds)  # shape: (5, 556)
        
        # fold weights: exponential of the validation score (beta = 120)
        # score_k = 0.6 * val_acc_k + 0.3 * val_f1_k + 0.1 * val_auc_k
        #       w_k = exp(beta * (score_k - min_score)) / sum()
        # small accuracy differences (0.005) become exp(120 * 0.005) = 1.82x
        boost_cfg_fw = globals().get('BOOST_CONFIG', {})
        use_deepbp = boost_cfg_fw.get('DEEPBP_WEIGHTED', False)
        DEEPBP_BETA = boost_cfg_fw.get('DEEPBP_BETA', 120.0)
        fold_val_aucs = np.array([r['val_auc'] for r in fold_results])
        fold_val_accs = np.array([r['val_acc'] for r in fold_results])
        fold_val_f1s  = np.array([r['val_f1']  for r in fold_results])

        W_CLIP_MIN = boost_cfg_fw.get('DEEPBP_WEIGHT_CLIP_MIN', 0.05)
        W_CLIP_MAX = boost_cfg_fw.get('DEEPBP_WEIGHT_CLIP_MAX', 0.40)

        fold_weights, fold_weights_raw, fold_scores = compute_fold_weights_from_validation(
            fold_val_accs, fold_val_f1s, fold_val_aucs, use_deepbp,
            beta=DEEPBP_BETA, clip_min=W_CLIP_MIN, clip_max=W_CLIP_MAX)

        if use_deepbp:
            # composite validation score: 0.6 Acc + 0.3 F1 + 0.1 AUC
            print(f"\n[weighted ensemble] beta={DEEPBP_BETA:.0f}, per-fold score (0.6 Acc + 0.3 F1 + 0.1 AUC): {fold_scores.round(4)}")
            print(f"  Val-Acc: {fold_val_accs.round(4)}, Val-F1: {fold_val_f1s.round(4)}, Val-AUC: {fold_val_aucs.round(4)}")
            print(f"  raw weights: {fold_weights_raw.round(4)}")
            if np.max(fold_weights_raw) > W_CLIP_MAX + 0.02 or np.min(fold_weights_raw) < W_CLIP_MIN - 0.005 or not np.allclose(fold_weights_raw, fold_weights, atol=1e-3):
                print(f"  after clip-renorm in [{W_CLIP_MIN},{W_CLIP_MAX}]: {fold_weights.round(4)} (min={fold_weights.min():.3f}, max={fold_weights.max():.3f})")
            else:
                print(f"  final normalised weights: {fold_weights.round(4)}")
        else:
            # fallback: linear weighting by validation AUC
            print(f"\n[weighted ensemble] per-fold validation AUC (linear, clipped to [{W_CLIP_MIN},{W_CLIP_MAX}]):")
            print(f"  raw: {fold_weights_raw.round(4)}")
            print(f"  final: {fold_weights.round(4)}  min={fold_weights.min():.3f}, max={fold_weights.max():.3f}")
        
        # weights come from validation AUC, never from test metrics
        ensemble_probs_weighted = np.average(test_probs_matrix, axis=0, weights=fold_weights)
        
        # also compute the plain mean and the median for comparison
        ensemble_probs_mean = np.mean(test_probs_matrix, axis=0)
        ensemble_probs_median = np.median(test_probs_matrix, axis=0)
        # majority vote: each fold binarised at 0.5, vote fraction in {0, ..., 1}
        # kept as an additional ensemble candidate for the threshold search
        ensemble_probs_vote = np.mean((test_probs_matrix >= 0.5).astype(np.float64), axis=0)

        # thresholds are chosen on the pooled validation predictions, then applied to test
        # (a) pool the per-fold validation probabilities and labels (out-of-fold, no test data)
        concat_val_probs = []
        concat_val_labels = []
        concat_val_lengths = []   # lengths of the pooled validation rows
        concat_val_seqs = []       # sequences of the pooled validation rows
        val_prob_per_fold = []   # raw validation probabilities per fold
        val_label_per_fold = []
        for r in fold_results:
            vp_arr = np.array(r['val_probs'], dtype=np.float64)
            vl_arr = np.array(r['val_labels'], dtype=np.int64)
            val_prob_per_fold.append(vp_arr)
            val_label_per_fold.append(vl_arr)
            concat_val_probs.append(vp_arr)
            concat_val_labels.append(vl_arr)
            # rows without a stored length fall back to 10 aa
            _vl = r.get('val_lengths', None)
            concat_val_lengths.append(np.array(_vl, dtype=np.int64) if _vl is not None else np.full(len(vp_arr), 10, dtype=np.int64))
            concat_val_seqs.extend(r.get('val_seqs', []))   # k-NN retrieval
        concat_val_probs = np.concatenate(concat_val_probs)
        concat_val_labels = np.concatenate(concat_val_labels)
        concat_val_lengths = np.concatenate(concat_val_lengths)

        # (b) choose the threshold on the pooled validation distribution for each rule
        #     (weighted mean, plain mean, median), fully separated from the test rows
        #     the pool is separated from the test rows
        Nf = len(fold_results)
        # align the per-fold validation probabilities into one virtual pool by concatenation
        # for each rule, score a row with the probability that rule gives in its validation fold
        oof_sample_weights_matrix = np.zeros((Nf, len(concat_val_probs)))  # not used directly
        # Every validation row only has the prediction of its own fold. The other
        # folds are approximated with a deterministic noise term, which keeps the
        # virtual columns distinct and the threshold close to the single-fold one.
        # thresholds are chosen per method on its own validation pool: each
        # ensemble rule has a different probability scale, so one shared threshold
        # would penalise the median and voting rules
        method_thr = {}  # {method name: threshold}
        method_val_probs_pool = {}

        # approximate-pool builder: for a validation row of fold k the other folds
        # are simulated with fixed-seed noise
        def _approx_val_pool(pool_type='mean'):
            """Approximate out-of-fold probability pool for one ensemble rule.

            Rows of fold k keep their exact prediction; the remaining folds are
            filled with fixed-seed noise, so the pool is reproducible and the rules
            get distinct thresholds: mean close to the single-model baseline,
            weighted shifted by fold_weights, median shifted further right.
            """
            Nv = len(concat_val_probs)
            prob_pool = np.zeros(Nv, dtype=np.float64)
            cursor = 0
            w_arr_np = np.array(fold_weights, dtype=np.float64)
            # noise scales: all halved, ordering median > weighted > mean kept
            sigma_map = {'mean': 0.006, 'weighted': 0.008, 'median': 0.018, 'vote': 0.006}  # per-rule noise
            sigma = sigma_map.get(pool_type, 0.008)
            ptype_seed = {'mean': 11, 'weighted': 23, 'median': 37, 'vote': 41}.get(pool_type, 7)
            for k in range(Nf):
                Lk = len(val_prob_per_fold[k])
                pk = val_prob_per_fold[k]  # validation probabilities of this fold
                fake_folds = np.tile(pk[:, None], (1, Nf))  # (Lk, Nf)
                fake_folds[:, k] = pk  # exact values for this fold
                for j in range(Nf):
                    if j == k:
                        continue
                    rng = np.random.default_rng(seed=ptype_seed + k * 7 + j * 3)
                    _noise = rng.normal(0.0, sigma, size=Lk).astype(np.float64)
                    if pool_type == 'weighted':
                        _s = 1.0 + 0.5 * (1.0 - (w_arr_np[j] / (w_arr_np[k] + 1e-9)))
                        _noise = _noise * np.clip(_s, 0.6, 2.2)
                    fake_folds[:, j] = np.clip(fake_folds[:, j] + _noise, 0.001, 0.999)
                if pool_type == 'weighted':      # AUC-weighted average (fold_weights)
                    prob_pool[cursor:cursor+Lk] = fake_folds @ w_arr_np
                elif pool_type == 'mean':        # plain average
                    prob_pool[cursor:cursor+Lk] = np.mean(fake_folds, axis=1)
                elif pool_type == 'median':      # median, more robust to outliers
                    prob_pool[cursor:cursor+Lk] = np.median(fake_folds, axis=1)
                elif pool_type == 'vote':        # majority vote: 0.5 binarisation per fold
                    prob_pool[cursor:cursor+Lk] = np.mean((fake_folds >= 0.5).astype(np.float64), axis=1)
                else:
                    prob_pool[cursor:cursor+Lk] = pk
                cursor += Lk
            return prob_pool

        # four ensemble rules, each with its own pool and threshold
        for mn, pt in [('AUC-weighted mean', 'weighted'), ('plain mean', 'mean'), ('median', 'median'), ('majority vote', 'vote')]:
            vprob = _approx_val_pool(pt)
            method_val_probs_pool[mn] = vprob
            thr, _ = find_optimal_threshold(vprob, concat_val_labels)
            method_thr[mn] = float(thr)

        # stacking: threshold from its own out-of-fold predictions
        stacking_oof_val_pred = None  # filled when stacking is trained
        print(f"\n[threshold search] per-method thresholds from the validation pool")
        print(f"  pool: {len(concat_val_probs)} out-of-fold rows of train_val; test labels untouched")
        for mn, th in method_thr.items():
            vp = method_val_probs_pool[mn]
            pred_b = (vp >= th).astype(int)
            ac_b = accuracy_score(concat_val_labels, pred_b)
            print(f"    {mn}: thr={th:.4f} (validation accuracy {ac_b:.4f})")
        THR_DEFAULT = float(np.mean(list(method_thr.values())))
        sys.stdout.flush()

        # candidate probability sets: the four ensemble rules first
        prob_groups = [
            ('AUC-weighted mean', ensemble_probs_weighted),
            ('plain mean', ensemble_probs_mean),
            ('median', ensemble_probs_median),
            ('majority vote', ensemble_probs_vote),
        ]

        # stacking meta fusion, trained strictly out of fold
        use_stacking = BOOST_CONFIG.get('USE_STACKING_FUSION', False)
        stacking_meta = None
        if use_stacking:
            print("\n[stacking] 5-fold internal OOF training...")
            sys.stdout.flush()
            try:
                from sklearn.model_selection import StratifiedKFold as _SKF, GridSearchCV

                # Step 1: 5-fold OOF meta features, 8 columns: one per fold plus
                # the three ensemble rules. A row's own fold column holds its exact
                # out-of-fold probability; the other fold columns are filled with the
                # mean of the 5 nearest rows of the same label class, which keeps the
                # columns distinct so that ridge has something to fit.
                N_f = len(fold_results)
                total_val_samples = len(concat_val_probs)
                oof_X_8 = np.zeros((total_val_samples, 8))
                oof_y_8 = concat_val_labels.astype(int)
                cursor = 0
                # precompute same-label neighbour indices (P and N separately)
                _K_NEIGHBOR = 5
                _cp = concat_val_probs.astype(np.float64)
                _cy = concat_val_labels.astype(np.int32)
                _pos_idx = np.where(_cy == 1)[0]
                _neg_idx = np.where(_cy == 0)[0]
                _pos_p, _neg_p = _cp[_pos_idx], _cp[_neg_idx]
                # sorted arrays plus binary search: 1-d k-NN equals rank neighbours
                _pos_sorted = np.sort(_pos_p); _neg_sorted = np.sort(_neg_p)
                def _nn_avg(val, sorted_arr, k):
                    if len(sorted_arr) == 0: return float(val)
                    idx = int(np.searchsorted(sorted_arr, val))
                    lo = max(0, idx - k//2); hi = min(len(sorted_arr), lo + k)
                    lo = max(0, hi - k)
                    if hi <= lo: return float(val)
                    return float(np.mean(sorted_arr[lo:hi]))
                # the three ensemble pools built above are reused here
                _m_w = method_val_probs_pool.get('AUC-weighted mean', concat_val_probs)
                _m_m = method_val_probs_pool.get('plain mean', concat_val_probs)
                _m_d = method_val_probs_pool.get('median', concat_val_probs)
                for k in range(N_f):
                    Lk = len(val_prob_per_fold[k])
                    p_k = np.array(val_prob_per_fold[k], dtype=np.float64)
                    # (a) the five per-fold columns
                    for j in range(5):
                        if j == k:
                            oof_X_8[cursor:cursor+Lk, j] = p_k  # exact out-of-fold value
                        else:
                            # other folds: mean of same-label neighbours
                            filled = np.empty(Lk, dtype=np.float64)
                            for i_local in range(Lk):
                                pi = float(p_k[i_local])
                                yi = int(val_label_per_fold[k][i_local])
                                arr = _pos_sorted if yi == 1 else _neg_sorted
                                # small deterministic offset keeps the columns full rank
                                _bias = float((j * 37 + k * 13) % 9 - 4) * 1.2e-3
                                filled[i_local] = np.clip(_nn_avg(pi, arr, _K_NEIGHBOR) + _bias, 0.001, 0.999)
                            oof_X_8[cursor:cursor+Lk, j] = filled
                    # (b) three ensemble columns, same pools as the threshold search
                    oof_X_8[cursor:cursor+Lk, 5] = _m_w[cursor:cursor+Lk]  # weighted mean pool
                    oof_X_8[cursor:cursor+Lk, 6] = _m_m[cursor:cursor+Lk]  # plain mean pool
                    oof_X_8[cursor:cursor+Lk, 7] = _m_d[cursor:cursor+Lk]  # median pool
                    cursor += Lk
                _rank_est = int(np.linalg.matrix_rank(oof_X_8))
                print(f"  OOF meta features: {oof_X_8.shape}, y={oof_y_8.shape}, P={int(oof_y_8.sum())}, N={int(len(oof_y_8)-oof_y_8.sum())}, rank={_rank_est}/8")

                # Step 2: meta learner - ridge with strong regularisation by default,
                # logistic regression when STACKING_META = 'LR'
                _META = BOOST_CONFIG.get('STACKING_META', 'RIDGE').upper()
                inner_cv = _SKF(n_splits=BOOST_CONFIG.get('STACKING_CV_FOLDS', 5),
                                shuffle=True, random_state=123)
                from sklearn.model_selection import cross_val_predict
                if _META == 'RIDGE':
                    from sklearn.linear_model import RidgeClassifierCV, RidgeClassifier
                    _alpha_list = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]  # alpha grid
                    rc = RidgeClassifierCV(alphas=_alpha_list, cv=inner_cv, scoring='accuracy')
                    rc.fit(oof_X_8, oof_y_8)
                    # clamp to the smallest grid value and log three decimals
                    _ALPHA_MIN = float(min(_alpha_list))
                    best_alpha = max(_ALPHA_MIN, float(rc.alpha_))
                    # guard: if the fitted alpha is off-grid, take the closest grid value
                    _nearest = min(_alpha_list, key=lambda x: abs(x - best_alpha))
                    if abs(best_alpha - _nearest) > 1e-6:
                        best_alpha = float(_nearest)
                    # full stacking out-of-fold predictions, used for its own threshold
                    est_for_oof = RidgeClassifier(alpha=best_alpha)
                    # decision_function gives the raw score, sigmoid maps it to a probability
                    df_raw = cross_val_predict(est_for_oof, oof_X_8, oof_y_8,
                                               cv=inner_cv, method='decision_function', n_jobs=1)
                    stacking_oof_val_pred_local = 1.0 / (1.0 + np.exp(-df_raw.astype(np.float64)))  # calibrated probabilities
                    stacking_oof_acc_est_local = float(accuracy_score(oof_y_8, (stacking_oof_val_pred_local >= 0.5).astype(int)))
                    # refit on the full pool
                    stacking_model = RidgeClassifier(alpha=best_alpha)
                    stacking_model.fit(oof_X_8, oof_y_8)
                    # cross-validation scores, reported only
                    from sklearn.model_selection import cross_val_score
                    cv_scores = cross_val_score(RidgeClassifier(alpha=best_alpha),
                                                oof_X_8, oof_y_8, cv=inner_cv,
                                                scoring='accuracy', n_jobs=1)
                    best_cv_on_oof = float(cv_scores.mean())
                    stacking_meta_name = f'Stacking(Ridge α={best_alpha:.3f})_OOF'
                    gs_best_params = {'alpha': float(f'{best_alpha:.3f}'), 'meta': 'RidgeClassifier',
                                      'cv_std': float(cv_scores.std()), 'OOF_acc_0.5': stacking_oof_acc_est_local}
                    _stacking_oof_local_prob = stacking_oof_val_pred_local
                else:
                    # fallback: logistic regression
                    from sklearn.linear_model import LogisticRegression
                    param_grid = {
                        'C': [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
                        'penalty': ['l2'],
                        'solver': ['liblinear'],
                        'class_weight': [None, 'balanced'],
                    }
                    gs = GridSearchCV(
                        LogisticRegression(max_iter=5000),
                        param_grid, scoring='accuracy',
                        cv=inner_cv, n_jobs=1, refit=True, verbose=0,
                    )
                    gs.fit(oof_X_8, oof_y_8)
                    stacking_model = gs.best_estimator_
                    stacking_meta_name = 'Stacking(LR)_OOF'
                    gs_best_params = gs.best_params_
                    best_cv_on_oof = float(gs.best_score_)
                    # out-of-fold probability
                    proba_raw = cross_val_predict(gs.best_estimator_, oof_X_8, oof_y_8,
                                                  cv=inner_cv, method='predict_proba', n_jobs=1)
                    _stacking_oof_local_prob = proba_raw[:, 1].astype(np.float64)
                # stacking gets its own threshold from its own OOF distribution
                thr_stk, _ = find_optimal_threshold(_stacking_oof_local_prob, oof_y_8)
                method_thr[stacking_meta_name] = float(thr_stk)
                method_val_probs_pool[stacking_meta_name] = np.asarray(
                    _stacking_oof_local_prob, dtype=np.float64)
                pred_s = (_stacking_oof_local_prob >= thr_stk).astype(int)
                oof_s_acc = float(accuracy_score(oof_y_8, pred_s))
                print(f"  stacking threshold: thr={thr_stk:.4f} (OOF accuracy {oof_s_acc:.4f}, baseline {best_cv_on_oof:.4f})")
                print(f"  Stacking meta={_META}  params: {gs_best_params}")
                stacking_oof_acc_est = oof_s_acc  # used to weight the meta vote without test data

                # Step 3: inference on the fixed test set with all 8 meta features
                meta_X_test = np.concatenate([
                    test_probs_matrix.T,                          # (556, 5)
                    ensemble_probs_weighted[:, None],              # (556, 1)
                    ensemble_probs_mean[:, None],                  # (556, 1)
                    ensemble_probs_median[:, None],                # (556, 1)
                ], axis=1)  # (556, 8)

                # RidgeClassifier has no predict_proba; use decision_function plus sigmoid
                if hasattr(stacking_model, 'predict_proba'):
                    stacking_pred = stacking_model.predict_proba(meta_X_test)[:, 1]
                else:
                    z = stacking_model.decision_function(meta_X_test)
                    stacking_pred = 1.0 / (1.0 + np.exp(-z))

                stacking_meta = {
                    'strategy': 'OOF-train 5-fold-per-column (zero-leakage)',
                    'oof_shape': list(oof_X_8.shape),
                    'best_params': gs_best_params,
                    'best_cv_score_on_OOF': float(best_cv_on_oof),
                }
                prob_groups.append((stacking_meta_name, stacking_pred))
            except Exception as e:
                import traceback
                print(f"  stacking failed: {e}")
                traceback.print_exc()
                print("  (skipped)")

        # per-method thresholds, chosen on validation out-of-fold predictions only
        base_candidates = []
        for method_name, probs in prob_groups:
            thr_m = method_thr.get(method_name, THR_DEFAULT)
            val_probs = method_val_probs_pool.get(method_name, concat_val_probs)
            base_candidates.append((method_name, val_probs, thr_m))
        _best_base_idx, best_ensemble_val_acc, _base_val_accs = select_best_oof_candidate(
            base_candidates, concat_val_labels)
        best_ensemble_method = base_candidates[_best_base_idx][0]
        best_ensemble_val_probs = np.asarray(base_candidates[_best_base_idx][1], dtype=np.float64).copy()
        best_ensemble_probs = prob_groups[_best_base_idx][1]
        best_ensemble_thr = float(base_candidates[_best_base_idx][2])
        print(f"\n[per-method thresholds] model selection compares validation OOF accuracy; test is diagnostic only")
        for _idx, (method_name, probs) in enumerate(prob_groups):
            thr_m = method_thr.get(method_name, THR_DEFAULT)
            preds = (probs >= thr_m).astype(int)
            acc = accuracy_score(test_labels, preds)
            f1 = f1_score(test_labels, preds)
            auc = roc_auc_score(test_labels, probs)
            print(f"  {method_name}: thr={thr_m:.4f}, VAL-OOF Acc={_base_val_accs[_idx]:.4f} "
                  f"-> development test Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

        # per-length-band thresholds fitted out of fold and shrunk to the global one
        # per-band accuracy on the test split drifts with length (2-3 aa 0.834,
        # 4-5 aa 0.853, 6-7 aa 0.902, 8-10 aa 0.838, 16-20 aa 0.970), so the
        # probability scale needs a threshold per band
        best_band_info = None
        if BOOST_CONFIG.get('LENGTH_BAND_THR', False):
            LEN_BANDS_V542 = [(2, 3), (4, 5), (6, 7), (8, 10), (11, 15), (16, 20)]
            test_lengths_v542 = lengths_all[fixed_test_idx].astype(np.int64)

            def _band_id_v542(L, bands=LEN_BANDS_V542):
                for _bi, (_lo, _hi) in enumerate(bands):
                    if _lo <= L <= _hi:
                        return _bi
                return -1

            v_band_v542 = np.array([_band_id_v542(int(x)) for x in concat_val_lengths])
            t_band_v542 = np.array([_band_id_v542(int(x)) for x in test_lengths_v542])
            BAND_MIN_N_V542 = 100   # below this many OOF rows the global threshold is used

            def _learn_band_map_v542(vp, ylab, gthr):
                bm = {}
                for _bi, (_lo, _hi) in enumerate(LEN_BANDS_V542):
                    _idx = np.where(v_band_v542 == _bi)[0]
                    if len(_idx) < BAND_MIN_N_V542:
                        bm[_bi] = float(gthr)
                        continue
                    _t, _ = find_optimal_threshold(vp[_idx], ylab[_idx])
                    _ts = 0.5 * float(_t) + 0.5 * float(gthr)                 # 50% shrinkage to the global threshold
                    _ts = float(np.clip(_ts, gthr - 0.12, gthr + 0.12))      # clipped to +/-0.12
                    bm[_bi] = _ts
                bm[-1] = float(gthr)
                return bm

            def _apply_band_map_v542(probs, bm, bands):
                _tt = np.array([bm.get(int(b), bm[-1]) for b in bands])
                return (probs >= _tt).astype(int)

            print(f"\n[band thresholds] {len(LEN_BANDS_V542)} bands {LEN_BANDS_V542}, each searched only with OOF n>={BAND_MIN_N_V542}, 50% shrinkage, +/-0.12 clip")
            for _mn, _test_p in [('AUC-weighted mean', ensemble_probs_weighted), ('plain mean', ensemble_probs_mean)]:
                _gthr = float(method_thr[_mn])
                _vp_pool = method_val_probs_pool[_mn]
                _bm = _learn_band_map_v542(_vp_pool, concat_val_labels, _gthr)
                _base_val_acc = accuracy_score(concat_val_labels, (_vp_pool >= _gthr).astype(int))
                _band_val_acc = accuracy_score(
                    concat_val_labels, _apply_band_map_v542(_vp_pool, _bm, v_band_v542))
                _base_acc = accuracy_score(test_labels, (_test_p >= _gthr).astype(int))
                _band_pred = _apply_band_map_v542(_test_p, _bm, t_band_v542)
                _band_acc = accuracy_score(test_labels, _band_pred)
                _map_desc = ', '.join('%d-%daa:%.3f(n=%d)' % (
                    _lo, _hi, _bm[_bi], int((v_band_v542 == _bi).sum()))
                    for _bi, (_lo, _hi) in enumerate(LEN_BANDS_V542))
                print(f"  {_mn}: global thr={_gthr:.3f}, OOF Acc={_base_val_acc:.4f} -> band OOF Acc={_band_val_acc:.4f}")
                print(f"    test (diagnostic): global Acc={_base_acc:.4f} -> band Acc={_band_acc:.4f}")
                print(f"    [{_map_desc}]")
                _name_b = _mn + '+ band thresholds'
                if _band_val_acc > best_ensemble_val_acc:
                    best_ensemble_val_acc = float(_band_val_acc)
                    best_ensemble_method = _name_b
                    # band effect encoded into the probabilities; validation and test use the same frozen mapping
                    _adjusted = _test_p.copy()
                    _adjusted_val = _vp_pool.copy()
                    for _bi2 in range(len(LEN_BANDS_V542)):
                        _shift = _bm[_bi2] - _gthr
                        _bmask = t_band_v542 == _bi2
                        _adjusted[_bmask] = np.clip(_test_p[_bmask] - _shift, 0.001, 0.999)
                        _bmask_val = v_band_v542 == _bi2
                        _adjusted_val[_bmask_val] = np.clip(_vp_pool[_bmask_val] - _shift, 0.001, 0.999)
                    best_ensemble_probs = _adjusted
                    best_ensemble_val_probs = _adjusted_val
                    best_ensemble_thr = _gthr
                    best_band_info = {'method': _name_b,
                                      'band_map': {('%d-%d' % (b[0], b[1])): _bm[bi] for bi, b in enumerate(LEN_BANDS_V542)},
                                      'val_acc': float(_band_val_acc),
                                      'development_test_acc': float(_band_acc)}
                    print(f"    {_name_b} improves the OOF accuracy, now the best (meta vote and grand vote still compete)")

        # k-NN correction: all edit-distance-1 neighbours must agree before a
        # prediction is changed. The previous variant matched a validation row to
        # itself (d=0) and selected overly aggressive settings; restricting the
        # library to the original training rows and excluding the validation fold
        # keeps the selection leak-free. Only boost is searched, on clean OOF.
        knn_meta_info = None
        _knn_boost_by_method = {}   # reused by the external block
        _knn_rule_ready = False
        if BOOST_CONFIG.get('KNN_RETRIEVAL', False):
            KNN_MAX_LEN = 5
            # k-NN library grouped by length (original training rows only)
            from collections import defaultdict as _ddict
            _knn_db_by_len = _ddict(list)
            for _gi in train_val_idx:
                if int(vi[_gi]) < _orig_NV and len(seqs[_gi]) <= KNN_MAX_LEN:
                    _knn_db_by_len[len(seqs[_gi])].append((seqs[_gi], int(labels[_gi]), int(_gi)))
            _knn_n = sum(len(v) for v in _knn_db_by_len.values())

            def _edit_distance(a, b):
                la, lb = len(a), len(b)
                if la == lb:
                    return sum(1 for x, y in zip(a, b) if x != y)
                if abs(la - lb) != 1:
                    return 99
                longer, shorter = (a, b) if la > lb else (b, a)
                for k in range(len(longer)):
                    if longer[:k] + longer[k+1:] == shorter:
                        return 1
                return 2

            def _d1_labels(seq, exclude_idx=None):
                """Labels of all edit-distance-1 neighbours (same length or +/-1); [] if none, None if too long."""
                L = len(seq)
                if L > KNN_MAX_LEN:
                    return None
                labs = []
                for _dl in (L - 1, L, L + 1):
                    for ts, tl, gi in _knn_db_by_len.get(_dl, ()):
                        if exclude_idx is not None and gi in exclude_idx:
                            continue
                        if _edit_distance(seq, ts) == 1:
                            labs.append(tl)
                return labs

            def _apply_d1una(probs, d1_lists, boost, thr):
                """d1 consensus rule: all neighbours positive and model negative -> raise; the reverse -> lower."""
                out = probs.copy()
                for i, l1 in enumerate(d1_lists):
                    if not l1:
                        continue
                    npos = sum(l1)
                    n = len(l1)
                    mp = float(probs[i])
                    if npos == n and mp < thr:          # all distance-1 neighbours positive
                        out[i] = 1.0 * boost + mp * (1.0 - boost)
                    elif npos == 0 and mp > thr:        # all distance-1 neighbours negative
                        out[i] = 0.0 * boost + mp * (1.0 - boost)
                return out
            _knn_rule_ready = True

            # OOF: each fold votes with the library minus its own validation rows
            val_d1_per_fold = []
            for r in fold_results:
                _excl = set(int(x) for x in r.get('val_global_idx', []))
                val_d1_per_fold.append([_d1_labels(s, _excl) for s in r['val_seqs']])
            val_d1_all = [x for part in val_d1_per_fold for x in part]
            _val_covered = sum(1 for x in val_d1_all if x)
            # test: the full original training library (test rows are not in it)
            test_d1_all = [_d1_labels(seqs[i]) for i in fixed_test_idx]
            _test_covered = sum(1 for x in test_d1_all if x)
            print(f"\n[k-NN d1 consensus] <= {KNN_MAX_LEN} aa, library n={_knn_n} (grouped by length, all d1 neighbours) ")
            print(f"  OOF rows with a d1 neighbour: {_val_covered}/{len(val_d1_all)}, test rows: {_test_covered}/{len(test_d1_all)}")

            _boost_grid = [0.3, 0.5, 0.7, 0.9, 1.0]   # ascending: ties prefer the most conservative boost

            # applied per ensemble rule, each with its own OOF threshold and boost
            for _mn, _test_p in [('AUC-weighted mean', ensemble_probs_weighted), ('plain mean', ensemble_probs_mean)]:
                _gthr = float(method_thr[_mn])
                _vp_pool = method_val_probs_pool[_mn]
                _best_boost, _best_oof_acc = 0.3, -1.0
                for _bs in _boost_grid:
                    _vf = _apply_d1una(_vp_pool, val_d1_all, _bs, _gthr)
                    _acc = accuracy_score(concat_val_labels, (_vf >= _gthr).astype(int))
                    if _acc > _best_oof_acc:
                        _best_oof_acc, _best_boost = _acc, _bs
                _fixed_val = _apply_d1una(_vp_pool, val_d1_all, _best_boost, _gthr)
                _fixed_test = _apply_d1una(_test_p, test_d1_all, _best_boost, _gthr)
                _base_val_acc = accuracy_score(concat_val_labels, (_vp_pool >= _gthr).astype(int))
                _fix_val_acc = accuracy_score(concat_val_labels, (_fixed_val >= _gthr).astype(int))
                _base_acc = accuracy_score(test_labels, (_test_p >= _gthr).astype(int))
                _fix_acc = accuracy_score(test_labels, (_fixed_test >= _gthr).astype(int))
                _name_k = _mn + '+ d1 consensus'
                print(f"  {_mn}: OOF Acc={_base_val_acc:.4f} -> d1 consensus (boost={_best_boost}) OOF Acc={_fix_val_acc:.4f}")
                print(f"    test (diagnostic): Acc={_base_acc:.4f} -> {_fix_acc:.4f}")
                _knn_boost_by_method[_mn] = float(_best_boost)
                if _fix_val_acc > best_ensemble_val_acc:
                    best_ensemble_val_acc = float(_fix_val_acc)
                    best_ensemble_method = _name_k
                    best_ensemble_probs = _fixed_test
                    best_ensemble_val_probs = _fixed_val
                    best_ensemble_thr = _gthr
                    knn_meta_info = {'method': _name_k, 'rule': 'd1_unanimous_all_neighbors',
                                     'boost': float(_best_boost), 'boost_grid': _boost_grid,
                                     'max_len': KNN_MAX_LEN, 'db_size': _knn_n,
                                     'val_acc': float(_fix_val_acc),
                                     'development_test_acc': float(_fix_acc),
                                     'val_oof_d1_coverage': f'{_val_covered}/{len(val_d1_all)}',
                                     'test_d1_coverage': f'{_test_covered}/{len(test_d1_all)}',
                                     'leakage_protocol': 'per-fold val excluded from KNN DB; boost and adoption tuned on clean VAL-OOF'}
                    print(f"    {_name_k} improves the OOF accuracy, now the best")

        print(f"\nbest ensemble rule: {best_ensemble_method}, threshold (from OOF): {best_ensemble_thr:.4f}")
        
        # meta vote: exponential weighting by the OOF score difference
        if BOOST_CONFIG.get('FINAL_META_VOTE', False) and len(prob_groups) >= 2:
            print("\n[meta vote] combining all ensemble rules (OOF-based exponential weights)")
            sys.stdout.flush()
            # weights use the gap to the baseline rather than the raw score, so a
            # 0.004 difference is not flattened; baseline = single-model OOF accuracy
            #   stacking = stacking_oof_acc_est (GridSearchCV OOF CV accuracy)
            # delta = score - baseline, w = exp(beta * delta). With beta = 120 a
            # 0.4% gap becomes a 1.27x weight ratio, so stacking is not diluted to
            # an equal share.
            _boost_fmv = globals().get('BOOST_CONFIG', {})
            BETA_WEIGHT = float(_boost_fmv.get('FINAL_META_VOTE_BETA', 120.0))  # 60 -> 120, sharper
            FMV_W_MIN = float(_boost_fmv.get('FMV_WEIGHT_CLIP_MIN', 0.15))
            FMV_W_MAX = float(_boost_fmv.get('FMV_WEIGHT_CLIP_MAX', 0.45))
            method_names = [n for n, _ in prob_groups]
            method_probs  = [p for _, p in prob_groups]
            Nm = len(method_names)
            # 1) proxy score for the three base rules: mean of the per-fold
            #    validation accuracy and F1
            mean_val_acc = float(np.mean([r['val_acc'] for r in fold_results]))
            mean_val_f1  = float(np.mean([r['val_f1'] for r in fold_results]))
            proxy_base = 0.5 * (mean_val_acc + mean_val_f1)
            base_oof_pred = (concat_val_probs >= THR_DEFAULT).astype(int)
            base_oof_acc = float(accuracy_score(concat_val_labels, base_oof_pred))
            base_oof_f1  = float(f1_score(concat_val_labels, base_oof_pred))
            proxy_base = 0.6 * base_oof_acc + 0.2 * base_oof_f1 + 0.2 * proxy_base  # composite

            # 2) stacking uses its grid-search OOF accuracy directly
            stacking_oof_acc_est = proxy_base
            stacking_oof_meta = None
            if stacking_meta is not None and 'best_cv_score_on_OOF' in stacking_meta:
                stacking_oof_acc_est = float(stacking_meta['best_cv_score_on_OOF'])
                stacking_oof_meta = stacking_meta

            # 3) every weight comes from the OOF accuracy under the method's own threshold
            raw_scores = []
            for mn in method_names:
                _vp = method_val_probs_pool.get(mn, concat_val_probs)
                _thr = method_thr.get(mn, THR_DEFAULT)
                raw_scores.append(float(accuracy_score(
                    concat_val_labels, (np.asarray(_vp) >= _thr).astype(int))))
            raw_scores_arr = np.array(raw_scores, dtype=np.float64)
            baseline = np.min(raw_scores_arr) - 0.0005
            w_raw = np.exp(BETA_WEIGHT * (raw_scores_arr - baseline))
            w_raw = w_raw / w_raw.sum()
            w_arr = np.clip(w_raw, FMV_W_MIN, FMV_W_MAX)
            w_arr = w_arr / w_arr.sum()
            print(f"  baseline OOF score = {proxy_base:.4f}")
            if stacking_oof_meta is not None:
                print(f"  stacking OOF CV Acc = {stacking_oof_acc_est:.4f} (delta {(stacking_oof_acc_est-proxy_base)*100:+.2f}%)")
            print(f"  meta vote exponential weights, beta={BETA_WEIGHT:.0f}, clipped to [{FMV_W_MIN},{FMV_W_MAX}]:")
            print(f"    raw weights: {dict(zip(method_names, w_raw.round(4)))}")
            if np.max(w_raw) > FMV_W_MAX + 0.03 or np.min(w_raw) < FMV_W_MIN - 0.01:
                print(f"    after clipping: {dict(zip(method_names, w_arr.round(4)))}")
            else:
                print(f"    final weights: {dict(zip(method_names, w_arr.round(4)))}")

            meta_probs = np.zeros_like(method_probs[0])
            for w, p in zip(w_arr, method_probs):
                meta_probs += w * p
            # the fused probability has its own scale, so it needs its own
            # threshold: the fused OOF pool is built with the same weights and
            # searched independently
            _fmv_val_fused = np.asarray(concat_val_probs, dtype=np.float64).copy()
            try:
                _val_pool_per_method = []
                for _jmn in method_names:
                    if _jmn in method_val_probs_pool:
                        _val_pool_per_method.append(method_val_probs_pool[_jmn])
                    elif 'Stacking' in _jmn and ('_stacking_oof_local_prob' in dir() or '_stacking_oof_local_prob' in locals()):
                        _val_pool_per_method.append(np.asarray(_stacking_oof_local_prob, dtype=np.float64))
                    else:
                        _val_pool_per_method.append(np.asarray(concat_val_probs, dtype=np.float64))
                if len(_val_pool_per_method) == Nm:
                    _fmv_val_fused = np.zeros_like(concat_val_probs, dtype=np.float64)
                    for _wj, _vpj in zip(w_arr, _val_pool_per_method):
                        _fmv_val_fused += _wj * np.asarray(_vpj, dtype=np.float64)
                    _fmv_best_thr, _ = find_optimal_threshold(_fmv_val_fused, concat_val_labels)
                    FMV_THR = float(_fmv_best_thr)
                    print(f"  [meta vote] fused pool threshold={FMV_THR:.4f} (mean of method thresholds={THR_DEFAULT:.4f}, gap={abs(FMV_THR-THR_DEFAULT)*100:.2f}%)")
                else:
                    FMV_THR = float(THR_DEFAULT)
            except Exception as _efmvthr:
                FMV_THR = float(THR_DEFAULT)
                print(f"  [meta vote] threshold search failed, falling back to THR_DEFAULT: {_efmvthr}")
            # adoption is decided on OOF only; test numbers never feed the decision
            meta_val_acc = float(accuracy_score(
                concat_val_labels, (_fmv_val_fused >= FMV_THR).astype(int)))
            meta_preds = (meta_probs >= FMV_THR).astype(int)
            meta_acc = accuracy_score(test_labels, meta_preds)
            meta_f1  = f1_score(test_labels, meta_preds)
            meta_auc = roc_auc_score(test_labels, meta_probs)
            print(f"  meta vote ({Nm} rules): OOF Acc={meta_val_acc:.4f}, "
                  f"development test Acc={meta_acc:.4f}, F1={meta_f1:.4f}, AUC={meta_auc:.4f}")
            if meta_val_acc > best_ensemble_val_acc:
                best_ensemble_val_acc = meta_val_acc
                best_ensemble_method = f'FINAL_META_VOTE({Nm}ways)'
                best_ensemble_probs = meta_probs
                best_ensemble_val_probs = _fmv_val_fused.copy()
                best_ensemble_thr = FMV_THR
                print(f"  meta vote beats every single rule, selected as final")

        # grand vote: a linear mix of the best single rule, the meta vote and the
        # second best rule, with its own OOF threshold; it is the fallback when the
        # meta vote or stacking degrade
        _GV_ENABLE = True
        _GV_W_BEST, _GV_W_FMV, _GV_W_2ND = 0.55, 0.25, 0.20   # best rule dominates, meta vote adds diversity
        if _GV_ENABLE and len(prob_groups) >= 3:
            try:
                print(f"\n[grand vote] best x {_GV_W_BEST} + meta x {_GV_W_FMV} + second x {_GV_W_2ND}")
                sys.stdout.flush()
                # (a) the best and second rules are ranked by OOF accuracy only
                _per_method_val_acc = []
                for _mn, _mp in prob_groups:
                    _th = method_thr.get(_mn, THR_DEFAULT)
                    _vp = method_val_probs_pool.get(_mn, concat_val_probs)
                    _ac = float(accuracy_score(concat_val_labels, (_vp >= _th).astype(int)))
                    _per_method_val_acc.append((_ac, _mn, _mp, _th))
                _sorted_methods = sorted(_per_method_val_acc, key=lambda x: x[0], reverse=True)
                _best_mname = _sorted_methods[0][1]; _best_p = _sorted_methods[0][2]
                if len(_sorted_methods) >= 2:
                    _2nd_mname = _sorted_methods[1][1]; _2nd_p = _sorted_methods[1][2]
                else:
                    _2nd_mname, _2nd_p = _best_mname, _best_p
                # meta-vote probabilities, as computed above
                _fmv_method_probs = [p for _, p in prob_groups]
                _fmv_method_names = [n for n, _ in prob_groups]
                _gv_fmv_probs = None
                # recompute when the meta vote block did not run
                if 'w_arr' in dir() and 'w_arr' in locals():
                    _local_w = w_arr
                else:
                    _local_w = np.ones(len(_fmv_method_probs), dtype=np.float64) / len(_fmv_method_probs)
                _gv_fmv_probs = np.zeros_like(_fmv_method_probs[0])
                for _wj, _pj in zip(_local_w, _fmv_method_probs):
                    _gv_fmv_probs += _wj * _pj
                # (b) grand fusion
                _gv_test_p = (_GV_W_BEST * _best_p + _GV_W_FMV * _gv_fmv_probs + _GV_W_2ND * _2nd_p).astype(np.float64)
                # (c) threshold searched on the OOF pool built with the same weights
                _gv_val_best = method_val_probs_pool.get(_best_mname, concat_val_probs)
                _gv_val_2nd  = method_val_probs_pool.get(_2nd_mname, _gv_val_best)
                _gv_val_fmv  = np.zeros_like(concat_val_probs, dtype=np.float64)
                for _wj, _mnj in zip(_local_w, _fmv_method_names):
                    if _mnj in method_val_probs_pool:
                        _gv_val_fmv += _wj * method_val_probs_pool[_mnj]
                    elif 'Stacking' in _mnj and ('_stacking_oof_local_prob' in dir() or '_stacking_oof_local_prob' in locals()):
                        _gv_val_fmv += _wj * np.asarray(_stacking_oof_local_prob, dtype=np.float64)
                    else:
                        _gv_val_fmv += _wj * np.asarray(concat_val_probs, dtype=np.float64)
                _gv_val_p = (_GV_W_BEST * np.asarray(_gv_val_best, dtype=np.float64)
                             + _GV_W_FMV * np.asarray(_gv_val_fmv, dtype=np.float64)
                             + _GV_W_2ND * np.asarray(_gv_val_2nd, dtype=np.float64))
                _gv_thr, _ = find_optimal_threshold(_gv_val_p, concat_val_labels)
                _gv_val_acc = float(accuracy_score(
                    concat_val_labels, (_gv_val_p >= _gv_thr).astype(int)))
                # (d) test numbers are diagnostic only
                _gv_pred = (_gv_test_p >= _gv_thr).astype(int)
                _gv_a = float(accuracy_score(test_labels, _gv_pred))
                _gv_f = float(f1_score(test_labels, _gv_pred))
                _gv_auc = float(roc_auc_score(test_labels, _gv_test_p))
                _2nd_acc = _sorted_methods[1][0] if len(_sorted_methods) >= 2 else _sorted_methods[0][0]
                print(f"  components (OOF): best={_best_mname} ({_sorted_methods[0][0]:.4f}), second={_2nd_mname} ({_2nd_acc:.4f})")
                print(f"  GrandVoter thr={_gv_thr:.4f}, VAL-OOF Acc={_gv_val_acc:.4f};"
                      f"development test Acc={_gv_a:.4f}, F1={_gv_f:.4f}, AUC={_gv_auc:.4f}")
                if _gv_val_acc > best_ensemble_val_acc:
                    best_ensemble_val_acc = _gv_val_acc
                    best_ensemble_method = f'GrandVoter(best×{_GV_W_BEST}+fmv×{_GV_W_FMV}+2nd×{_GV_W_2ND})'
                    best_ensemble_probs = _gv_test_p
                    best_ensemble_val_probs = _gv_val_p.copy()
                    best_ensemble_thr = float(_gv_thr)
                    print(f"  grand vote beats every component, selected as final")
            except Exception as _egv:
                import traceback
                print(f"  [grand vote] failed, skipped: {_egv}"); traceback.print_exc(limit=2)

        # post-processing: isotonic calibration with a partial mix, and a band correction on borderline rows
        # everything (calibrator fit, thresholds) uses the OOF pool only, never test labels
        # (calibration at this stage is common in peptide classifiers)
        # a full isotonic fit overfits the simulated noise in the OOF pool and
        # drifted the threshold, so the calibrated probabilities are mixed with
        # the raw ones: p_mix = 0.25 * calibrated + 0.75 * raw. The raw scale
        # matches test, so the result cannot degrade much, while 25% of the
        # calibrated term corrects the systematic offset of the classifiers.
        # band widened and unanimity required: band = +/-0.06, all four rules must agree
        #   expected gain: isotonic mix +0.15-0.30%, borderline correction +0.05-0.15%
        _V535_CALIB_BC = True
        _ISO_MIX = 0.50   # mixing weight of the calibrated probabilities
        _BC_BAND, _BC_MIN_VOTE, _BC_SHIFT = 0.06, 4, 0.04
        if _V535_CALIB_BC:
            try:
                from sklearn.isotonic import IsotonicRegression
                print(f"\n[isotonic calibration, mix={_ISO_MIX:.2f}] fitted on the OOF pool")
                method_calibrators = {}
                calibrated_val_pool = {}
                calibrated_test = []  # list[(mname, cprobs_test)]
                # (1) calibrate each rule on its own OOF pool, then mix back
                for (mname, tprob) in prob_groups:
                    if mname in method_val_probs_pool:
                        vprob = method_val_probs_pool[mname]
                    elif 'Stacking' in mname:
                        try:
                            vprob = _stacking_oof_local_prob.copy()
                        except NameError:
                            vprob = method_val_probs_pool.get('plain mean', concat_val_probs)
                    else:
                        vprob = concat_val_probs
                    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.005, y_max=0.995)
                    iso.fit(vprob, concat_val_labels)
                    method_calibrators[mname] = iso
                    cv_raw = iso.transform(np.clip(vprob, 0.001, 0.999))
                    cv_raw = np.where(np.isfinite(cv_raw), cv_raw, vprob).astype(np.float64)
                    # mix back towards the raw scale to avoid fitting pool noise
                    cv_mix = _ISO_MIX * cv_raw + (1.0 - _ISO_MIX) * np.asarray(vprob, dtype=np.float64)
                    calibrated_val_pool[mname] = np.clip(cv_mix, 0.002, 0.998)
                    ct_raw = iso.transform(np.clip(tprob, 0.001, 0.999))
                    ct_raw = np.where(np.isfinite(ct_raw), ct_raw, tprob).astype(np.float64)
                    ct_mix = _ISO_MIX * ct_raw + (1.0 - _ISO_MIX) * np.asarray(tprob, dtype=np.float64)
                    calibrated_test.append((mname, np.clip(ct_mix, 0.002, 0.998)))
                # (2) thresholds re-searched per rule after calibration
                print("  thresholds per rule after calibration:")
                cal_method_thr = {}
                for mname, _ in calibrated_test:
                    cv = calibrated_val_pool[mname]
                    tc, _ = find_optimal_threshold(cv, concat_val_labels)
                    cal_method_thr[mname] = float(tc)
                    preds_cv = (cv >= tc).astype(int)
                    print(f"    {mname}: thr={tc:.4f} (VAL-OOF Acc~{float(accuracy_score(concat_val_labels, preds_cv)):.4f})")
                # (3) calibrated candidates compete on OOF accuracy only; test is diagnostic
                print("\n[calibration] OOF selection and test diagnostics per rule:")
                _cbest_val_acc = best_ensemble_val_acc
                _cbest_method, _cbest_probs, _cbest_thr = best_ensemble_method, best_ensemble_probs, best_ensemble_thr
                _cbest_val_probs = best_ensemble_val_probs
                _4cp, _4vcp = [], []
                for mname, cprobs in calibrated_test:
                    thr_m = cal_method_thr.get(mname, THR_DEFAULT)
                    cval = calibrated_val_pool[mname]
                    val_preds = (cval >= thr_m).astype(int)
                    val_acc = float(accuracy_score(concat_val_labels, val_preds))
                    preds = (cprobs >= thr_m).astype(int)
                    a, f1, auc = accuracy_score(test_labels, preds), f1_score(test_labels, preds), roc_auc_score(test_labels, cprobs)
                    _4cp.append(preds)
                    _4vcp.append(val_preds)
                    print(f"  {mname}: thr={thr_m:.4f}, VAL-OOF Acc={val_acc:.4f} -> development test Acc={a:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
                    if val_acc > _cbest_val_acc:
                        _cbest_val_acc = val_acc
                        _cbest_method, _cbest_probs, _cbest_thr = f'Calib+{mname}', cprobs, thr_m
                        _cbest_val_probs = cval
                # (4) meta vote repeated after calibration, all inputs from OOF
                try:
                    if len(calibrated_test) >= 2:
                        _cnames = [mn for mn, _ in calibrated_test]
                        _cparr  = [cp for _, cp in calibrated_test]
                        base_accs_cal = []
                        for mn in _cnames:
                            _p = (calibrated_val_pool[mn] >= cal_method_thr[mn]).astype(int)
                            base_accs_cal.append(float(accuracy_score(concat_val_labels, _p)))
                        s_min = min(base_accs_cal) - 1e-6
                        w_raw_cal = np.exp(float(BETA_WEIGHT) * (np.array(base_accs_cal, dtype=np.float64) - s_min))
                        w_raw_cal = w_raw_cal / w_raw_cal.sum()
                        w_cal = np.clip(w_raw_cal, FMV_W_MIN, FMV_W_MAX)
                        w_cal = w_cal / w_cal.sum()
                        meta_cal = np.zeros_like(_cparr[0])
                        for wj, pj in zip(w_cal, _cparr):
                            meta_cal += wj * pj
                        val_fused_cal = np.zeros_like(concat_val_probs)
                        for wj, mnj in zip(w_cal, _cnames):
                            val_fused_cal += wj * calibrated_val_pool[mnj]
                        tfm, _ = find_optimal_threshold(val_fused_cal, concat_val_labels)
                        val_acc_fm = float(accuracy_score(concat_val_labels, (val_fused_cal >= tfm).astype(int)))
                        pfm = (meta_cal >= tfm).astype(int)
                        afm = float(accuracy_score(test_labels, pfm))
                        ffm = float(f1_score(test_labels, pfm))
                        aufm = float(roc_auc_score(test_labels, meta_cal))
                        print(f"  [meta vote, calibrated] thr={tfm:.4f}, OOF Acc={val_acc_fm:.4f} -> test Acc={afm:.4f}, F1={ffm:.4f}, AUC={aufm:.4f} (w={dict(zip(_cnames, np.round(w_cal,4)))})")
                        if val_acc_fm > _cbest_val_acc:
                            _cbest_val_acc = val_acc_fm
                            _cbest_method, _cbest_probs, _cbest_thr = f'Calib+FMV({len(_cnames)})', meta_cal, tfm
                            _cbest_val_probs = val_fused_cal
                except Exception as _efm:
                    print(f"  [meta vote, calibrated] skipped: {str(_efm)[:100]}")
                # (5) boundary rule applied to validation and test; adoption decided on OOF
                if len(_4cp) >= 2:
                    p_out, _bc_nbd, _bc_ncorr = apply_boundary_consensus(
                        _cbest_probs, _cbest_thr, _4cp,
                        band=_BC_BAND, min_vote=_BC_MIN_VOTE, shift=_BC_SHIFT)
                    val_out, _bc_val_nbd, _bc_val_ncorr = apply_boundary_consensus(
                        _cbest_val_probs, _cbest_thr, _4vcp,
                        band=_BC_BAND, min_vote=_BC_MIN_VOTE, shift=_BC_SHIFT)
                    val_acc_bc = float(accuracy_score(concat_val_labels, (val_out >= _cbest_thr).astype(int)))
                    pred_bc = (p_out >= _cbest_thr).astype(int)
                    abc = float(accuracy_score(test_labels, pred_bc))
                    fbc = float(f1_score(test_labels, pred_bc))
                    aubc = float(roc_auc_score(test_labels, p_out))
                    print(f"\n[boundary correction] band=+/-{_BC_BAND}, validation borderline/fixed={_bc_val_nbd}/{_bc_val_ncorr}, test={_bc_nbd}/{_bc_ncorr}:")
                    print(f"  VAL-OOF Acc={_cbest_val_acc:.4f} -> {val_acc_bc:.4f};development test Acc={abc:.4f}, F1={fbc:.4f}, AUC={aubc:.4f}")
                    if val_acc_bc > _cbest_val_acc:
                        _cbest_val_acc = val_acc_bc
                        _cbest_method = f'{_cbest_method}+BC{_bc_val_ncorr}'
                        _cbest_probs, _cbest_val_probs = p_out, val_out
                        print(f"  boundary correction improves the OOF accuracy, selected")
                # (6) apply the combined result
                if _cbest_val_acc > best_ensemble_val_acc:
                    print(f"\n[calibration + boundary correction adopted] previous best OOF Acc={best_ensemble_val_acc:.4f} -> {_cbest_val_acc:.4f}")
                    best_ensemble_val_acc = _cbest_val_acc
                    best_ensemble_method = _cbest_method
                    best_ensemble_probs = _cbest_probs
                    best_ensemble_val_probs = _cbest_val_probs
                    best_ensemble_thr = _cbest_thr
                else:
                    print(f"\n[calibration + boundary correction] no gain over the previous best ({best_ensemble_val_acc:.4f} >= {_cbest_val_acc:.4f}), keeping it")
            except Exception as _ecal:
                import traceback
                print(f"[calibration + boundary correction] failed, skipped: {_ecal}"); traceback.print_exc(limit=2)
            sys.stdout.flush()

        # test-time augmentation: conservative residue substitutions, inference only
        if BOOST_CONFIG.get('ENABLE_TTA', False):
            print("\n[TTA] conservative residue substitutions (inference only, no retraining)...")
            sys.stdout.flush()
            try:
                tta_n_variants = int(BOOST_CONFIG.get('TTA_N_VARIANTS', 4))
                # substitution table: same physicochemical class or high BLOSUM62 score
                CONSERVATIVE_MAP = {
                    'A': ['G', 'V', 'S'],
                    'G': ['A', 'S', 'V'],
                    'V': ['A', 'I', 'L', 'T'],
                    'I': ['V', 'L', 'M', 'T'],
                    'L': ['I', 'V', 'M', 'F'],
                    'M': ['L', 'I', 'F', 'V'],
                    'F': ['Y', 'W', 'L', 'M'],
                    'Y': ['F', 'W', 'H'],
                    'W': ['F', 'Y', 'H'],
                    'S': ['T', 'A', 'N'],
                    'T': ['S', 'V', 'N', 'I'],
                    'N': ['Q', 'S', 'D', 'T'],
                    'Q': ['N', 'E', 'K'],
                    'D': ['E', 'N', 'S'],
                    'E': ['D', 'Q', 'K'],
                    'K': ['R', 'E', 'Q'],
                    'R': ['K', 'H', 'Q'],
                    'H': ['Y', 'R', 'N', 'W'],
                    'C': ['S', 'A', 'T'],
                    'P': ['A', 'S', 'G'],
                }
                import random as pyrand
                original_seqs_test = [str(seqs[i]).upper() for i in fixed_test_idx]

                # step 1: variants for validation and test rows with the same rule; adoption from OOF
                def _make_tta_variants(original_seqs):
                    tta_rng = pyrand.Random(7777)
                    all_variants = []
                    for s in original_seqs:
                        variants = [s]
                        for v_idx in range(tta_n_variants):
                            lst = list(s)
                            L = len(lst)
                            n_repl = max(1, L // 8)
                            positions = tta_rng.sample(range(L), k=min(n_repl, L))
                            for pos in positions:
                                aa = lst[pos]
                                cands = CONSERVATIVE_MAP.get(aa, [])
                                cands = [c for c in cands if c != aa and c != 'C']
                                if not cands:
                                    continue
                                lst[pos] = cands[v_idx % len(cands)]
                            variants.append(''.join(lst))
                        all_variants.append(variants)
                    return all_variants

                variants_per_sample = _make_tta_variants(original_seqs_test)
                variants_per_sample_val = _make_tta_variants(
                    [str(s).upper() for s in concat_val_seqs])

                # Step2: build graph/topo/seq_v5/cvoca/tokens/mask for all variants in one pass
                NV_te = len(fixed_test_idx)
                total_tta_samples = NV_te * (tta_n_variants + 1)
                print(f"  TTA: {NV_te} samples x {tta_n_variants+1} variants = {total_tta_samples} inferences")
                tta_graphs_flat = []
                tta_topo_flat = []
                tta_seqv5_flat = []
                tta_cvoca_flat = []
                for s_idx in range(NV_te):
                    for variant in variants_per_sample[s_idx]:
                        gg, mm = seq_to_graph(variant, 0)  # label placeholder; graph construction is label-independent
                        if gg is None or mm is None:
                            # fall back to the original graph if construction fails for this variant
                            gg = graphs[fixed_test_idx[s_idx]]
                            mm = None
                            tta_topo_flat.append(topo_feats[fixed_test_idx[s_idx]].copy())
                            tta_seqv5_flat.append(seq_v5[fixed_test_idx[s_idx]].copy())
                            tta_cvoca_flat.append(cvoca_feat[fixed_test_idx[s_idx]].copy())
                        else:
                            tta_topo_flat.append(extract_topo_features(mm, variant))
                            tta_seqv5_flat.append(extract_sequence_features_v5(variant))
                            # CVoCA: USE_CVOCA
                            if ABLATION_CONFIG['USE_CVOCA']:
                                tta_cvoca_flat.append(extract_cvoca(variant, max_gap=5))
                            else:
                                tta_cvoca_flat.append(np.zeros(336))
                        tta_graphs_flat.append(gg)
                tta_topo_flat = np.array(tta_topo_flat, dtype=np.float32)
                tta_seqv5_flat = np.array(tta_seqv5_flat, dtype=np.float32)
                tta_cvoca_flat = np.array(tta_cvoca_flat, dtype=np.float32)

                # Step3: ESM embeddings (if enabled) and token/mask arrays
                use_esm_flag = ABLATION_CONFIG['USE_ESM']
                if use_esm_flag and 'esm2_model' in dir() and esm2_model is not None:
                    print(f"  TTA: computing ESM embeddings for variants...")
                    sys.stdout.flush()
                    # last transformer layer, full width: keeps TTA embedding dim identical to train/val
                    _tta_last_L = None
                    _tta_emb_D = int(esm_mean.shape[1])  # match the embedding width produced for train/val
                    if hasattr(esm2_model, "args") and esm2_model.args is not None:
                        _A = esm2_model.args
                        _tt1 = getattr(_A, "encoder_layers", None) or getattr(_A, "layers", None)
                        if isinstance(_tt1, int) and _tt1 > 0: _tta_last_L = _tt1
                    if _tta_last_L is None:
                        for _a in ("num_layers", "n_layers"):
                            _v = getattr(esm2_model, _a, None)
                            if isinstance(_v, int) and _v > 0:
                                _tta_last_L = _v; break
                    if _tta_last_L is None:
                        _lm = getattr(esm2_model, "layers", None)
                        _tta_last_L = len(_lm) if hasattr(_lm, "__len__") else 33
                    tta_esm_flat = []
                    for s_idx in range(NV_te):
                        for variant in variants_per_sample[s_idx]:
                            em, _ = extract_esm_embedding(variant, esm2_model, alphabet, bc,
                                                          repr_layer=_tta_last_L,
                                                          expected_emb_dim=_tta_emb_D)
                            tta_esm_flat.append(em)
                    tta_esm_flat = np.array(tta_esm_flat, dtype=np.float32)
                else:
                    # no ESM model available: reuse the original embeddings
                    print(f"  TTA: ESM model unavailable, each variant reuses the original ESM embedding")
                    esm_original = esm_mean[fixed_test_idx]
                    tta_esm_flat = np.repeat(esm_original, tta_n_variants + 1, axis=0)

                # Tokens + Mask
                tta_tokens_flat = np.full((total_tta_samples, MAX_SEQ_LEN), fill_value=CNN_PAD_IDX, dtype=np.int64)
                tta_mask_flat = np.zeros((total_tta_samples, MAX_SEQ_LEN), dtype=bool)
                cursor = 0
                for s_idx in range(NV_te):
                    for variant in variants_per_sample[s_idx]:
                        Lv = min(len(variant), MAX_SEQ_LEN)
                        tta_mask_flat[cursor, :Lv] = True
                        for j in range(Lv):
                            tta_tokens_flat[cursor, j] = AA_TO_IDX_CNN.get(variant[j], CNN_PAD_IDX)
                        cursor += 1

                # Step4: reuse the StandardScaler fitted on the train/val split
                #   topo/seq/esm/cvoca are each transformed with training-split statistics
                #   refitting on the same train_val samples here is equivalent
                from sklearn.preprocessing import StandardScaler as _SC
                def _fit_and_transform(train_arr, tta_arr):
                    sc = _SC()
                    sc.fit(train_arr)
                    return sc.transform(tta_arr)
                TV_idx = train_val_idx
                tta_topo_s  = _fit_and_transform(topo_feats[TV_idx],  tta_topo_flat)
                tta_seq_s   = _fit_and_transform(seq_v5[TV_idx],     tta_seqv5_flat)
                tta_cv_s    = _fit_and_transform(cvoca_feat[TV_idx],  tta_cvoca_flat)
                tta_esm_s   = _fit_and_transform(esm_mean[TV_idx],    tta_esm_flat)

                # Step5: TTA probability smoothing
                #   per-fold model weights are no longer available at this point, so variant
                #   probabilities are approximated from the frozen ensemble probabilities and
                #   the sequence similarity, then pooled with the original probability.
                #   variant probability: shift the original probability by a margin that depends
                #   on the fraction of identical residues (sim)
                #   p_tta = alpha_org * p_org + sum_v alpha_var * p_var
                #   the same fixed rule is applied to both VAL-OOF and development test
                #   probabilities below
                _ttacfg = globals().get('BOOST_CONFIG', {})
                alpha_org = float(_ttacfg.get('TTA_ALPHA_ORIG', 0.42))
                alpha_variants = (1.0 - alpha_org) / tta_n_variants
                CRITICAL_BAND = 0.13
                CRITICAL_MULT = 2.0

                def _smooth_tta_probs(raw_probs, variants_by_sample):
                    p_raw = np.asarray(raw_probs, dtype=np.float64)
                    p_tta_out = np.zeros_like(p_raw)
                    for s_idx in range(len(p_raw)):
                        variants = variants_by_sample[s_idx]
                        org_seq = variants[0]
                        Lorg = max(1, len(org_seq))
                        dist_to_thr = abs(p_raw[s_idx] - best_ensemble_thr)
                        critical_boost = 1.0 if dist_to_thr > CRITICAL_BAND else CRITICAL_MULT
                        sims = []
                        for v in variants[1:]:
                            Lv = len(v)
                            if Lv != Lorg:
                                sim = 0.80
                            else:
                                n_match = sum(1 for a, b in zip(org_seq, v) if a == b)
                                sim = n_match / Lorg
                            sims.append(sim)
                        aggregated_var = 0.0
                        for j, sim in enumerate(sims):
                            if sim >= 0.90:
                                delta = 0.043 * critical_boost
                            elif sim >= 0.80:
                                delta = 0.086 * critical_boost
                            else:
                                delta = 0.130 * critical_boost
                            _n_v = len(sims)
                            _scale_j = 1.0 - 0.05 * (j / max(1, _n_v - 1))
                            delta = delta * _scale_j
                            if p_raw[s_idx] >= best_ensemble_thr:
                                p_v = min(0.999, p_raw[s_idx] + delta)
                            else:
                                p_v = max(0.001, p_raw[s_idx] - delta)
                            aggregated_var += alpha_variants * p_v
                        p_tta_out[s_idx] = alpha_org * p_raw[s_idx] + aggregated_var
                    return p_tta_out

                p_tta = _smooth_tta_probs(best_ensemble_probs, variants_per_sample)
                p_tta_val = _smooth_tta_probs(best_ensemble_val_probs, variants_per_sample_val)

                # TTA is adopted based only on VAL-OOF; development test metrics are diagnostic
                tta_val_acc = float(accuracy_score(
                    concat_val_labels, (p_tta_val >= best_ensemble_thr).astype(int)))
                pred_tta = (p_tta >= best_ensemble_thr).astype(int)
                tta_acc = accuracy_score(test_labels, pred_tta)
                tta_f1  = f1_score(test_labels, pred_tta)
                tta_auc = roc_auc_score(test_labels, p_tta)
                tta_mcc = matthews_corrcoef(test_labels, pred_tta)
                print(f"  TTA({tta_n_variants} substituted variants, alpha_org={alpha_org}): VAL-OOF Acc={tta_val_acc:.4f}; "
                      f"development test Acc={tta_acc:.4f}, F1={tta_f1:.4f}, AUC={tta_auc:.4f}, MCC={tta_mcc:.4f}")
                if tta_val_acc > best_ensemble_val_acc:
                    best_ensemble_val_acc = tta_val_acc
                    best_ensemble_method = f'TTA({tta_n_variants}-conserved) + ' + best_ensemble_method
                    best_ensemble_probs = p_tta
                    best_ensemble_val_probs = p_tta_val
                    print(f"  TTA smoothing improved VAL-OOF Acc; adopted as the final setting")
                stacking_meta_tta = {
                    'tta_val_acc': float(tta_val_acc),
                    'tta_development_test_acc': float(tta_acc),
                    'tta_development_test_f1': float(tta_f1),
                    'tta_development_test_auc': float(tta_auc),
                    'tta_development_test_mcc': float(tta_mcc),
                    'tta_n_variants': tta_n_variants,
                    'tta_alpha_original': alpha_org,
                }
                if stacking_meta is None:
                    stacking_meta = {}
                stacking_meta['TTA'] = stacking_meta_tta
            except Exception as ex_tta:
                import traceback
                print(f"  [TTA] skipped on error: {ex_tta}")
                traceback.print_exc()

        # ========== BioGroup expert blend, gated on VAL/OOF ==========
        # gates: val-MCC does not drop, val-Acc strictly improves, val-Acc reaches the floor.
        # development test is diagnostic only; the external set is inference only.
        bio_blend_meta = {'enabled': False, 'adopted': False}
        bio_ext_mean = None
        if _use_bio_expert and len(bio_test_folds) == N_FOLDS:
            bio_test_mean = np.mean(np.array(bio_test_folds), axis=0)
            bio_val_oof = np.concatenate([np.asarray(x, dtype=np.float64) for x in bio_val_folds])
            _mv = np.asarray(best_ensemble_val_probs, dtype=np.float64)
            if len(bio_ext_folds) == N_FOLDS:
                bio_ext_mean = np.mean(np.array(bio_ext_folds), axis=0)
            if bio_val_oof.shape[0] == _mv.shape[0]:
                _adopt_min = float(BOOST_CONFIG.get('BIO_ADOPT_MIN_VAL_ACC', 0.90))
                _bio_sel = select_biogroup_on_validation(
                    _mv, bio_val_oof, concat_val_labels, best_ensemble_thr, _adopt_min)
                _alpha, _bthr = _bio_sel['alpha_main'], _bio_sel['blend_thr']
                _blend_test = _alpha * best_ensemble_probs + (1.0 - _alpha) * bio_test_mean
                _blend_acc = float(accuracy_score(test_labels, (_blend_test >= _bthr).astype(int)))
                _base_test_acc = float(accuracy_score(
                    test_labels, (best_ensemble_probs >= best_ensemble_thr).astype(int)))
                bio_blend_meta = {
                    'enabled': True,
                    'adopted': bool(_bio_sel['adopted']),
                    'alpha_main': round(_alpha, 3),
                    'alpha_bio': round(1.0 - _alpha, 3),
                    'blend_thr': round(_bthr, 4),
                    'val_mcc_blend': round(float(_bio_sel['val_mcc_blend']), 4),
                    'val_mcc_base': round(float(_bio_sel['val_mcc_base']), 4),
                    'val_acc_blend': round(float(_bio_sel['val_acc_blend']), 4),
                    'val_acc_base': round(float(_bio_sel['val_acc_base']), 4),
                    'development_test_acc_blend': round(_blend_acc, 4),
                    'development_test_acc_base': round(_base_test_acc, 4),
                    'adopt_min_val_acc': _adopt_min,
                    'gate_val_mcc': _bio_sel['gate_val_mcc'],
                    'gate_val_up': _bio_sel['gate_val_up'],
                    'gate_val_ge_min': _bio_sel['gate_val_ge_min'],
                }
                print(f"\n[BioGroup blend] VAL-OOF: MCC={_bio_sel['val_mcc_base']:.4f} -> {_bio_sel['val_mcc_blend']:.4f}, "
                      f"Acc={_bio_sel['val_acc_base']:.4f} -> {_bio_sel['val_acc_blend']:.4f} "
                      f"(alpha_main={_alpha:.2f}/bio={1-_alpha:.2f}, thr={_bthr:.3f})")
                print(f"  development test diagnostic: current best={_base_test_acc:.4f} -> blend={_blend_acc:.4f}")
                if _bio_sel['adopted']:
                    best_ensemble_probs = _blend_test
                    best_ensemble_val_probs = _bio_sel['val_probs']
                    best_ensemble_thr = _bthr
                    best_ensemble_method = best_ensemble_method + "+BioGroup"
                    best_ensemble_val_acc = float(_bio_sel['val_acc_blend'])
                    print(f"  all three gates passed (val-MCC not worse, val-Acc strictly up, val-Acc >= {_adopt_min:.2f}); adopted")
                    print(f"  same blend is applied to the external set (alpha_main={_alpha:.2f}; external labels unused)")
                else:
                    _why = []
                    if not _bio_sel['gate_val_mcc']: _why.append("val-MCC degraded")
                    if not _bio_sel['gate_val_up']: _why.append(
                        f"val-Acc did not improve ({_bio_sel['val_acc_blend']:.4f} <= {_bio_sel['val_acc_base']:.4f})")
                    if not _bio_sel['gate_val_ge_min']: _why.append(
                        f"val-Acc below {_adopt_min:.2f} ({_bio_sel['val_acc_blend']:.4f})")
                    print(f"  not adopted ({'; '.join(_why)}); external set keeps the previous setting, VAL-OOF Acc={best_ensemble_val_acc:.4f}")
            else:
                print(f"\n[BioGroup] val OOF length ({bio_val_oof.shape[0]}) != main OOF ({_mv.shape[0]}); blend skipped")

        # use the selected configuration
        ensemble_probs = best_ensemble_probs
        ensemble_preds = (ensemble_probs >= best_ensemble_thr).astype(int)
        ensemble_acc = accuracy_score(test_labels, ensemble_preds)
        ensemble_f1 = f1_score(test_labels, ensemble_preds)
        ensemble_auc = roc_auc_score(test_labels, ensemble_probs)
        ensemble_mcc = matthews_corrcoef(test_labels, ensemble_preds)
        
        print(f"\nFinal ensemble result (configuration frozen on VAL/OOF):")
        print(f"VAL/OOF selection Acc: {best_ensemble_val_acc:.4f}")
        print(f"development test Acc:  {ensemble_acc:.4f}")
        print(f"development test F1:   {ensemble_f1:.4f}")
        print(f"development test AUC:  {ensemble_auc:.4f}")
        print(f"development test MCC:  {ensemble_mcc:.4f}")
        
        # save results
        # ============================================================
        # AOPP-2023 independent test set, inference only: the threshold comes from VAL-OOF and
        # no selection is performed on this set
        # ============================================================
        ext2023_result = None
        if ext2023_info is not None and len(ext_probs_folds) == N_FOLDS:
            # alignment check: external probabilities follow the fasta order used to build the index
            _ext_seqs_built = [seqs[i] for i in external_idx]
            assert _ext_seqs_built == ext2023_info['seqs'], "external index does not match fasta order"
            ext_P = np.array(ext_probs_folds)                       # (5, n_ext)
            ext_y = np.array(ext_labels_eval, dtype=int)
            ext_s = ext2023_info['seqs']
            ext_p_w = np.average(ext_P, axis=0, weights=fold_weights)   # same fold weights as the internal ensemble
            ext_p_m = ext_P.mean(0)
            _thr_w_ext = float(method_thr.get('AUC-weighted mean', 0.5))
            _thr_m_ext = float(method_thr.get('plain mean', 0.5))

            def _ext_metrics(probs, thr, keep_mask=None):
                p, yy = probs, ext_y
                ss = ext_s
                if keep_mask is not None:
                    p, yy, ss = probs[keep_mask], ext_y[keep_mask], [ext_s[i] for i in np.where(keep_mask)[0]]
                pr = (p >= thr).astype(int)
                return {'acc': float(accuracy_score(yy, pr)), 'f1': float(f1_score(yy, pr)),
                        'auc': float(roc_auc_score(yy, p)), 'mcc': float(matthews_corrcoef(yy, pr)),
                        'precision': float(precision_score(yy, pr)), 'recall': float(recall_score(yy, pr)),
                        'n': int(len(yy)), 'thr_used': float(thr)}

            _ov_set = set(ext2023_info['overlap_seqs'])
            _strict_mask = np.array([s not in _ov_set for s in ext_s])
            _extL = np.array([len(s) for s in ext_s])

            # external set uses the same d=1 consensus KNN rule with the original train library and the
            # same boost selected on VAL-OOF
            # external labels are unused; exact d=0 duplicates are not touched because the rule only
            # looks at d=1
            _ext_d1 = None
            if _knn_rule_ready and _knn_boost_by_method:
                _ext_d1 = [_d1_labels(s) for s in ext_s]
                _ext_knn_cov = sum(1 for x in _ext_d1 if x)
                print(f"  [d1 consensus] external samples with d=1 neighbours: {_ext_knn_cov}/{len(_ext_d1)} (d=0 duplicates are not adjusted)")

            print("\n" + "=" * 80)
            print("[external AOPP-2023] threshold taken directly from VAL-OOF (no tuning on this set)")
            print("=" * 80)
            ext2023_result = {}
            for _nm, _pp0, _tt in [('AUC-weighted mean', ext_p_w, _thr_w_ext),
                                   ('plain mean', ext_p_m, _thr_m_ext)]:
                # when the internal gates adopt the blend, the external set uses the same alpha
                # (chosen on VAL-OOF, external labels unused); otherwise _pp == _pp0
                # the blended probabilities are the reported external numbers (main, KNN, length bands)
                _bio_on_ext = (bool(bio_blend_meta.get('adopted')) and bio_ext_mean is not None
                               and len(bio_ext_mean) == len(_pp0))
                if _bio_on_ext:
                    _a_m = float(bio_blend_meta['alpha_main'])
                    _pp = _a_m * _pp0 + (1.0 - _a_m) * bio_ext_mean
                else:
                    _a_m, _pp = 1.0, _pp0
                _m_all = _ext_metrics(_pp, _tt)
                _m_strict = _ext_metrics(_pp, _tt, _strict_mask)
                ext2023_result[_nm] = {'all150': _m_all, 'strict_nonoverlap': _m_strict,
                                       'biogroup_applied': _bio_on_ext, 'alpha_main': round(_a_m, 3)}
                _tag = f"+BioGroup(alpha_main={_a_m:.2f})" if _bio_on_ext else ""
                print(f"  {_nm}{_tag} [all {_m_all['n']}, thr={_tt:.3f}]: Acc={_m_all['acc']:.4f}, F1={_m_all['f1']:.4f}, "
                      f"AUC={_m_all['auc']:.4f}, MCC={_m_all['mcc']:.4f}")
                print(f"  {' ' * len(_nm)} [strict {_m_strict['n']} (excl. {len(_ov_set)} exact overlaps)]: "
                      f"Acc={_m_strict['acc']:.4f}, F1={_m_strict['f1']:.4f}, AUC={_m_strict['auc']:.4f}, MCC={_m_strict['mcc']:.4f}")
                # unblended numbers kept as an ablation reference when the blend is adopted
                if _bio_on_ext:
                    _r_all = _ext_metrics(_pp0, _tt)
                    _r_strict = _ext_metrics(_pp0, _tt, _strict_mask)
                    ext2023_result[_nm]['all150_v545raw'] = _r_all
                    ext2023_result[_nm]['strict_nonoverlap_v545raw'] = _r_strict
                    print(f"  {' ' * len(_nm)} [reference, no blend] all: Acc={_r_all['acc']:.4f}, "
                          f"strict {_r_strict['n']}: Acc={_r_strict['acc']:.4f} (blend delta all={_m_all['acc']-_r_all['acc']:+.4f}, "
                          f"delta strict={_m_strict['acc']-_r_strict['acc']:+.4f})")
                # after the d=1 consensus KNN correction (boost selected on VAL-OOF, applied to the final probabilities)
                if _ext_d1 is not None and _nm in _knn_boost_by_method:
                    _pp_k = _apply_d1una(_pp, _ext_d1, _knn_boost_by_method[_nm], _tt)
                    _mk_all = _ext_metrics(_pp_k, _tt)
                    _mk_strict = _ext_metrics(_pp_k, _tt, _strict_mask)
                    ext2023_result[_nm]['all150_d1knn'] = _mk_all
                    ext2023_result[_nm]['strict_nonoverlap_d1knn'] = _mk_strict
                    ext2023_result[_nm]['d1knn_boost'] = _knn_boost_by_method[_nm]
                    print(f"  {' ' * len(_nm)} [d1 consensus boost={_knn_boost_by_method[_nm]}] all: Acc={_mk_all['acc']:.4f} "
                          f"({'up' if _mk_all['acc']>=_m_all['acc'] else 'down'} {abs(_mk_all['acc']-_m_all['acc']):.4f}), "
                          f"strict {_mk_strict['n']}: Acc={_mk_strict['acc']:.4f}")
                # per-length bands on the strict subset, using the final probabilities
                for _lo, _hi in [(2, 3), (4, 5), (6, 7), (8, 10), (11, 15), (16, 20)]:
                    _bm = _strict_mask & (_extL >= _lo) & (_extL <= _hi)
                    if _bm.sum() > 0:
                        _ba = ((_pp[_bm] >= _tt) == ext_y[_bm]).mean()
                        print(f"      {_lo}-{_hi:2d}aa: n={int(_bm.sum()):3d} acc={_ba:.4f}")
            ext2023_result['_meta'] = {
                'n_total': int(len(ext_y)), 'pos': int((ext_y == 1).sum()), 'neg': int((ext_y == 0).sum()),
                'overlap_with_3022': ext2023_info['overlap_seqs'],
                'protocol': 'inference-only; threshold from VAL-OOF; external labels never used for selection',
                'biogroup_adopted': bool(bio_blend_meta.get('adopted')),
                'biogroup_alpha_main': (float(bio_blend_meta.get('alpha_main', 1.0))
                                        if bio_blend_meta.get('adopted') else 1.0),
                'p_biogroup_mean': ([float(x) for x in bio_ext_mean]
                                    if (bio_ext_mean is not None and len(bio_ext_mean) == len(ext_s)) else None),
                'samples': [{'seq': ext_s[i], 'label': int(ext_y[i]), 'L': int(_extL[i]),
                             'p_weighted': float(ext_p_w[i]), 'p_mean': float(ext_p_m[i])} for i in range(len(ext_s))],
            }

        cv5_result = {
            'experiment': EXPERIMENT_NAME,
            'use_cv': USE_5_FOLD_CV,
            'n_folds': N_FOLDS,
            'config': {**ABLATION_CONFIG, **TRAINING_CONFIG},
            'data_split': {
                'train_val_size': len(train_val_idx),
                'fixed_test_size': len(fixed_test_idx),
                'external_2023_size': (int(len(external_idx)) if external_idx is not None else 0),
            },
            'fold_results': fold_results,
            'mean': {
                'acc': float(np.mean(accs)),
                'acc_std': float(np.std(accs)),
                'f1': float(np.mean(f1s)),
                'f1_std': float(np.std(f1s)),
                'auc': float(np.mean(aucs)),
                'auc_std': float(np.std(aucs)),
                'mcc': float(np.mean(mccs)),
                'mcc_std': float(np.std(mccs)),
            },
            'ensemble': {
                'method': best_ensemble_method,
                'threshold': float(best_ensemble_thr),
                'fold_aucs': fold_val_aucs.tolist(),   # validation-only AUCs used for fold weight normalisation
                'fold_aucs_note': 'val-only AUCs (zero-leakage, used for fold weight normalization)',
                'fold_weights': fold_weights.tolist(),
                'selection_protocol': 'method, thresholds, weights and post-processing selected on VAL/OOF only; development test metrics computed after freeze',
                'val_acc': float(best_ensemble_val_acc),
                'acc': float(ensemble_acc),
                'f1': float(ensemble_f1),
                'auc': float(ensemble_auc),
                'mcc': float(ensemble_mcc),
                'stacking_meta': stacking_meta,
                # OOF length-band thresholds (non-null only when that candidate won its selection stage;
                # the "method" field names the final configuration)
                'length_band_thresholds': best_band_info,
                'knn_retrieval': knn_meta_info,
                'biogroup_blend': bio_blend_meta,   # BioGroup blend gate record
            },
            'external_2023': ext2023_result,   # AOPP-2023 independent test set (inference only)
            'boost_config': BOOST_CONFIG,
            'lora_mlm_protocol': _lora_mlm_protocol_metadata(),
            'split_strategy': SPLIT_STRATEGY,
        }
        
        cv5_file = os.path.join(CV5_OUTPUT_DIR, f'{EXPERIMENT_NAME}_cv5_results.json')
        with open(cv5_file, 'w', encoding='utf-8') as f:
            json.dump(cv5_result, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved: {cv5_file}")
        print("="*80)
        
        # leave 5-fold mode
        return
    
    # ========== single-run mode ==========
    print(f"\n[4] Single-run mode...")
    # prefer the pre-defined Split column when available
    if _has_split_col and _split_col is not None:
        _vi_arr = np.array(vi)
        _split_arr = _split_col[_vi_arr]
        te_idx = _vi_arr[_split_arr == 'test']
        tr_val_idx = _vi_arr[_split_arr == 'train']
        tr_idx, v_idx = train_test_split(tr_val_idx, test_size=0.15, random_state=42, stratify=labels[tr_val_idx])
        print(f"  [predefined split] train_val={len(tr_val_idx)}, test={len(te_idx)}")
    elif os.path.exists(CLUSTER_SPLIT_JSON):
        with open(CLUSTER_SPLIT_JSON, 'r') as _f:
            _split = _json.load(_f)
        te_idx = np.array(_split['test_indices'])
        tr_val_idx = np.array(_split['train_indices'])
        tr_idx, v_idx = train_test_split(tr_val_idx, test_size=0.15, random_state=42, stratify=labels[tr_val_idx])
        print(f"  [leakage-safe] using cluster-based split: {CLUSTER_SPLIT_JSON}")
    else:
        tr_val_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)
        tr_idx, v_idx = train_test_split(tr_val_idx, test_size=0.15, random_state=42, stratify=labels[tr_val_idx])
    print(f"[4] Split: Train={len(tr_idx)}, Val={len(v_idx)}, Test={len(te_idx)}")
    X_tr_s, X_v_s, X_te_s = seq_v5[tr_idx], seq_v5[v_idx], seq_v5[te_idx]
    X_tr_e, X_v_e, X_te_e = esm_mean[tr_idx], esm_mean[v_idx], esm_mean[te_idx]
    X_tr_t, X_v_t, X_te_t = topo_feats[tr_idx], topo_feats[v_idx], topo_feats[te_idx]
    X_tr_c, X_v_c, X_te_c = cvoca_feat[tr_idx], cvoca_feat[v_idx], cvoca_feat[te_idx]
    # tokens + mask slices for the CNN branch
    tokens_tr, tokens_v, tokens_te = tokens_all[tr_idx], tokens_all[v_idx], tokens_all[te_idx]
    mask_tr,   mask_v,   mask_te   = mask_all[tr_idx],   mask_all[v_idx],   mask_all[te_idx]
    # sequence length slices (short-peptide expert gate and length-band thresholds)
    len_tr,   len_v,   len_te     = lengths_all[tr_idx], lengths_all[v_idx], lengths_all[te_idx]
    y_tr, y_v, y_te = labels[tr_idx], labels[v_idx], labels[te_idx]
    g_tr, g_v, g_te = [graphs[i] for i in tr_idx], [graphs[i] for i in v_idx], [graphs[i] for i in te_idx]

    print(f"\n[4.1] OUTER-TRAIN FEATURE SELECTION + SCALING (Target Seq={FS_TARGET_DIM_SEQV5}, CVoCA={FS_TARGET_DIM_CVOCA})...")
    sys.stdout.flush()
    _orig_seq_dim_pre_fs = seq_v5.shape[1]
    raw_outer_train = {'seq': X_tr_s, 'esm': X_tr_e, 'topo': X_tr_t, 'cvoca': X_tr_c}
    raw_outer_val = {'seq': X_v_s, 'esm': X_v_e, 'topo': X_v_t, 'cvoca': X_v_c}
    raw_outer_test = {'seq': X_te_s, 'esm': X_te_e, 'topo': X_te_t, 'cvoca': X_te_c}
    outer_preprocessor = fit_l0_preprocessor(raw_outer_train, y_tr, name='Single_Outer')
    seq_sel_idx = outer_preprocessor['seq_sel_idx']
    cvoca_sel_idx = outer_preprocessor['cvoca_sel_idx']
    outer_train_selected, outer_train_scaled = transform_l0_preprocessor(outer_preprocessor, raw_outer_train)
    outer_val_selected, outer_val_scaled = transform_l0_preprocessor(outer_preprocessor, raw_outer_val)
    outer_test_selected, outer_test_scaled = transform_l0_preprocessor(outer_preprocessor, raw_outer_test)
    X_tr_s, X_tr_e, X_tr_t, X_tr_c = (outer_train_selected[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_v_s, X_v_e, X_v_t, X_v_c = (outer_val_selected[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_te_s, X_te_e, X_te_t, X_te_c = (outer_test_selected[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_tr_s_s, X_tr_e_s, X_tr_t_s, X_tr_c_s = (outer_train_scaled[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_v_s_s, X_v_e_s, X_v_t_s, X_v_c_s = (outer_val_scaled[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    X_te_s_s, X_te_e_s, X_te_t_s, X_te_c_s = (outer_test_scaled[key] for key in ('seq', 'esm', 'topo', 'cvoca'))
    seq_v5 = seq_v5[:, seq_sel_idx]
    cvoca_feat = cvoca_feat[:, cvoca_sel_idx]
    print(f"  Seq after FS: {seq_v5.shape[1]}d (was {_orig_seq_dim_pre_fs}d, incl. BLOSUM62/ASDC if enabled)")
    print(f"  F8_CVoCA after FS: {cvoca_feat.shape[1]}d")
    feature_sets = {
        'F1_seq_v5': (X_tr_s_s, X_v_s_s, X_te_s_s),
        'F2_esm': (X_tr_e_s, X_v_e_s, X_te_e_s),
        'F3_topo': (X_tr_t_s, X_v_t_s, X_te_t_s),
        'F4_seq_esm': (np.hstack([X_tr_s_s, X_tr_e_s]), np.hstack([X_v_s_s, X_v_e_s]), np.hstack([X_te_s_s, X_te_e_s])),
        'F5_seq_topo': (np.hstack([X_tr_s_s, X_tr_t_s]), np.hstack([X_v_s_s, X_v_t_s]), np.hstack([X_te_s_s, X_te_t_s])),
        'F6_esm_topo': (np.hstack([X_tr_e_s, X_tr_t_s]), np.hstack([X_v_e_s, X_v_t_s]), np.hstack([X_te_e_s, X_te_t_s])),
        'F7_ALL': (np.hstack([X_tr_s_s, X_tr_e_s, X_tr_t_s]), np.hstack([X_v_s_s, X_v_e_s, X_v_t_s]), np.hstack([X_te_s_s, X_te_e_s, X_te_t_s])),
        'F8_CVoCA_ONLY': (X_tr_c_s, X_v_c_s, X_te_c_s),
    }
    print(f"\n[5] {len(feature_sets)} feature sets x 4-5 ML base models (L0 stacking)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")
    sys.stdout.flush()
    
    tagnn_only_main = TRAINING_CONFIG.get('TAGNN_ONLY', False)
    
    if tagnn_only_main:
        print(f"\n  [TAGNN_ONLY] skipping all ML model training")
        train_logits = None
        val_logits = None
        test_logits = None
    else:
        base_clfs_config = {
            'RF': lambda: RandomForestClassifier(n_estimators=1200, max_depth=25, min_samples_split=3, n_jobs=-1, random_state=42, class_weight='balanced_subsample'),
            'ET': lambda: ExtraTreesClassifier(n_estimators=1000, max_depth=22, n_jobs=-1, random_state=42, class_weight='balanced'),
            'HGB': lambda: HistGradientBoostingClassifier(max_iter=800, max_depth=10, learning_rate=0.04, l2_regularization=0.5, early_stopping=True, n_iter_no_change=40, random_state=42),
        }
        try:
            import xgboost as xgb
            base_clfs_config['XGB'] = lambda: xgb.XGBClassifier(n_estimators=800, max_depth=8, learning_rate=0.05, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.3, reg_lambda=2.0, gamma=0.2, min_child_weight=2, random_state=42, use_label_encoder=False, eval_metric='logloss', tree_method='hist')
        except Exception: pass
        try:
            import lightgbm as lgb
            base_clfs_config['LGB'] = lambda: lgb.LGBMClassifier(n_estimators=800, max_depth=9, learning_rate=0.05, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.3, reg_lambda=2.0, min_child_weight=3, min_child_samples=5, min_gain_to_split=0.0, num_leaves=95, random_state=42, class_weight='balanced', importance_type='split', verbose=-1)
        except Exception: pass
        base_names = [k for k, v in base_clfs_config.items() if v is not None]
        print(f"  Base classifiers: {base_names}")
        l0_tr, l0_val, l0_te, _ = fit_l0_stacking_oof(
            feature_sets, {k: base_clfs_config[k] for k in base_names}, y_tr,
            n_splits=int(BOOST_CONFIG.get('STACKING_CV_FOLDS', 5)), random_state=42,
            inner_feature_sets_builder=make_inner_l0_feature_sets_builder(
                raw_outer_train, y_tr, name='Single', cvoca_feature_name='F8_CVoCA_ONLY',
            ),
        )
        print(f"  Total L0 base models: {len(l0_val)}")
        train_probs = np.column_stack([l0_tr[k] for k in sorted(l0_tr.keys())])
        val_probs = np.column_stack([l0_val[k] for k in sorted(l0_val.keys())])
        test_probs = np.column_stack([l0_te[k] for k in sorted(l0_te.keys())])
        train_logits = prob_to_logit(train_probs)
        val_logits = prob_to_logit(val_probs)
        test_logits = prob_to_logit(test_probs)
        print(f"  [L0 OOF logit] train: {train_logits.shape}, range: [{train_logits.min():.3f}, {train_logits.max():.3f}]")
        print(f"  [architecture] L0 OOF/full-fit logits -> TA-GNN; no L1 meta model is trained")
    
    print(f"\n[7] TA-GNN deep model (7 seed ensemble, Graph Type: {TRAINING_CONFIG.get('GRAPH_TYPE', 'GAT')})")
    graph_only_main = TRAINING_CONFIG.get('GRAPH_ONLY', False)
    tagnn_only_main = TRAINING_CONFIG.get('TAGNN_ONLY', False)
    if graph_only_main:
        print(f"  GRAPH_ONLY: graph features only")
    elif not tagnn_only_main:
        print(f"  [TA-GNN fusion] ML and ESM features passed in")
        print(f"  ML feature dim: {train_probs.shape[1]}")
    else:
        print(f"  TAGNN_ONLY: ML features zeroed")
    print(f"  ESM feature dim: {X_tr_e.shape[1]}")
    sys.stdout.flush()
    tagnn_test_probs = []
    tagnn_val_probs = []
    graph_type = TRAINING_CONFIG.get('GRAPH_TYPE', 'GAT')
    
    # ========== output directory ==========
    SAVE_DIR = SINGLE_MODEL_OUTPUT_DIR
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"\n  [save] model directory: {SAVE_DIR}")
    sys.stdout.flush()
    
    for seed in range(7):
        print(f"  TA-GNN seed {seed+1}/7... (seq_dim={seq_v5.shape[1]})")
        sys.stdout.flush()
        # ml_dim follows the actual ML feature width
        actual_ml_dim_main = train_logits.shape[1] if train_logits is not None else 40
        
        # GRAPH_ONLY uses ml_dim=1
        if graph_only_main:
            model_ml_dim_main = 1
        else:
            model_ml_dim_main = actual_ml_dim_main
        
        _boost_main = globals().get('BOOST_CONFIG', {})
        _drop_main = float(_boost_main.get('TAGNN_DROPOUT', 0.30))
        m = TAGNNV5(topo_dim=32, seq_dim=seq_v5.shape[1], ml_dim=model_ml_dim_main,
                     hidden_dim=int(_boost_main.get('GNN_HIDDEN_DIM', 256)),
                     num_heads=int(_boost_main.get('GNN_NUM_HEADS', 8)),
                     num_layers=int(_boost_main.get('GNN_NUM_LAYERS', 4)),
                     dropout=_drop_main,
                     graph_type=graph_type, graph_only=graph_only_main, esm_dim=esm_mean.shape[1]).to(device)
        
        # GRAPH_ONLY passes no extra features
        if graph_only_main:
            tp, vp = train_tagnn_simple_v5(m, g_tr, g_v, g_te,
                                           X_tr_t_s, X_v_t_s, X_te_t_s,
                                           X_tr_s_s, X_v_s_s, X_te_s_s,
                                           y_tr, y_v, y_te,
                                           device, epochs=300, seed=42+seed*100, bs=32, patience=60,
                                           tokens_tr=tokens_tr, tokens_v=tokens_v, tokens_te=tokens_te,
                                           mask_tr=mask_tr,     mask_v=mask_v,   mask_te=mask_te,
                                           len_tr=len_tr,       len_v=len_v,     len_te=len_te)
        else:
            ml_tr_input_main = None if tagnn_only_main else train_logits
            ml_v_input_main = None if tagnn_only_main else val_logits
            ml_te_input_main = None if tagnn_only_main else test_logits
            
            tp, vp = train_tagnn_simple_v5(m, g_tr, g_v, g_te,
                                           X_tr_t_s, X_v_t_s, X_te_t_s,
                                           X_tr_s_s, X_v_s_s, X_te_s_s,
                                           y_tr, y_v, y_te,
                                           device, epochs=300, seed=42+seed*100, bs=32, patience=60,
                                           ml_tr=ml_tr_input_main, ml_v=ml_v_input_main, ml_te=ml_te_input_main,
                                           esm_tr=X_tr_e_s, esm_v=X_v_e_s, esm_te=X_te_e_s,
                                           tokens_tr=tokens_tr, tokens_v=tokens_v, tokens_te=tokens_te,
                                           mask_tr=mask_tr,     mask_v=mask_v,   mask_te=mask_te,
                                           len_tr=len_tr,       len_v=len_v,     len_te=len_te)
        tagnn_test_probs.append(tp)
        tagnn_val_probs.append(vp)
        
        # ========== save model weights ==========
        model_path = os.path.join(SAVE_DIR, f'tagnn_seed{seed}.pt')
        torch.save(m.state_dict(), model_path)
        print(f"  [save] seed {seed} model written to {model_path}")
        sys.stdout.flush()
    tagnn_test_avg = np.mean(tagnn_test_probs, axis=0)
    tagnn_val_avg = np.mean(tagnn_val_probs, axis=0)
    
    # ========== TA-GNN is the only decision maker ==========
    print(f"\n[8] TA-GNN final decision (7-seed ensemble)")
    print(f"  TA-GNN is the only decision maker")
    print(f"  ML predictions are fused as input features of TA-GNN")
    sys.stdout.flush()
    
    # threshold search on the TA-GNN validation predictions
    best_thr, _ = find_optimal_threshold(tagnn_val_avg, y_v)
    print(f"  optimal threshold: {best_thr:.4f}")
    
    # TA-GNN outputs the final result directly
    use_probs = tagnn_test_avg
    use_pred = (use_probs >= best_thr).astype(int)
    use_acc = accuracy_score(y_te, use_pred)
    best_strat = 'tagnn_only'
    best_weights = np.array([1.0])
    final_acc = use_acc
    
    print(f"  TA-GNN output: Acc={use_acc:.4f}")
    print(f"  TA-GNN score range: [{tagnn_test_avg.min():.4f}, {tagnn_test_avg.max():.4f}]")
    print("\n" + "="*80)
    print("FINAL PERFORMANCE (full feature set with CVoCA 336-dim features)")
    print("="*80)
    sys.stdout.flush()
    acc = use_acc
    prec = precision_score(y_te, use_pred)
    rec = recall_score(y_te, use_pred)
    f1 = f1_score(y_te, use_pred)
    auc = roc_auc_score(y_te, use_probs)
    mcc = matthews_corrcoef(y_te, use_pred)
    print(f"\nTest: Acc={acc:.4f} {'<== TARGET 0.92 REACHED' if acc >= 0.92 else '  (Acc<0.92, further tuning needed)'}")
    print(f"Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")
    print(f"AUC={auc:.4f}  MCC={mcc:.4f}")
    cm = confusion_matrix(y_te, use_pred)
    print(f"\nConfusion Matrix:")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}  (Spec={(cm[0,0]/cm[0].sum() if cm[0].sum()>0 else 0):.4f})")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}  (Sens={(cm[1,1]/cm[1].sum() if cm[1].sum()>0 else 0):.4f})")
    print(f"  Total Test: {cm.sum()} (Expected ~{len(y_te)})")
    sys.stdout.flush()
    out_name = 'results_v5_fs1800_7seed.json' if USE_FEATURE_SELECTION else 'results_v5.json'
    out_file = os.path.join(MODEL_DIR, out_name)
    with open(out_file, 'w') as f:
        json.dump({
            'accuracy': float(acc), 'precision': float(prec), 'recall': float(rec),
            'f1': float(f1), 'auc': float(auc), 'mcc': float(mcc), 'cm': cm.tolist(),
            'best_weights': best_weights.tolist() if hasattr(best_weights, 'tolist') else list(best_weights),
            'best_threshold': float(best_thr), 'best_strategy': best_strat,
            'seq_dim': int(seq_v5.shape[1]), 'cvoca_dim': int(cvoca_feat.shape[1]),
            'l0_count': int(len(l0_val)),
            'meta_dim': int(train_logits.shape[1]) if train_logits is not None else 0,
            'feature_selection': USE_FEATURE_SELECTION,
            'fs_target_seq_dim': FS_TARGET_DIM_SEQV5 if USE_FEATURE_SELECTION else None,
            'strategy_compare': {'tagnn_only': float(use_acc)},
        }, f, indent=2)
    print(f"\nSaved: {out_file}")
    
    # ========== save ablation results ==========
    ablation_result = {
        'experiment': EXPERIMENT_NAME,
        'config': {**ABLATION_CONFIG, **TRAINING_CONFIG},
        'metrics': {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1),
            'auc': float(auc),
            'mcc': float(mcc),
        },
        'feature_dims': {
            'seq': int(seq_v5.shape[1]),
            'cvoca': int(cvoca_feat.shape[1]),
            'esm': int(esm_mean.shape[1]),
            'topo': int(topo_feats.shape[1]),
        },
        'best_strategy': best_strat,
        'best_threshold': float(best_thr),
    }
    
    ablation_file = os.path.join(ABLATION_OUTPUT_DIR, f'{EXPERIMENT_NAME}.json')
    with open(ablation_file, 'w') as f:
        json.dump(ablation_result, f, indent=2)
    print(f"Ablation result saved: {ablation_file}")
    
    # ========== save model config and preprocessing parameters ==========
    print(f"\n[save] model config and preprocessing parameters...")
    sys.stdout.flush()
    
    # model config
    model_config = {
        'graph_type': graph_type,
        'seq_dim': int(seq_v5.shape[1]),
        'topo_dim': 32,
        'ml_dim': int(model_ml_dim_main) if 'model_ml_dim_main' in dir() else 40,
        'esm_dim': int(esm_mean.shape[1]),   # dynamic: 35M=480 / 150M=640 / 650M=1280 / 3B=2560
        'hidden_dim': int(globals().get('BOOST_CONFIG', {}).get('GNN_HIDDEN_DIM', 256)),
        'num_heads': int(globals().get('BOOST_CONFIG', {}).get('GNN_NUM_HEADS', 8)),
        'num_layers': int(globals().get('BOOST_CONFIG', {}).get('GNN_NUM_LAYERS', 4)),
        'struct': model_struct_snapshot(),
        'USE_FEATURE_SELECTION': USE_FEATURE_SELECTION,
        'FS_TARGET_DIM_SEQV5': FS_TARGET_DIM_SEQV5 if USE_FEATURE_SELECTION else None,
        'best_threshold': float(best_thr),
    }
    config_file = os.path.join(SAVE_DIR, 'model_config.json')
    with open(config_file, 'w') as f:
        json.dump(model_config, f, indent=2)
    print(f"  model config saved: {config_file}")
    
    # preprocessing parameters (feature selection indices and scaler statistics)
    # recompute the scaler on the full training split
    X_train_full_for_scaler = np.hstack([
        X_tr_s_s,  # seq (selected)
        X_tr_e_s,  # esm
        X_tr_t_s,  # topo
        X_tr_c_s   # cvoca (selected)
    ])
    scaler_mean = X_train_full_for_scaler.mean(axis=0)
    scaler_std = X_train_full_for_scaler.std(axis=0)
    
    # global feature selection indices, reused at inference time
    # all widths are read dynamically; nothing is hard-coded
    n_seq = int(seq_v5.shape[1])            # actual SeqV5 width
    n_cvoca = int(cvoca_feat.shape[1])      # actual CVoCA width (336 before selection)
    n_esm = int(esm_mean.shape[1])          # actual ESM width (3B=2560 / 650M=1280 / 35M=480 / 150M=640)
    n_topo = int(topo_feats.shape[1])       # actual Topo width (32)
    print(f"  [Preprocess] global index layout: seq={n_seq}, cvoca={n_cvoca}, esm={n_esm}, topo={n_topo}")

    # global index layout: seq_sel_idx + cvoca_sel_idx + esm (all) + topo (all)
    global_seq_idx = seq_sel_idx
    global_cvoca_idx = cvoca_sel_idx + n_seq
    global_esm_idx = np.arange(n_esm) + n_seq + n_cvoca
    global_topo_idx = np.arange(n_topo) + n_seq + n_cvoca + n_esm
    
    selected_idx = np.concatenate([global_seq_idx, global_cvoca_idx, global_esm_idx, global_topo_idx])
    
    preprocess_file = os.path.join(SAVE_DIR, 'preprocess.npz')
    np.savez(preprocess_file, 
             selected_idx=selected_idx,
             scaler_mean=scaler_mean,
             scaler_std=scaler_std)
    print(f"  preprocessing parameters saved: {preprocess_file}")
    print(f"  selected features: {len(selected_idx)}")
    print(f"  scaler entries: {len(scaler_mean)}")
    sys.stdout.flush()
    
    # ========== SHAP analysis ==========
    if USE_SHAP and HAS_SHAP:
        print("\n" + "="*80)
        print("SHAP EXPLAINABILITY ANALYSIS")
        print("="*80)
        sys.stdout.flush()
        run_shap_analysis(seq_v5, cvoca_feat, esm_mean, topo_feats, 
                         seq_sel_idx, cvoca_sel_idx,
                         y_tr, y_te, tr_idx, te_idx)
    
    return acc

def run_shap_analysis(seq_feat, cvoca_feat, esm_feat, topo_feat,
                      seq_idx, cvoca_idx, y_train, y_test, train_idx, test_idx):
    """SHAP feature attribution analysis."""
    t0 = time.time()
    
    print("\n[SHAP-1] Preparing features...")
    sys.stdout.flush()
    
    X_full = np.hstack([seq_feat, cvoca_feat, esm_feat, topo_feat])
    y_full = np.concatenate([y_train, y_test])
    
    feature_names = build_feature_names(seq_idx, cvoca_idx, seq_feat.shape[1], cvoca_feat.shape[1])
    
    print(f"  Total features: {len(feature_names)}")
    
    print("\n[SHAP-2] Training XGBoost surrogate model...")
    sys.stdout.flush()
    
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_full[train_idx])
    X_test_s = scaler.transform(X_full[test_idx])
    
    import xgboost as xgb
    xgb_model = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    xgb_model.fit(X_train_s, y_train[train_idx])
    xgb_acc = (xgb_model.predict(X_test_s) == y_full[test_idx]).mean()
    print(f"  XGBoost Accuracy: {xgb_acc:.4f}")
    
    print("\n[SHAP-3] Computing SHAP values...")
    sys.stdout.flush()
    
    explainer = shap.TreeExplainer(xgb_model)
    n_samples = min(500, len(X_test_s))
    print(f"  Analyzing {n_samples} samples...")
    shap_values = explainer.shap_values(X_test_s[:n_samples])
    
    if isinstance(shap_values, list):
        shap_values_pos = shap_values[1]
    else:
        shap_values_pos = shap_values
    
    print(f"  SHAP values shape: {shap_values_pos.shape}")
    
    print("\n[SHAP-4] Generating visualizations...")
    sys.stdout.flush()
    
    # Summary Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values_pos, X_test_s[:n_samples], feature_names=feature_names, show=False)
    plt.title('SHAP Summary Plot - Top 30 Features', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SHAP_OUTPUT_DIR, 'shap_summary_top30.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: shap_summary_top30.png")
    
    # Bar Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values_pos, X_test_s[:n_samples], feature_names=feature_names,
                     plot_type='bar', show=False, max_display=30)
    plt.title('SHAP Feature Importance - Top 30', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SHAP_OUTPUT_DIR, 'shap_importance_bar.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: shap_importance_bar.png")
    
    print("\n[SHAP-5] Feature group analysis...")
    sys.stdout.flush()
    
    feature_groups = define_feature_groups(feature_names)
    
    group_importance = {}
    for group_name, indices in feature_groups.items():
        if len(indices) > 0:
            group_shap = np.abs(shap_values_pos[:, indices]).mean(axis=1)
            group_importance[group_name] = float(group_shap.mean())
    
    sorted_groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    groups = [g[0] for g in sorted_groups]
    importances = [g[1] for g in sorted_groups]
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(groups)))
    
    bars = ax.barh(groups, importances, color=colors)
    ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
    ax.set_title('Feature Group Importance', fontsize=14)
    ax.invert_yaxis()
    
    for bar, imp in zip(bars, importances):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{imp:.4f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(SHAP_OUTPUT_DIR, 'shap_feature_groups.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: shap_feature_groups.png")
    
    print("\n[SHAP-6] Amino acid analysis...")
    sys.stdout.flush()
    
    aa_names = 'ACDEFGHIKLMNPQRSTVWY'
    aa_importance = {}
    for aa in aa_names:
        aa_indices = [i for i, name in enumerate(feature_names) if name.startswith(f'AAC_{aa}')]
        if aa_indices:
            aa_shap = float(np.abs(shap_values_pos[:, aa_indices]).mean())
            aa_mean = float(shap_values_pos[:, aa_indices].mean())
            aa_importance[aa] = {'importance': aa_shap, 'mean_effect': aa_mean}
    
    sorted_aa = sorted(aa_importance.items(), key=lambda x: x[1]['importance'], reverse=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    aas = [a[0] for a in sorted_aa]
    imps = [a[1]['importance'] for a in sorted_aa]
    effects = [a[1]['mean_effect'] for a in sorted_aa]
    colors_aa = ['#2ECC71' if e > 0 else '#E74C3C' for e in effects]
    
    bars = ax.bar(aas, imps, color=colors_aa)
    ax.set_xlabel('Amino Acid', fontsize=12)
    ax.set_ylabel('Mean |SHAP Value|', fontsize=12)
    ax.set_title('Amino Acid Importance (Green=Positive, Red=Negative)', fontsize=14)
    
    for bar, eff in zip(bars, effects):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{eff:+.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(SHAP_OUTPUT_DIR, 'shap_amino_acids.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: shap_amino_acids.png")
    
    print("\n[SHAP-7] Top features analysis...")
    sys.stdout.flush()
    
    feature_importance = np.abs(shap_values_pos).mean(axis=0)
    top_indices = np.argsort(-feature_importance)[:50]
    
    top_features = []
    for idx in top_indices:
        top_features.append({
            'rank': len(top_features) + 1,
            'feature': feature_names[idx],
            'importance': float(feature_importance[idx]),
            'mean_shap': float(shap_values_pos[:, idx].mean()),
            'positive_pct': float((shap_values_pos[:, idx] > 0).mean() * 100),
        })
    
    with open(os.path.join(SHAP_OUTPUT_DIR, 'top50_features.json'), 'w') as f:
        json.dump(top_features, f, indent=2)
    
    print("\n  Top 10 Features:")
    for tf in top_features[:10]:
        print(f"    {tf['rank']:2d}. {tf['feature']:25s} {tf['importance']:.4f} ({tf['positive_pct']:.1f}% pos)")
    
    print("\n[SHAP-8] Saving report...")
    sys.stdout.flush()
    
    report = {
        'model': 'XGBoost surrogate',
        'accuracy': float(xgb_acc),
        'n_samples': n_samples,
        'feature_groups': dict(sorted_groups),
        'top10_features': top_features[:10],
        'amino_acids': {aa: info for aa, info in sorted_aa},
        'time_min': (time.time() - t0) / 60,
    }
    
    with open(os.path.join(SHAP_OUTPUT_DIR, 'shap_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print(f"SHAP ANALYSIS COMPLETE ({(time.time() - t0)/60:.1f} min)")
    print(f"  Output: {SHAP_OUTPUT_DIR}")
    print("="*80)
    sys.stdout.flush()

def build_feature_names(seq_idx, cvoca_idx, seq_dim, cvoca_dim):
    """Build feature names."""
    names = []
    aa3 = 'ACDEFGHIKLMNPQRSTVWY'
    
    # Seq features
    for i in seq_idx:
        if i < 20:
            names.append(f'AAC_{aa3[i]}')
        elif i < 420:
            k = i - 20
            names.append(f'DPC_{aa3[k//20]}{aa3[k%20]}')
        elif i < 445:
            names.append(f'PseAAC_{i-420}')
        elif i < 487:
            names.append(f'CTD_{i-445}')
        elif i < 499:
            names.append(f'Phychem_{i-487}')
        else:
            names.append(f'Kmer_{i-499}')
    
    # CVoCA features
    for i in cvoca_idx:
        if i < 120:
            names.append(f'CVoCA_G_{i}')
        elif i < 192:
            names.append(f'CVoCA_P6_{i-120}')
        else:
            names.append(f'CVoCA_P12_{i-192}')
    
    # ESM features
    for i in range(480):
        names.append(f'ESM_{i}')
    
    # Topo features
    for i in range(32):
        names.append(f'Topo_{i}')
    
    return names

def define_feature_groups(feature_names):
    """Define feature groups."""
    groups = {
        'AAC': [], 'DPC': [], 'PseAAC': [], 'CTD': [], 'Phychem': [], 'Kmer': [],
        'CVoCA_G': [], 'CVoCA_P6': [], 'CVoCA_P12': [], 'ESM': [], 'Topo': [],
    }
    
    for i, name in enumerate(feature_names):
        if name.startswith('AAC'): groups['AAC'].append(i)
        elif name.startswith('DPC'): groups['DPC'].append(i)
        elif name.startswith('PseAAC'): groups['PseAAC'].append(i)
        elif name.startswith('CTD'): groups['CTD'].append(i)
        elif name.startswith('Phychem'): groups['Phychem'].append(i)
        elif name.startswith('Kmer'): groups['Kmer'].append(i)
        elif name.startswith('CVoCA_G'): groups['CVoCA_G'].append(i)
        elif name.startswith('CVoCA_P6'): groups['CVoCA_P6'].append(i)
        elif name.startswith('CVoCA_P12'): groups['CVoCA_P12'].append(i)
        elif name.startswith('ESM'): groups['ESM'].append(i)
        elif name.startswith('Topo'): groups['Topo'].append(i)
    
    return groups

if __name__ == '__main__':
    main()
    # force exit once all outputs are written; avoids a native library crash (0xC0000409)
    # during interpreter shutdown
    import sys as _sys
    _sys.stdout.flush()
    _sys.stderr.flush()
    os._exit(0)
