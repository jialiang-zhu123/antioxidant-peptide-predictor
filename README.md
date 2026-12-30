# 核桃源抗氧化肽「判别—路由—效价」三层预测模型（送合成冻结版 · fixed 官方口径）

一套从核桃蛋白源短肽中筛选抗氧化肽的机器学习流程。输入一段 2–10 个氨基酸的短肽序列，模型依次经过**判别层 → 路由层 → 效价层**，输出"是否有活性""该走哪个检测终点""在该终点里相对强弱如何"，最终融合成对 1,693 条候选肽的推荐排序。

本仓库公开了 TA-GNN 判别模型架构与冻结打分、AOPP 等判别层数据、三个终点效价头、清洗后的文献效价数据、全池打分表，以及整条流程的源代码。

## 版本与口径（先看这一节）

效价层有两个训练口径，**本仓库的官方制品是 fixed（送合成冻结版）**，扩编版只作敏感性分析：

| 口径 | 训练表 | 行数（FRAP / DPPH / ABTS） | 预处理 | 效价头 | 全池打分 |
|---|---|---|---|---|---|
| **fixed（官方）** | `data/training_data_fixed.csv` | 347（196/4 篇 · 90/14 篇 · 61/9 篇） | 不设长度过滤、不做跨篇剔除 | `models/{frap,dpph,abts}_head_gbr.joblib` + `*_crosspaper_frozen_fixed.json` | `results/walnut_pool_scores.csv` |
| expanded（敏感性） | `data/training_data_expanded.csv` | 392（191/4 篇 · 106/22 篇 · 95/18 篇） | 2 ≤ len ≤ 10，另剔 3 篇化学型断层论文 | `models/*_head_gbr_expanded.joblib` + `*_crosspaper_frozen_expanded.json` | `results/walnut_pool_scores_expanded.csv` |

- **fixed 是 2026-12-18 训练并冻结、当日用于对 1,693 条核桃池全量打分的版本**；该排序 `reco` 第 1–12 名即已委托合成的 12 条肽（见下表）。
- expanded 是 2026-12-21 用扩编文献（467 行全端点表 → 三终点 → 2–10 过滤 → 剔 3 篇）重训的版本，仅用于检验结论对训练集定义的敏感性。
- 两版的判别层输入 `disc` 完全相同（逐位一致），差异只在效价秩 `frap_rank / dpph_rank / abts_rank` 与由其合成的 `main_rank / reco`。

## 为什么要分三层

抗氧化肽文献的测定口径不统一：有人测 IC50/SC50/EC50，有人测 FRAP 还原力，单位、量程、正负方向（数值越大越强还是越小越强）都不一样，直接比较没有意义；而只做"有活性/无活性"的二分类判别，又回答不了"在哪一种检测里更强、强多少"。

因此把问题拆成三件事，逐层收窄：

| 层 | 回答的问题 | 做法 | 输出 |
|---|---|---|---|
| **① 判别层** | 这条肽像不像"有抗氧化活性" | TA-GNN v5.4.7，三臂训练（`base` BCE / `pu` 非负 PU 风险 / `pu_mmd` PU + MMD 域对齐），每臂 5 折集成 | `disc`（三臂加权）、保形 `p` 值、适用域标记 |
| **② 路由层** | 该用哪个终点来评价它 | 按残基类型分三通路：tier0（含 W/Y）、tier1（含 C/H）、tier2；同时给出量化权重 | `tier`、`tier_w`（1.0 / 0.6 / 0.2）、`main_rank` 的选头规则 |
| **③ 效价层** | 在具体检测法里相对多强 | 三个梯度提升树（GBR）头，分别学 FRAP / DPPH / ABTS 的**论文内百分位秩** | `frap_rank` / `dpph_rank` / `abts_rank`，再按路由合成 `main_rank` |

三层的输出最后融合成推荐分：

```
disc      = 0.6·score_base + 0.2·score_pu + 0.2·score_pu_mmd
main_rank = tier0 → max(DPPH, ABTS)；tier1 → FRAP；tier2 → 三终点均值
reco      = 0.45·disc + 0.35·main_rank + 0.20·tier_weight
```

`results/walnut_pool_scores.csv` 就是官方口径下三层融合后的全池结果，`src/06_pool_rescoring.py` 可由冻结分数与冻结效价头逐行复算（已核对：与随仓库分发的表逐值一致）。

**官方排序 top-12（= 委托合成的 12 条肽，全部落入 tier0）**

| rank | 序列 | 长度 | disc | conf_p(均) | FRAP | DPPH | ABTS | main_rank | reco |
|---|---|---|---|---|---|---|---|---|---|
| 1 | YGAAIAFHLR | 10 | 0.980 | 0.0169 | 0.455 | 0.958 | 1.000 | 1.000 | 0.991 |
| 2 | YAPKY | 5 | 0.983 | 0.0079 | 0.785 | 0.637 | 0.945 | 0.945 | 0.973 |
| 3 | YLDK | 4 | 0.942 | 0.0132 | 0.714 | 0.922 | 0.987 | 0.987 | 0.969 |
| 4 | GIPDY | 5 | 0.923 | 0.0131 | 0.634 | 0.810 | 1.000 | 1.000 | 0.966 |
| 5 | YPYLR | 5 | 0.979 | 0.0079 | 0.767 | 0.660 | 0.911 | 0.911 | 0.959 |
| 6 | LQQYMIYLK | 9 | 0.892 | 0.0364 | 0.661 | 0.872 | 1.000 | 1.000 | 0.951 |
| 7 | YQPPS | 5 | 0.969 | 0.0079 | 0.591 | 0.675 | 0.891 | 0.891 | 0.948 |
| 8 | YKSPLRW | 7 | 0.912 | 0.0307 | 0.713 | 0.878 | 0.959 | 0.959 | 0.946 |
| 9 | LWEAYR | 6 | 0.882 | 0.0150 | 0.727 | 0.917 | 0.980 | 0.980 | 0.940 |
| 10 | VYIYR | 5 | 0.902 | 0.0105 | 0.761 | 0.672 | 0.945 | 0.945 | 0.937 |
| 11 | APKY | 4 | 0.912 | 0.0099 | 0.694 | 0.782 | 0.919 | 0.919 | 0.932 |
| 12 | PDY | 3 | 0.875 | 0.0109 | 0.670 | 0.966 | 0.933 | 0.966 | 0.932 |

（`YPYLR` 在 `occupied` 列标为 True：它是已知活性/已被报道的桥接肽，其余 11 条为非 `OCCUPIED`。上表数值取自 `results/walnut_pool_scores.csv`。）

## 判别层：TA-GNN v5.4.7

**特征库**（`src/10_build_feature_library.py`）：对每条序列构建 ESM-2 650M 均值池化（1280 维）+ SeqV5 序列描述符（3075）+ RDKit 分子图拓扑（32）+ AnOx/扩编文献 ESM-kNN 检索特征（4）= 4,391 维；CVoCA 336 维存入 `features.npz` 备用但不进模型。预计算数组覆盖 `seq_index.csv` 中 5,125 条唯一序列。

**训练协议**（`src/12_train_discovery_pu_mmd.py`）：GAT 图编码器（3 层 × 4 头 × 128）+ 序列 Text-CNN/BiGRU 分支 + ESM 投影 + MLP 门控融合 + 短肽专家头。

- 正例：AOPP 训练正例 1,208 条 + 231 条可溯源文献干净正例（AOXP，Zhang et al., ACS Omega 2026, DOI 10.1021/acsomega.6c07491），后者经 AnOxPePred/AnOxPP 阴性证据、泄漏集、长度 > 30 过滤；
- 无标记池：AOPP 训练负例 1,208 条 + 1,693 条核桃肽；
- 正类先验 π 由 LightGBM PU 分类器按 Elkan-Noto 估计（π = 0.600）；
- 5 折分层划分只在 AOPP 上做（seed 42），231 条扩编正例加入每个训练折、绝不用于验证或选模；
- 200 epoch 上限、patience 50、AdamW lr 2e-4、batch 32 正 / 32 无标记，仅按验证 AUC 选模；
- Mondrian（按肽长）保形 p 值，在 OOF 负例上校准（α = 0.1），用于筛选而非严格跨域覆盖保证。

**冻结表现**（`models/discovery/report.json`）：

| 臂 | OOF AUC | OOF MCC | AOPP test AUC | AOPP test MCC | 核桃已知活性肽中位百分位 |
|---|---|---|---|---|---|
| base | 0.956 | 0.781 | 0.953 | 0.772 | 0.627 |
| pu | 0.848 | 0.573 | 0.848 | 0.587 | 0.711 |
| pu_mmd | 0.870 | 0.595 | 0.880 | 0.661 | 0.742 |

α = 0.1 下核桃池保形声明数：base 1,148 / pu 349 / pu_mmd 369。GSH-vs-GSSG 方向检查：pu 与 pu_mmd 满足 GSH > GSSG，base 不满足（已记入 `report.json`）。

## 路由层与效价层：终点专用排序

**效价数据标注规则**：只收录①明确单一序列、②可比较的效价值（IC50/SC50/EC50 越小越强，FRAP 还原力当量越大越强）、③**同论文内部可比**的数值；把效价统一换算为 µM 后转成该论文内百分位秩，从而消除单位与测定尺度差异。排除组分层级值、单浓度清除率百分比、综述转引二手值、无法拆到单一终点的区间值；原始值与单位保留在 `curated_rows_provenance.csv`。官方 fixed 表不加长度限制（含 9 行 11–16 aa 长肽）；expanded 表另加 2–10 aa 过滤。

**效价头**：`comp26` 特征（20 种氨基酸组成 + 疏水/芳香/极性/净电荷比例 + 分子量 + 肽长，`src/potency_features.py`），`GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)`，逐终点训练。

**官方（fixed）冻结指标**：

| 终点 | 肽数 | 论文数 | 留一（LOO）Spearman ρ | p | 备注 |
|---|---|---|---|---|---|
| FRAP | 196 | 4 | **0.683** | 2.85×10⁻²⁸ | 主论文（Tian 2015, n=172）内部留一、其余 3 篇一起训练口径：**0.727** |
| DPPH | 90 | 14 | **0.409** | 6.3×10⁻⁵ | — |
| ABTS | 61 | 9 | **0.389** | 1.9×10⁻³ | — |

**扩编（expanded）敏感性对照**：FRAP 191/4 篇 ρ=0.672；DPPH 106/22 篇 ρ=0.425；ABTS 95/18 篇 ρ=0.345。两口径的完整对照（含"未剔篇的 2–10 全量口径"）由 `src/05_sensitivity_analysis.py` 重算；`src/04_verification.py` 可从 `data/training_data_fixed.csv` 复算上表三个 LOO 值、核对 `n_peptides` 与冻结 JSON 一致，并检查随仓库分发的 `.joblib` 与全量重拟合的预测逐点一致（maxdiff = 0）。

**化学型断裂的三篇论文**（鲢鱼骨胶原酸性超短肽、白酒渣寡肽、鲍鱼肽）在逐篇诊断中跨篇迁移失败（E2 < 0），expanded 口径将其剔除后在 2–10 aa 子集上 ρ 回升（DPPH 0.333 → 0.425，ABTS 0.275 → 0.345），故仅见于 expanded 敏感性版本；官方 fixed 版保持送合成时的原始定义不动。羟自由基、超氧阴离子两个探索性终点因肽级文献不足（22 / 11 行、无 LOO 信号）不建官方模型，数据保留在 `training_data_all_endpoints.csv`。

## 仓库里有什么

| 路径 | 内容 |
|---|---|
| `data/discovery/` | 判别层数据：`aob_total_3022.xlsx`（AOPP 训练/测试正负集）、`seq_index.csv`（5,125 条唯一序列）、`features.npz`（32 MB 特征库）、`clean_extra_features.npz`、`extra_pos_clean_candidates.csv`、`amp_data_antioxidant_peptides.csv`、`train_expand_lit506.csv`、`walnut_pool_2_10aa_1693.csv`、`five_enzyme_pool_2_20aa_2634.csv` |
| `data/` | 效价层数据：`training_data_fixed.csv`（**官方 347 行**）、`training_data_expanded.csv`（敏感性 392 行）、`training_data_all_endpoints.csv`（全部端点 467 行）、`curated_rows_provenance.csv`（原始值/单位溯源 120 行） |
| `literature/` | 2010–2026 年 232 篇候选论文目录，带 DOI 与终点标注 |
| `models/discovery/` | 冻结判别层：`report.json`（完整协议、指标、每折哈希）、三臂 `walnut_scores_*.csv`、`preds_*.csv`、`clean_extra_used.csv` |
| `models/` | 官方 fixed：`{frap,dpph,abts}_head_gbr.joblib` + `*_crosspaper_frozen_fixed.json`；敏感性 expanded：`*_head_gbr_expanded.joblib` + `*_crosspaper_frozen_expanded.json` |
| `results/` | `walnut_pool_scores.csv`（**官方** 1,693 条三层融合排序）、`walnut_pool_scores_expanded.csv`（敏感性对照） |
| `src/01`–`06` | 效价层流程：特征与协议 → 数据构建与溯源 → 训练冻结（`--variant fixed|expanded`）→ 核验 → 口径敏感性对照 → 全池融合打分（`--variant fixed|expanded`） |
| `src/10`、`12`、`13` | 判别层流程：构建特征库 → 三臂 × 5 折训练 → 对新肽池打分 |
| `src/tagnn_v5_model.py` | TA-GNN v5.4.7 架构与序列/图特征定义 |
| `src/potency_features.py` | comp26 特征与 GBR 超参数（两层共用） |
| `src/tools_*.py` | 文献表格/句子挖掘辅助工具 |
| `LICENSE` | MIT（代码/模型/结果表）；数据集按 CC BY 4.0 |

## 怎么复用

环境：Python 3.10+，`numpy pandas scipy scikit-learn joblib lightgbm torch torch-geometric rdkit networkx matplotlib`；ESM-2 权重首次使用由 `torch.hub` 下载，`features.npz` 已含训练域的冻结嵌入。所有脚本的 `B` 由 `__file__` 推导为仓库根目录，无需改路径。

```bash
python src/01_features_and_protocol.py      # 特征/协议检查（fixed 与 expanded 两表）
python src/04_verification.py               # 官方效价头：单位换算 + LOO 复算 + joblib 一致性
python src/05_sensitivity_analysis.py       # 两个训练口径的 LOO 对照（敏感性分析）
python src/06_pool_rescoring.py             # 三层融合 → results/walnut_pool_scores.csv（官方）
python src/10_build_feature_library.py      # 可选：重建判别层特征库（需下载 ESM-2）
python src/12_train_discovery_pu_mmd.py     # 重训判别层（建议 GPU，约 45 分钟）
python src/13_score_discovery_pool.py --input data/discovery/five_enzyme_pool_2_20aa_2634.csv \
       --seq-col peptide --out results/discovery_pool_scores.csv
python src/03_train_and_freeze.py           # 从 data/training_data_fixed.csv 重训官方效价头
python src/03_train_and_freeze.py --variant expanded   # 可选：重训扩编敏感性效价头
python src/06_pool_rescoring.py --variant expanded     # 可选：扩编版全池打分（对照用）
```

`src/06_pool_rescoring.py` 直接读 `models/discovery/walnut_scores_*.csv`，因此**无需 checkpoint 即可复现全池排序**。

## 本仓库范围与未分发内容

- 15 个判别层 checkpoint（约 316 MB）**未随仓库分发**，以保持仓库轻量；每个文件的 SHA-256 记在 `models/discovery/report.json`，可用 `src/12_train_discovery_pu_mmd.py` 重训，或单独托管（GitHub Release / Zenodo / OSF）后放入 `models/discovery/checkpoints/`。`src/13_score_discovery_pool.py` 会校验这些哈希。
- 判别层的**冻结打分与指标**已提供，因此 `disc` 与 `reco` 可完整复算；若要重新训练判别层，则需自备 checkpoint 或重跑训练。
- **不重分发论文全文**（版权限制）；每一行数据都带 DOI，可溯源到原文，`lit_fetch/` 全文缓存不在仓库内。

## 重要说明与局限

- 效价头输出的是**论文内相对秩**，不是绝对活性值；不同研究之间的绝对值不可直接比较。
- 保形 p 值按肽长 Mondrian 校准，用于筛选而非严格跨域覆盖保证。
- 预测不能替代湿实验：所有排序结果都需要合成肽 + 实测验证；仓库内的 `reco` 排序不包含任何湿实验标签反馈。
- 官方排序 top-12 全部落在 tier0（含 W/Y），这是路由层"给含供氢残基肽更高权重"的直接后果；因此**推荐排序本身不能单独证明路由层有增量价值**，需要用回溯消融（同一候选池内"只用判别层的 top-12"与"三层 top-12"的重叠度）来评估，相关消融表在论文中报告、不在本仓库。
- 被排除的三篇非常规化学型论文说明跨化学型外推能力有限，结论应限于与训练集相近的肽类。
- 核桃池为 2–10 aa 的 1,693 条；五酶水解库为 2–20 aa 的 2,634 条，尚未被冻结判别模型打分，可用 `src/13_score_discovery_pool.py` 处理。

## 数据来源与许可

效价数据的 347 条官方 fixed 训练行、392 条 expanded 行与 232 篇文献目录均可按 DOI 溯源。判别层数据来源：AOPP（`aob_total_3022.xlsx`）、AnOx 正例集（`amp_data_antioxidant_peptides.csv`）、文献扩编正例池（`train_expand_lit506.csv`）与干净 AOXP 正例（`extra_pos_clean_candidates.csv`，DOI 10.1021/acsomega.6c07491）。

许可：代码（`src/`）、模型（`models/`）、结果表（`results/`）为 MIT（见 `LICENSE`）；数据集（`data/`、`literature/`）为 CC BY 4.0。

---

## English summary

A three-layer pipeline for prioritizing walnut-derived antioxidant peptides (2–10 aa): a **discriminative layer** (TA-GNN v5.4.7, three arms — base BCE / non-negative PU risk / PU + MMD domain alignment, 5-fold ensemble each) producing `disc` with conformal p-values; a **chemistry-tier routing layer** (tier0 W/Y, tier1 C/H, tier2) selecting which endpoint head applies; and a **potency layer** of three gradient-boosting heads (FRAP / DPPH / ABTS) trained on within-paper percentile ranks of curated literature data. The fused score is `reco = 0.45·disc + 0.35·main_rank + 0.20·tier_weight`.

**Versioning.** The official (shipped-for-synthesis) release is the *fixed* potency set: 347 rows (FRAP 196 / DPPH 90 / ABTS 61), no length filter, no paper exclusion; its 1,693-peptide ranking is `results/walnut_pool_scores.csv`, whose `reco` ranks 1–12 are the twelve commissioned peptides. An *expanded* set (392 rows after a 2–10 aa filter and removal of three chemically distinct papers) is provided for sensitivity analysis only (`results/walnut_pool_scores_expanded.csv`); `disc` is identical in both.

Frozen discovery metrics: OOF AUC 0.956 / 0.848 / 0.870 and AOPP-test AUC 0.953 / 0.848 / 0.880 (base / pu / pu_mmd). Official potency heads: leave-one-out Spearman ρ = 0.683 (FRAP, p = 2.9e-28), 0.409 (DPPH, p = 6.3e-5), 0.389 (ABTS, p = 1.9e-3); expanded sensitivity values 0.672 / 0.425 / 0.345. Code, models and result tables: MIT; datasets: CC BY 4.0.
