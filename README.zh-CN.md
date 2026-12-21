# O-TPT 复现与改进实验仓库 —— 文件说明

**组会资料** · [从 TPT 到 ARC-TPT：中文综述](docs/TPT-review-zh.md) · [下载组会 PDF（14 页）](docs/TPT-ARC-TPT-group-meeting-zh.pdf)

> 本仓库是对 CVPR 2025 论文 **[O-TPT](https://arxiv.org/abs/2503.12096)**（Orthogonality Constraints for Calibrating Test-time Prompt Tuning in Vision-Language Models）的复现，并在原版基础上派生了多个测试时提示调优（TPT）校准改进变体。论文原版说明见 [README.md](README.md)（英文）。

## 目录

1. [仓库结构总览](#1-仓库结构总览)
2. [顶层入口文件](#2-顶层入口文件)
3. [clip/ 模型模块](#3-clip-模型模块)
4. [data/ 数据模块](#4-data-数据模块)
5. [utils/ 工具模块](#5-utils-工具模块)
6. [scripts/ 脚本](#6-scripts-脚本)
7. [log/ 实验产物](#7-log-实验产物)
8. [根目录其他文件](#8-根目录其他文件)
9. [ARC-TPT v3 方法专章](#9-arc-tpt-v3-方法专章不确定度门控的零样本后验-kl-守恒)
10. [快速开始](#10-快速开始)
11. [不在仓库内的内容](#11-不在仓库内的内容)

---

## 1. 仓库结构总览

```text
O-TPT-sync/
├── clip/              # CLIP 编码器、PromptLearner、各变体模型定义
├── data/              # 数据集加载、增强、提示模板、few-shot 划分
├── utils/             # 校准指标（ECE 等）与通用工具
├── scripts/           # 原版实验脚本、复现脚本、批量/网格实验启动器
├── log/               # 精选实验结果（csv/tsv、summary.csv、manifest、校准诊断报告）
├── otpt_classification*.py   # 8 个实验入口（原版 + 7 个改进派生版，含 ARC-TPT 专入口）
├── OTPT_Improvement_Directions.md  # 改进方向调研笔记
├── environment.yml    # conda 环境定义
├── README.md          # 论文原版英文 README
├── README.zh-CN.md    # 本文件：项目文件说明
├── LICENSE
├── otpt-results.png / radar_plot_3_.jpg  # 论文结果图
└── .gitignore
```

## 2. 顶层入口文件

每个入口都是独立可运行的分类实验主程序，负责参数解析、数据加载、逐样本测试时自适应、指标计算与 CSV 落盘。所有派生版均以原版为基线，**不修改原版文件**。

| 文件 | 对应的 clip 模型 | 定位与关键参数 |
|---|---|---|
| [otpt_classification.py](otpt_classification.py) | `custom_clip_iptp_bas` | **原版 O-TPT 基线**。支持 `--run_type {baseline, tpt, tpt_otpt, tpt_ts}`、`--lambda_term`（C-TPT 正交权重）、`--selection_p`、`--n_ctx` 等 |
| [otpt_classification_trust_region.py](otpt_classification_trust_region.py) | `custom_clip_iptp_bas` | **信任域变体（最小派生）**。新增 `--use_trust_region`、`--lam_trust_region`、`--trust_region_mode {ctx, text, both}`，分别约束 prompt context / 文本特征相对 zero-shot 锚点的漂移；不传开关或 λ=0 时执行路径与原版完全一致 |
| [otpt_classification_nc_sem.py](otpt_classification_nc_sem.py) | `custom_clip_otpt_sem` | **集成度最高的实验入口**，通过开关切换多条改进路线：`--use_nc_sem`（NC-TPT + 语义 Gram 正则，含 `--sem_alpha`、`--sem_prior_path`）、`--use_mm_ortho`（跨模态正交）、`--use_cache_ortho`（高置信原型缓存）、`--use_dist_align`、`--use_proda_ortho`、`--use_adv_ortho`、`--use_entropy_target`、`--use_logitnorm_tpt`、`--use_trust_region`；另含 `--max_test_samples` 子集评测和 `--temperature_grid` 温度网格 |
| [otpt_classification_adaptive_lambda.py](otpt_classification_adaptive_lambda.py) | `custom_clip_adaptive_lambda` | **自适应 λ 变体**，`--adaptive_lambda` 按样本不确定度动态缩放正交损失权重 |
| [otpt_classification_dual_guided_v2.py](otpt_classification_dual_guided_v2.py) | `custom_clip_dual_guided_v2` | **视觉-文本双引导 v2**，引入可学习残差门控，参数 `--gate_init`（默认 0.1）、`--gate_temp`（门控 sigmoid 温度，默认 2.0） |
| [otpt_classification_safe_anchor.py](otpt_classification_safe_anchor.py) | `custom_clip_iptp_bas` | **安全锚点变体**，复用原版模型、只在入口层增加锚点 KL 约束逻辑，同样带 `--gate_init/--gate_temp` 门控参数 |
| [otpt_classification_psr_im.py](otpt_classification_psr_im.py) | `custom_clip_psr_im` | **PSR + 信息最大化等多策略入口**：`--psr_T` 伪目标锐化温度、`--lam_im` 边缘熵权重、`--use_etf`/`--lam_etf` Neural Collapse ETF 正则、`--use_anchor_prior` 锚点 KL 信任域（`--lam_anchor`、`--anchor_topm`、`--anchor_conf_gate`）、`--lam_pull` prompt 残差回拉 |
| [otpt_classification_atpt.py](otpt_classification_atpt.py) | `custom_clip_iptp_bas` | **A-TPT 复现 + ARC-TPT 系列专入口**（默认关闭全部新开关时与原版 O-TPT 逐字一致）。包含四条互相独立、可叠加的研究线：① `--use_atpt` A-TPT 角度多样性（`--atpt_impl {paper,legacy}`、`--atpt_tau`、`--lam_atpt`）；② `--use_soc` SoC Huber 语义正交（`--lam_soc`、`--soc_margin`、`--soc_huber_beta`、`--soc_sem_alpha`）；③ `--use_arc` / `--use_arc_v2` 锚点相对反碰撞 v1/v2（`--lam_arc`、`--arc_beta`、`--arc_m`、`--arc_sep_margin`、`--arc_replace_householder`）；④ `--use_arc_v3` **ARC-TPT v3 零样本后验 KL 守恒**（`--lam_arc_v3`、`--arc_v3_gate {entropy,linear,none}`，详见[第 9 节](#9-arc-tpt-v3-方法专章不确定度门控的零样本后验-kl-守恒)）。另含 `--max_test_samples` 确定性子集冒烟，以及环境变量诊断钩子 `ARC_GEOM_DEBUG` / `ARC_CAL_DEBUG` / `ARC_POST_DEBUG` / `ARC_V3_DEBUG`（默认不产生任何额外输出） |

### 入口通用参数（各入口基本一致）

- `data`（位置参数）：数据集根目录；`--test_sets`：数据集代号（如 Flower102/Pets/DTD）
- `-a/--arch`：CLIP 骨干（默认 RN50，实验中常用 ViT-B/16）；`--resolution` 输入分辨率
- `--tpt`：开启测试时提示调优；`--tta_steps` 自适应步数；`--n_ctx` 可学习 token 数
- `--seed`：随机种子；`--csv_log`：结果 CSV 输出路径；`--gpu` 指定 GPU

## 3. clip/ 模型模块

| 文件 | 说明 |
|---|---|
| [clip.py](clip/clip.py) | 官方 CLIP 封装：`load()` 加载权重、`tokenize()` 文本分词、模型下载与预处理 |
| [model.py](clip/model.py) | CLIP 网络结构：ResNet（`ModifiedResNet`）、Transformer 残差块、`QuickGELU` 等 |
| [simple_tokenizer.py](clip/simple_tokenizer.py) + `bpe_simple_vocab_16e6.txt.gz` | BPE 分词器与词表 |
| [custom_clip.py](clip/custom_clip.py) | 基础 TPT 模型：`ClipImageEncoder`、`TextEncoder`、`PromptLearner`、`ClipTestTimeTuning`、`get_coop()` 工厂函数，是所有定制模型的骨架 |
| [custom_clip_iptp_bas.py](clip/custom_clip_iptp_bas.py) | **原版 O-TPT 模型**（Householder/Gram 文本正交约束），被原版、trust-region、safe-anchor 三个入口共用 |
| [custom_clip_otpt_sem.py](clip/custom_clip_otpt_sem.py) | 语义感知正交模型，服务 nc_sem 入口 |
| [custom_clip_adaptive_lambda.py](clip/custom_clip_adaptive_lambda.py) | 自适应 λ 模型 |
| [custom_clip_dual_guided_v2.py](clip/custom_clip_dual_guided_v2.py) / [custom_clip_safe_anchor.py](clip/custom_clip_safe_anchor.py) | 双引导 v2 / 安全锚点模型（600 行级，含门控逻辑，`get_coop` 带 `gate_init/gate_temp`） |
| [custom_clip_psr_im.py](clip/custom_clip_psr_im.py) | PSR-IM 模型，额外提供 `build_nc_classifier()` 构造 NC 分类器 |
| [cocoop.py](clip/cocoop.py) | CoCoOp 提示学习器（`CoCoOpPromptLearner`、`get_cocoop`），用于提示初始化 |

## 4. data/ 数据模块

| 文件 | 说明 |
|---|---|
| [datautils.py](data/datautils.py) | 核心数据管道：`build_dataset()` 按代号构建数据集、`AugMixAugmenter` 测试时增强、`get_preaugment()` |
| [fewshot_datasets.py](data/fewshot_datasets.py) | 各 fine-grained 数据集类（Aircraft 等）与 `build_fewshot_dataset()`、`BaseJsonDataset` |
| [augmix_ops.py](data/augmix_ops.py) | AugMix 图像增强算子集（自动对比度、均衡化等） |
| [imagnet_prompts.py](data/imagnet_prompts.py) | ImageNet 类名提示模板 |
| [cls_to_names.py](data/cls_to_names.py) | 类别 ID → 类名映射 |
| [imagenet_variants.py](data/imagenet_variants.py) | ImageNet-A/R/V2/Sketch 变体数据集辅助 |
| [hoi_dataset.py](data/hoi_dataset.py) | Bongard HOI 数据集加载 |
| [covid_prompts.py](data/covid_prompts.py) | COVID 数据集提示（占位模块） |
| `data_splits/` | few-shot 划分 JSON（OxfordFlowers、OxfordPets、DescribableTextures） |

## 5. utils/ 工具模块

| 文件 | 说明 |
|---|---|
| [metrics.py](utils/metrics.py) | 校准指标：`expected_calibration_error`（ECE）、`maximum_calibration_error`（MCE）、`average_calibration_error`（ACE）、L2 error，以及 logits 级评测函数 |
| [tools.py](utils/tools.py) | `set_random_seed()`、`AverageMeter/ProgressMeter`、`accuracy()`、`CELoss/SCELoss`、`load_model_weight()` 等通用工具 |

## 6. scripts/ 脚本

按用途分四组：

### 6.1 论文原版实验（`test_*.sh`）

| 脚本 | 用途 |
|---|---|
| [test_baseline.sh](scripts/test_baseline.sh) | zero-shot CLIP 基线 |
| [test_tpt_fg.sh](scripts/test_tpt_fg.sh) / [test_tpt_ds.sh](scripts/test_tpt_ds.sh) | TPT：fine-grained / 分布漂移数据集 |
| [test_tpt_otpt_fg.sh](scripts/test_tpt_otpt_fg.sh) / [test_tpt_otpt_ds.sh](scripts/test_tpt_otpt_ds.sh) | O-TPT：fine-grained / 分布漂移数据集 |

### 6.2 本地复现脚本（`reproduce_*_local.sh`）

覆盖原版及各派生入口：`reproduce_otpt_local.sh`、`reproduce_otpt_nc_sem_original_local.sh`、`reproduce_otpt_adaptive_lambda_local.sh`、`reproduce_otpt_nc_local.sh`、`reproduce_otpt_psr_im_local.sh`、`reproduce_dual_guided_v2_local.sh`。

### 6.3 批量 / 网格实验（`run_*.sh`）

| 脚本 | 用途 |
|---|---|
| [run_trust_region_grid.sh](scripts/run_trust_region_grid.sh) | trust-region 网格：mode ∈ {ctx, text, both} × λ ∈ {0, 0.001, 0.003, 0.01, 0.03, 0.1}，产出 `summary.csv` |
| [run_direction_smoke_matrix.sh](scripts/run_direction_smoke_matrix.sh) | 多条改进方向的子集冒烟矩阵 |
| [run_otpt_fullseed_fg.sh](scripts/run_otpt_fullseed_fg.sh) | fine-grained 数据集三种子全量跑 |
| [run_dual_guided_v2.sh](scripts/run_dual_guided_v2.sh) / [run_official_safe_anchor.sh](scripts/run_official_safe_anchor.sh) / [run_psr_im_single_seed.sh](scripts/run_psr_im_single_seed.sh) / [run_otpt_nc_single_seed.sh](scripts/run_otpt_nc_single_seed.sh) | 对应变体的单种子运行器 |

### 6.4 远程 Worker 启动器（`launch_*.sh`）与状态检查

`launch_otpt_worker.sh`、`launch_otpt_fullseed_worker.sh`、`launch_otpt_adaptive_lambda_worker.sh`、`launch_dual_guided_v2.sh`、`launch_psr_*.sh`、`launch_nc_single_worker.sh` 用于在 GPU worker 上后台拉起实验；[check_otpt_worker.sh](scripts/check_otpt_worker.sh) 用于检查 worker 运行状态。

### 6.5 校准诊断与 ARC-TPT 实验脚本（2026-12 新增）

**只读分析脚本（本地 conda 可直接跑，消费 JSONL/CSV 证据，不触发训练）**：

| 脚本 | 用途 |
|---|---|
| [analyze_cal_diag.py](scripts/analyze_cal_diag.py) | 复刻 20-bin ECE 分解、correct 分组、几何量恒定性 CV、Pearson/Spearman/AUC、可靠性表与四象限分析 |
| [simulate_tempering.py](scripts/simulate_tempering.py) | 事后温度/仿射收缩/选择性软化的 headroom 模拟（保持 argmax） |
| [paired_gate_simulation.py](scripts/paired_gate_simulation.py) | zero-shot↔adapted 配对翻转分解（W→C/C→W）与 H1/H2/H3 门控模拟 |
| [posterior_anchor_sim.py](scripts/posterior_anchor_sim.py) | 全后验 M0–M5 锚定/混合模拟（Acc/ECE/NLL/Brier + KL 诊断） |
| [summarize_arc_v3.py](scripts/summarize_arc_v3.py) | 汇总重复实验 CSV：均值±标准差、相对基线差值、0.3 噪声带可信度判定 |

**实验驱动（setsid/nohup 脱离会话、产物存在即跳过的幂等队列）**：

| 脚本 | 用途 |
|---|---|
| [run_atpt_paper_fix.sh](scripts/run_atpt_paper_fix.sh) / [run_official_repro.sh](scripts/run_official_repro.sh) / [run_official_lambda_sweep.sh](scripts/run_official_lambda_sweep.sh) | A-TPT 官方实现移植复现、官方代码同数据对照与 λ 扫描 |
| [run_arc_smoke.sh](scripts/run_arc_smoke.sh) / [run_arc_full.sh](scripts/run_arc_full.sh) | ARC v1 子集冒烟与全量驱动 |
| [run_arc_v2_smoke.sh](scripts/run_arc_v2_smoke.sh) / [run_arc_v2_full.sh](scripts/run_arc_v2_full.sh) | ARC v2 有界非对称屏障的冒烟与全量网格 |
| [run_arc_v3_smoke.sh](scripts/run_arc_v3_smoke.sh) / [run_arc_v3_full.sh](scripts/run_arc_v3_full.sh) | **ARC-TPT v3 子集冒烟与全量重复实验（REPS 控制重复次数，双 GPU 分队列并行）** |
| [run_repeat_tag.sh](scripts/run_repeat_tag.sh) | 单配置 R 次重复，测量 CUDA 运行间噪声 |
| [run_arc_geom_debug.sh](scripts/run_arc_geom_debug.sh) | 几何诊断 JSONL 采集（配合 `ARC_GEOM_DEBUG`） |
| [run_next_queue.sh](scripts/run_next_queue.sh) / [loop_directions.sh](scripts/loop_directions.sh) | 多方向串行队列与轮询接续驱动 |

## 7. log/ 实验产物

只保留轻量文本结果（整个目录约 2 MB），stdout 全量日志、pid、nohup 等运行时文件未纳入仓库。

**目录约定**：每个批量实验一个时间戳目录，内部固定为：

- `csv/`：每个配置一份指标文件（Acc / Top5 / ECE 等）
- `manifest.tsv`：配置清单（命令、状态、输出路径）
- `summary.csv`：网格汇总（网格类实验才有）
- 根目录零散的 `*.csv` / `*.log`：单次实验的直接产物

**主要实验目录**：

| 目录 / 文件 | 内容 |
|---|---|
| `trust_region_grid_*_20260813_180617/` | trust-region 完整网格（18 配置全 OK），最佳 ECE **3.43**（ctx, λ=0.001），优于论文 O-TPT Flower102 的 3.87 |
| `trust_region_grid_*_20260812_150403/`、`trust_region_wrapper_fix_check_*/` | 早前网格与 wrapper 修复验证 |
| `unified_protocol_flower102_*/` | 统一协议下 8 种方法（adv/cache/dist/mm/nc/proda/sem ortho、entropy、logitnorm）全量对比 + 温度网格 |
| `direction_smoke_after_full_*/` | 各改进方向子集冒烟结果 |
| `nc_sem_original_full_*/`、`flower102_remaining_methods_full_*/`、`pets_methods_full_*/` | nc_sem 及各 ortho 方向全量结果 |
| `logitnorm_otpt_sanity_*/` | LogitNorm λ×τ 网格 sanity check |
| `fullseed_*/` | DTD/Flower102/Pets × seed 0/1/2 的完整结果与 `command.sh` |
| `reproduce_raw_otpt_flower102_*/` | 原版 O-TPT 三种子复现 |
| `cal_diag/`、`cal_pair/`、`cal_post/` | **ARC-TPT v3 立项证据链**（仅收录轻量文本报告，JSONL 原始记录体积较大未入库）：逐样本 ECE 分桶分解与几何恒定性分析、zero-shot↔adapted 配对门控模拟、全后验锚定/混合模拟 |
| `arc_v3_full_Flower102_seed0_gpu{0,1}/` | **ARC-TPT v3 全量 2463 样本 ×3 重复主结果**（每配置 csv+log），汇总见 `arc_v3_full_summary.txt`：β∈{0.25,0.5,1} 三点 Acc 70.7–71.2、ECE 2.26–2.49，全面支配 O-TPT 基线（69.21/3.56） |
| 其余 `reproduce_*.csv`、`a3_*`、`a5_*`、`a6_*`、`psr_*`、`entropy_*` | 历次单方法实验留痕 |

## 8. 根目录其他文件

| 文件 | 说明 |
|---|---|
| [OTPT_Improvement_Directions.md](OTPT_Improvement_Directions.md) | 改进方向调研：O-TPT 三个可攻击面，以及多模态正交、Cache 增强、语义感知正交、分布对齐等方向的动机与实施方案 |
| [environment.yml](environment.yml) | conda 环境 `otpt` 的依赖定义 |
| [otpt-results.png](otpt-results.png)、[radar_plot_3_.jpg](radar_plot_3_.jpg) | 论文结果配图 |
| [LICENSE](LICENSE) | 原仓库许可证 |
| [.gitignore](.gitignore) | 忽略权重缓存、`dataset/` 符号链接、`__pycache__`、pid/nohup/stdout 等 |

## 9. ARC-TPT v3 方法专章：不确定度门控的零样本后验 KL 守恒

> 本节保留早期假设与复现记录。后续零梯度与匹配学习率对照已复现 Flower102 的改善，不能归因于 KL。见[修订论文](paper/ARC-TPT_draft_zh-CN.md)、[三数据集完整消融](paper/ARC-controls.md)、[步长一致性实验](paper/step-bracket.md)和[A-TPT 近邻实验协议](paper/rival-protocol.md)。`--arc_v3_mode` 可选 `kl`（默认）、`floor`、`viewgate`、`em_clean`；`--arc_v3_reset_opt` 开启后用 `--arc_v3_lr` 控制乘门控前的第二步学习率。新增的 `--rival_cache` 默认关闭。

### 9.1 问题定位（全部基于 Flower102 全量 2463 样本的逐样本 JSONL/CSV 证据）

1. **适应的代价是校准**：同口径对照下 zero-shot 为 Acc 67.32 / ECE 2.53，O-TPT 适应后 69.22 / 3.47——适应换来 +1.95 Acc，却使 ECE 恶化 1.07，且 91.5% 的 ECE 贡献来自**过自信**。
2. **失准形态是"预测保持型锐化"**：配对分析显示适应主要抬升置信度而非翻转 argmax；在 zero-shot 错误率 50–70% 的中间置信桶锐化最猛（Δconf +0.08～0.09），高置信桶几乎不动。
3. **几何正则路线被证伪**：Householder 输出的几何量跨样本近乎常量（CV=0.006），对 correct 的 AUC≈0.50（无信息），ARC v1/v2 的自适应几何干预前提不成立。
4. **门控 KL 锚定前提成立**：逐样本漂移 KL(p_ad‖p_zs) 与 zero-shot 置信度 Spearman=−0.81，错误样本的 KL 均值是正确样本的 1.7 倍——不确定样本漂移与过度锐化最严重。
5. **事后修补 headroom 有限**：全局温度/仿射/选择性软化网格中仅 T≈1.05 的极轻度软化有 −0.69 ECE 的 oracle 上限，且无方法学新意。

### 9.2 方法：两阶段逐样本更新

对每个测试样本，先在无梯度下缓存原始视图的零样本后验 p_zs 与无参数不确定度门控 g = H(p_zs)/log K ∈ [0,1]，然后：

```text
阶段 1（与 O-TPT 逐字一致）：ctx'  = step(ctx, H(p_aug) + λ·Householder)
阶段 2（v3 校正步）：          ctx'' = step(ctx', β·g·KL(p_ad ‖ p_zs))
```

- **为何必须两阶段**：单步协议下损失在 ctx 初始点求值，此时 p_ad ≡ p_zs，KL 及其梯度恒为零（subset200 实测 KL≈1e-5，任何 β 结果都与基线相同）。O-TPT 步造成漂移后（实测校正起点 KL 均值 0.105），锚点项才获得真实梯度。
- **门控的作用**：高置信样本 g≈0，校正步近乎不干预，完整保留适应带来的 W→C 收益；不确定样本 g≈1，强拉回零样本锚点，压制过度锐化与 C→W 损坏。
- **工程保证**：阶段一的代码路径与原版 O-TPT 完全相同；v3 仅由 `--use_arc_v3` 开启，默认关闭；p_zs 缓存无梯度、不修改任何可学习状态。

### 9.3 主结果（Flower102，2463 样本，seed=0，ViT-B/16，每配置 3 次重复）

| 配置 | Acc（均值±标准差） | ECE（均值±标准差） | Top-5 | ΔAcc | ΔECE |
|---|---|---|---|---|---|
| O-TPT baseline（λ=18） | 69.21 ± 0.05 | 3.56 ± 0.16 | 85.17 | — | — |
| **v3 β=0.1（推荐主配置）** | **71.47 ± 0.04** | 2.30 ± 0.08 | **85.23** | **+2.26** | **−1.26** |
| v3 β=0.25（稳健备选） | 71.24 ± 0.04 | 2.33 ± 0.04 | 85.11 | +2.03 | −1.23 |
| v3 β=0.5 | 70.97 ± 0.03 | 2.49 ± 0.02 | 85.06 | +1.76 | −1.07 |
| v3 β=1.0 | 70.72 ± 0.07 | 2.26 ± 0.08 | 84.97 | +1.51 | −1.30 |

四个 β 点的 ECE 降幅（−1.07～−1.30）均远超项目 0.3 噪声带（CUDA 运行间 σ≈0.06），且 Acc 同时反超基线（+1.51～+2.26），不存在"用 Acc 换校准"的权衡；Top-5 仅变化 −0.20～+0.06，说明校正只在头部候选间重排、不破坏大类知识。

**超参鲁棒性**：β 从 0.1 到 1.0 跨一个数量级，ECE 始终落在 2.26–2.49 的窄带内；Acc 随 β 减小单调上升（70.72→71.47），曲线平滑无尖峰。β=0.1 为全场 Acc 最优点，β=0.25 对运行间波动更不敏感（std=0.04），可作稳健备选。

**门控消融（固定 β=0.5，3 次重复）**：

| 门控形式 | Acc（均值±标准差） | ECE（均值±标准差） | vs entropy 门控 |
|---|---|---|---|
| **entropy（无参数，g=H(p_zs)/log K）** | **70.97 ± 0.03** | 2.49 ± 0.02 | — |
| linear（线性门控） | 70.81 ± 0.03 | 2.49 ± 0.07 | Acc −0.16，ECE 持平 |
| none（恒等门控，g≡1） | 69.95 ± 0.09 | 2.47 ± 0.07 | Acc −1.02，ECE 持平 |

三种门控的 ECE 几乎相同（2.47–2.49），但去掉门控后 Acc 显著下滑 1.02——**门控的作用是保护 Acc 而非改善 ECE**：它让高置信样本豁免校正、完整保留适应带来的 W→C 收益，仅对不确定样本拉回锚点。无参数 entropy 门控即最优形式，无需引入可学习参数。

原始 CSV 与汇总见 [log/arc_v3_full_summary.txt](log/arc_v3_full_summary.txt) 与 [log/arc_v3_ablation_summary.txt](log/arc_v3_ablation_summary.txt)（21 个全量 CSV 的完整均值±标准差、Δ 与噪声带判定）。

**跨数据集阶段性结果（2026-12-13 完成）**：固定 β=0.1，在 DTD（1692 样本）与 OxfordPets（3669 样本）上各做 3 次重复。相对同数据集的 O-TPT，ECE 分别下降 1.61 与 0.56，但准确率同时下降 2.19 与 1.25，NLL 与 Brier 也变差。第 9.1 节描述的"适应导致过度自信"只在 Flower102 上成立：DTD 的过度自信主要来自零样本模型，OxfordPets 上适应反而改善了校准。完整数据、与事后校准及简单混合的比较见[论文初稿](paper/ARC-TPT_draft_zh-CN.md)第 6.5 节和 [log/arc_v3_multi_posthoc.txt](log/arc_v3_multi_posthoc.txt)，复现命令见第 9.5 节。

### 9.4 Novelty 定位（2025–2026 文献排雷）

| 相关工作 | 占位方式 | 与 v3 的本质差异 |
|---|---|---|
| ZAEC（arXiv 2608.05945） | **事后**逐样本零样本熵恢复，只调温度、保排序 | v3 在优化损失内干预、可改变 argmax，瞄准 C→W 翻转 |
| Choi et al.（arXiv 2608.30230） | 损失侧以增强视图共识为锚点替换 EM | v3 锚定同样本零样本后验，保留 EM+Householder 做加法 |
| D-TPT（arXiv 2510.09473） | 全局、样本无关的文本特征熵最大化 | v3 逐样本、以 p_zs 为锚、带不确定度门控 |
| ETTA（BMVC 2025） | 自适应/递归 logit 熵权混合 | 递归锚点而非零样本锚点 |

确认的空白走廊：**单步 TTA 优化内、逐样本、不确定度门控的零样本后验 KL 守恒，作为 EM+Householder 的加性两阶段校正**。

### 9.5 复现实验命令

```bash
# subset200 冒烟（仅验证代码路径，不用于选参）
GPU_ID=0 TAG_LIST="smoke_baseline smoke_v3_b1" bash scripts/run_arc_v3_smoke.sh

# 全量 2463 ×3 重复（双 GPU 分队列）
GPU_ID=0 REPS=3 TAG_LIST="otpt_baseline v3_b0.5"  bash scripts/run_arc_v3_full.sh
GPU_ID=1 REPS=3 TAG_LIST="v3_b0.25 v3_b1"          bash scripts/run_arc_v3_full.sh

# 消融：β=0.1 细网格 + β=0.5 下门控对照（entropy 结果已在主队列）
GPU_ID=1 REPS=3 TAG_LIST="v3_b0.1"                         bash scripts/run_arc_v3_full.sh
GPU_ID=0 REPS=3 TAG_LIST="v3_b0.5_linear v3_b0.5_nogate"  bash scripts/run_arc_v3_full.sh

# 汇总并做噪声带判定（覆盖主网格 + 消融共 21 个 CSV）
python scripts/summarize_arc_v3.py log/arc_v3_full_Flower102_seed0_gpu0 \
                                   log/arc_v3_full_Flower102_seed0_gpu1 | tee log/arc_v3_ablation_summary.txt
```

## 10. 快速开始

```bash
# 1. 环境
conda env create -f environment.yml
conda activate otpt

# 2. 按 TPT 官方约定准备数据集，并把根目录传给入口的位置参数

# 3. 跑一次原版 O-TPT（fine-grained）
bash scripts/test_tpt_otpt_fg.sh Flower102

# 4. 跑 trust-region 网格（产出 log/trust_region_grid_*/summary.csv）
bash scripts/run_trust_region_grid.sh
```

## 11. 不在仓库内的内容

以下内容受体积或机器相关性限制，未纳入版本管理（见 `.gitignore`）：

- **CLIP 权重** `ViT-B-16.pt`（335 MB）：首次运行时由 `clip.load()` 自动下载
- **数据集**：原 `dataset/` 下均为指向本机/挂载路径的符号链接，需按 [TPT 官方仓库](https://github.com/azshue/TPT) 自行准备
- `__pycache__/`、`*.pyc`、pid/nohup/launcher 文件、`log/**/stdout/` 全量标准输出
