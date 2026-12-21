# ARC-TPT：测试时提示调优中不确定度门控的零样本后验 KL 守恒

> 历史稿：其中的 KL 梯度公式和收益归因已由[当前修订稿](ARC-TPT_draft_zh-CN.md)更正。

**ARC-TPT: Uncertainty-Gated Zero-Shot Posterior KL Conservation for Test-Time Prompt Tuning**

> 工作论文初稿（中文）。本文所有实验结论均基于仓库内可复现的全量 CSV/JSONL 证据，主评测口径为 Flower102（2463 个测试样本）、CLIP ViT-B/16、seed=0，关键结论附 3 次独立重复的均值±标准差。
>
> 状态：初稿 v0.2（2026-12-20）。Flower102 主结果与 DTD / OxfordPets 跨数据集结果均已回填，文中没有待填的占位内容。
>
> 阅读提示：现有证据只支持 Flower102 上的阶段性结论。在另外两个数据集上，ARC-TPT 降低 ECE 的同时使准确率下降（见 6.5 节）；两个阶段的更新共用 AdamW 优化器状态，Flower102 上准确率增益的来源尚未与"多走一步更新"的效应分离（见第 7 节）。

---

## 摘要

测试时提示调优（Test-Time Prompt Tuning, TPT）通过对每个测试样本做单步熵最小化来适配冻结的 CLIP，但其适配收益可能伴随校准恶化：例如在 Flower102 上，正交化变体 O-TPT 相对零样本带来 +1.95 的准确率，却使期望校准误差（ECE）上升 1.07，且恶化主要表现为**预测保持型锐化**——在不改变 argmax 的情况下抬升置信度。近期的事后校准方法（如 ZAEC）以零样本熵为参照做单侧温度缩放，能在分布漂移严重的场景降低 ECE，但被证明严格保持排序、准确率中性，且在细粒度（fine-grained）温和失准区会因无差别软化而**过冲为欠自信**。

本文提出 **ARC-TPT**，一个在提示优化**内部**（而非事后）执行的、不确定度门控的零样本后验 KL 守恒方法。对每个测试样本，我们先在无梯度下缓存其原始视图的零样本后验 $p_{\mathrm{zs}}$ 与无参数门控 $g=H(p_{\mathrm{zs}})/\log K$；第一阶段与 O-TPT 逐字一致地完成熵最小化与 Householder 正交约束，第二阶段再以 $\beta\,g\,\mathrm{KL}(p_{\mathrm{ad}}\Vert p_{\mathrm{zs}})$ 做一次加性校正。我们从机理上证明并实证：在单步 TPT 协议下，锚点项若与熵损失同点求值，其梯度恒为零（初始点 $p_{\mathrm{ad}}\equiv p_{\mathrm{zs}}$），因此两阶段结构是该类锚定方法生效的必要条件，而非工程选择。

在 Flower102 上，ARC-TPT（β=0.1）相对 O-TPT 取得 **Acc 69.21→71.47（+2.26）、ECE 3.56→2.30（−1.26，相对降幅约 35%）**，Top-5 持平略升；在 β∈[0.1, 1.0] 跨一个数量级区间内 ECE 稳定在 2.26–2.49，表现出强超参鲁棒性。同数据头对头中，忠实复现的 ZAEC 使 ECE 反升至 4.11 且 Acc 不变，而在 Flower102 上 ARC-TPT 同时改善了准确率与校准。消融进一步表明，不确定度门控的作用是保护准确率（去门控 Acc 回落约 1.0），无参数熵门控即最优形式。
>
> 上述"准确率与校准同时改善"目前只在 Flower102 上成立。在 DTD 与 OxfordPets 上，固定 β=0.1 的 ARC-TPT 使 ECE 分别下降 1.61 与 0.56，但准确率同时下降 2.19 与 1.25，NLL 与 Brier 也变差；在 DTD 上，事后校准方法 ZAEC 和简单的后验混合都优于 ARC-TPT。此外，两个阶段的更新共用 AdamW 优化器状态，Flower102 的准确率增益中有多少来自 KL 校正、多少来自动量带来的额外更新，还需要对照实验来判定。

**关键词**：测试时适配；提示调优；CLIP；校准；期望校准误差；KL 散度；零样本锚定

---

## 1 引言

视觉语言模型（VLM）如 CLIP 以零样本方式提供了开箱即用的开放词汇识别能力。测试时适配（Test-Time Adaptation, TTA）进一步在不使用标签、不更新主干权重的前提下，针对每个测试样本调整浅层参数（最典型的是 TPT [1] 对连续提示 token 的单步优化），以换取分布偏移下的准确率增益。

然而，越来越多的系统性证据表明，TTA 的准确率增益与预测可靠性并不同步：熵最小化天然倾向于把预测分布"锐化"，在 argmax 不变的情况下抬高置信度，从而制造高置信错误、损害校准 [2,3]。这一失准形态被称为**预测保持型锐化（prediction-preserving sharpening）**[3]。我们在 Flower102 上独立复现并量化了该现象：O-TPT [4] 适配后 86.6% 的样本 argmax 与零样本一致（PA 子集），而 ECE 贡献的 91.5% 来自过自信方向。

现有修复路线可分为两类，各有硬伤：

1. **适配耦合的几何正则**（C-TPT [5]、O-TPT [4]、A-TPT [6]、SoC [7]）通过分散/正交/角度多样化类文本特征来缓解坍缩，但它们作用在文本特征几何上，并不直接约束预测后验相对零样本的漂移；我们的前期逐样本证据显示，其几何统计量跨样本近乎常量（变异系数 0.006），对样本是否被正确预测近乎无判别力（AUC≈0.50）。
2. **事后（post-hoc）校准**（SaLS [8]、ZAEC [3]）直接在适配后的 logits/后验上做缩放，机制无关、即插即用。但温度缩放一族方法**保持类排序**，因而准确率严格不变，无法回收被适配损坏的样本；且以零样本熵为单一标量目标时，在细粒度这种"轻度失准"场景会过度软化，把过自信转换成欠自信。

**我们的核心问题**是：能否在提示优化内部，以样本自身的零样本后验为锚，做一个既能压制过度锐化、又不牺牲（甚至回收）准确率的加性校正？

为此我们提出 ARC-TPT，贡献如下：

- **方法层面**：提出不确定度门控的零样本后验 KL 守恒，作为 EM + Householder 目标的加性第二阶段校正；锚点是样本自身在原始视图上的完整零样本后验（而非增强视图共识或单一熵标量），门控为零参数的归一化零样本熵。
- **机理层面**：揭示并证明单步 TPT 协议下锚点正则的"梯度静默"现象——初始点 $p_{\mathrm{ad}}\equiv p_{\mathrm{zs}}$ 使任何同点求值的锚点损失及其梯度恒为零，从而论证两阶段结构的必要性（实测校正起点 KL 由 ≈1e-5 升至 0.105）。
- **实证层面**：在 Flower102 上同时取得显著的准确率与 ECE 改善（均远超 CUDA 运行噪声带），并通过与忠实复现的 ZAEC/SaLS 同数据头对头，划清"优化内后验守恒"相对"事后标量校准"的本质边界；门控消融与 β 敏感性实验给出完整的机制必要性与鲁棒性证据。

---

## 2 相关工作

**测试时提示调优。** TPT [1] 对每个测试样本的增强视图筛选高置信子集并最小化平均熵，单步更新连续提示。后续工作主要围绕提示侧正则展开：C-TPT [5] 促进类文本特征分散，O-TPT [4] 引入 Householder 正交约束，A-TPT [6] 最大化类间角度多样性，SoC [7] 在分离特征的同时保持语义结构。这些方法都依赖可学习提示与文本特征几何，难以迁移到 cache/prototype/logit 型适配。

**TTA 的校准。** 近期工作开始系统审视 TTA 的校准代价。SaLS [8] 用零样本 logit 的极差（range）逐样本缩放适配 logits；CoTS [16] 同样以零样本预测为参照，用温度缩放缩小适配前后预测的置信度差距；ZAEC [3] 进一步指出 logit 极差只依赖最大/最小值、无法刻画完整分布，改用零样本**熵**作为逐样本锚，对被锐化的样本做单侧、保排序的最小温度恢复。Choi 等 [9] 从校准视角重写 TPT 目标，用增强视图导出的目标分布对齐原始视图预测并对抗性地纳入目标熵，但其锚点来自增强视图共识且替换了 EM，而非保留 EM 做加性校正。FPP [10] 通过数据无关的提示预训练把初始提示置入损失曲面平坦区，只改初始化；RTA [11] 用证据深度学习建模二阶不确定度；CaCoD [12] 用置信度感知的对比蒸馏；[13] 用均值-方差 margin 与文本矩匹配扩展交叉熵。

**锚定/守恒型 TTA。** MOON [14] 在 vMF 混合模型下用 KL 把类分布拉向零样本先验（Statistical Anchor），但其设置是批量/在线 transduction、对类原型参数做闭式收缩，sample-wise 仅为附录扩展，不做单样本提示梯度优化。AT-TTA [15] 面向 LLM，以带标签 support set 构建语义锚并用能量调制回放，模态与锚点来源均不同。

**与本文的定位差异。** 据我们所知，尚无工作在**单样本、单步 TPT 提示优化内**，以样本自身的**完整零样本后验**做 KL 守恒、并用零样本熵做无参数门控，且作为 EM+Householder 的**加性两阶段**校正。最接近的 ZAEC 是事后、标量熵、保排序、准确率中性的；ARC-TPT 在优化内作用于完整分布、可以改变 argmax，因而在 Flower102 上同时获得了准确率与校准收益。但在其他数据集上，这种可改变 argmax 的性质既可能纠正错误，也可能撤销阶段一已经完成的纠错（见 6.5 节）。

---

## 3 预备知识与问题定义

### 3.1 符号与 TPT/O-TPT 单步适配

设候选类集合 $\mathcal{C}=\{c_1,\dots,c_K\}$。对测试样本 $x$，冻结 CLIP 的图像/文本编码器给出类 logits $\mathbf{z}$，后验 $p=\mathrm{softmax}(\mathbf{z})$。TPT 对 $x$ 构造一批增强视图 $\{x^{(v)}\}_{v=1}^{V}$，筛选置信度最高的若干视图后最小化平均熵：

$$
\mathcal{L}_{\mathrm{EM}}=\mathrm{AvgView}\big(-\textstyle\sum_k p_k^{(v)}\log p_k^{(v)}\big).
$$

O-TPT [4] 在其上叠加 Householder 正交约束 $\lambda\,\mathcal{L}_{\mathrm{HH}}$，鼓励类文本特征正交：

$$
\mathcal{L}_{\mathrm{OTPT}}=\mathcal{L}_{\mathrm{EM}}+\lambda\,\mathcal{L}_{\mathrm{HH}},\qquad \lambda=18.
$$

每个样本仅做 $\texttt{tta\_steps}=1$ 次提示更新，更新后在原始视图上推理得到适配后验 $p_{\mathrm{ad}}$；不做任何适配（$\texttt{tta\_steps}=0$）即得到零样本后验 $p_{\mathrm{zs}}$。

### 3.2 校准度量

采用 top-label 期望校准误差（ECE，$M=20$ 个等宽置信桶，桶区间满足 $\text{lower}<\text{conf}\le\text{upper}$，与代码库 `ECE_Loss` 同口径）：

$$
\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{N}\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|.
$$

同时报告负对数似然 NLL 与 Brier 分数作为辅助。项目经验上 CUDA 运行间 ECE 标准差约 0.06，故约定 **|ΔECE|<0.3 的差异视为落在噪声带内、不可信**，关键结论须经 ≥3 次重复验证。

### 3.3 问题定义

在不访问任何标签、不更改 CLIP 主干与推理流程的前提下，为 O-TPT 增加一个加性校正项，使得在同一测试集上：(i) ECE 相对 O-TPT 显著下降（超出噪声带）；(ii) 准确率不低于 O-TPT，理想情况下回收部分被适配损坏的样本；(iii) 仅引入极少超参且对其取值鲁棒。

---

## 4 动机：逐样本证据链

本节所有数字来自 Flower102 全量 2463 样本、同 seed 同加载器的零样本/适配配对 JSONL（仓库 `log/cal_post/`、`log/cal_pair/`）。需要强调，"预测保持型锐化"作为现象命名由 ZAEC [3] 在 ImageNet-A 上提出；我们在细粒度 TPT 场景独立复现并进一步给出其对事后校准的限制。

**事实 1：适配的主要代价是过自信，而非翻转。** 零样本为 Acc 67.28 / ECE 2.52，O-TPT 适配后 69.14 / 3.53（+1.86 Acc，+1.01 ECE）。86.6% 的样本零样本与适配 argmax 一致（PA 子集）；20-bin 分解显示适配后 ECE 中过自信分量为 3.32、欠自信仅 0.21。

**事实 2：漂移与零样本不确定度强相关。** 逐样本漂移 $\mathrm{KL}(p_{\mathrm{ad}}\Vert p_{\mathrm{zs}})$ 与零样本置信度的 Spearman 相关为 −0.81；适配错误样本的平均 KL 是正确样本的 1.7 倍。即越不确定的样本，适配造成的后验漂移与过度锐化越严重——这为"按零样本不确定度加权锚定"提供了直接前提。

**事实 3：配对翻转存在可回收空间。** 适配相对零样本产生 W→C（错→对）112 例、C→W（对→错）66 例。W→C 样本平均置信度由零样本 0.415 合理升至 0.503。一个理想校正应**保留 W→C 的置信度提升、仅压制错误样本的过度锐化**——这正是统一事后温度法做不到的（它无法区分二者）。

**事实 4：几何正则前提不成立。** Householder 输出的几何量在样本间近乎常量（变异系数 CV=0.006），其对样本正确性的 AUC≈0.50，说明在文本特征几何上做自适应干预缺乏逐样本判别信息， motivate 我们转向后验空间锚定。

---

## 5 方法：ARC-TPT

### 5.1 零样本锚点与无参数门控

在对样本 $x$ 做任何适配**之前**，提示上下文仍处于初始化状态，此时在原始视图上无梯度前向，缓存：

$$
p_{\mathrm{zs}}=\mathrm{softmax}\big(f(x;\theta_{\mathrm{init}})\big),\qquad
g=\frac{H(p_{\mathrm{zs}})}{\log K}\in[0,1],\quad H(p)=-\sum_k p_k\log p_k.
$$

门控 $g$ 无需学习：高置信样本 $H(p_{\mathrm{zs}})\to 0$ 得 $g\to 0$，近乎豁免校正；不确定样本 $g\to 1$，被强力拉回锚点。备选线性门控 $g_{\mathrm{lin}}=1-\max_k p_{\mathrm{zs},k}$ 与恒等门控 $g\equiv1$ 用于消融。

### 5.2 两阶段逐样本更新

$$
\begin{aligned}
\text{阶段 1（O-TPT，逐字保留）：}\quad &\theta'=\theta-\eta\nabla_\theta\big[\mathcal{L}_{\mathrm{EM}}+\lambda\mathcal{L}_{\mathrm{HH}}\big],\\
\text{阶段 2（ARC 校正）：}\quad &\theta''=\theta'-\eta\nabla_\theta\big[\beta\,g\,\mathrm{KL}(p_{\mathrm{ad}}(\theta')\Vert p_{\mathrm{zs}})\big].
\end{aligned}
$$

其中 $\mathrm{KL}(p_{\mathrm{ad}}\Vert p_{\mathrm{zs}})=\sum_k p_{\mathrm{ad},k}\log\frac{p_{\mathrm{ad},k}}{p_{\mathrm{zs},k}}$，$\beta$ 为唯一强度超参。

**梯度形式。** 记适配 logits 为 $\mathbf{z}_{\mathrm{ad}}$，由于 $p_{\mathrm{zs}}$ 被 detach，锚点损失对 logits 的梯度有简洁形式：

$$
\frac{\partial\,\mathrm{KL}(p_{\mathrm{ad}}\Vert p_{\mathrm{zs}})}{\partial \mathbf{z}_{\mathrm{ad}}}=p_{\mathrm{ad}}-p_{\mathrm{zs}}.
$$

即第二阶段本质是把适配后验朝零样本后验做一次有向、门控加权的回缩，方向直接由两者之差给出，不引入任何可学习参数。

### 5.3 为何必须两阶段：单步锚点的梯度静默

这是本文的关键机理观察。若把锚点项与 EM 损失在**同一初始点**求和（单阶段），则在第一步求值时上下文尚未更新，$\theta=\theta_{\mathrm{init}}$，于是 $p_{\mathrm{ad}}(\theta_{\mathrm{init}})\equiv p_{\mathrm{zs}}$，从而

$$
\mathrm{KL}(p_{\mathrm{ad}}\Vert p_{\mathrm{zs}})=0,\qquad \nabla_\theta\mathrm{KL}=p_{\mathrm{ad}}-p_{\mathrm{zs}}=\mathbf 0.
$$

我们在 subset200 冒烟实验中实测该 KL≈1e-5、梯度恒为零，β=0.5/1/2 的单阶段结果与基线完全相同，实证确认了静默。改为两阶段后，阶段一的 O-TPT 步先制造真实漂移（全量 Flower102 上校正起点 KL 均值 0.105），锚点项才获得非零梯度。**因此两阶段不是工程偏好，而是单步 TPT 协议下任何"零样本锚定"生效的必要结构。**

### 5.4 与事后校准的本质区别

事后温度法（含 ZAEC）对每个样本施加 $p'=\mathrm{softmax}(\mathbf{z}_{\mathrm{ad}}/T)$，$T\ge1$ 保证类序不变，故 argmax 与 Acc 被锁死；其优化目标只是熵标量。ARC-TPT 在提示参数上做梯度步、作用于完整后验分布，**允许 argmax 改变**，因而能够回收 C→W 损坏；门控又保证高置信样本的 W→C 收益不被牵连。

---

## 6 实验

### 6.1 设置

- **数据与骨干**：主评测 Flower102（$K=102$，测试 2463 样本），CLIP ViT-B/16，上下文初始化 `a_photo_of_a`，batch 64，学习率 0.005，单步适配，seed=0。跨数据集泛化在 DTD（$K=47$）与 OxfordPets（$K=37$）上进行。
- **对照**：zero-shot（`tta_steps=0`）、O-TPT 基线（λ=18）、O-TPT+SaLS、O-TPT+ZAEC（均为离线忠实复现）、ARC-TPT 各 β 配置。
- **可靠性**：每个配置 3 次独立重复，报告均值±标准差；噪声带判定阈值 0.3。

### 6.2 Flower102 主结果

表 1：Flower102 全量结果（3 次重复，均值±标准差）。

| 配置 | Acc ↑ | ECE ↓ | Top-5 | ΔAcc | ΔECE |
|---|---|---|---|---|---|
| zero-shot | 67.28 | 2.52 | — | −1.93 | −1.04 |
| O-TPT baseline | 69.21 ± 0.05 | 3.56 ± 0.16 | 85.17 | — | — |
| **ARC-TPT β=0.1（主配置）** | **71.47 ± 0.04** | **2.30 ± 0.08** | **85.23** | **+2.26** | **−1.26** |
| ARC-TPT β=0.25 | 71.24 ± 0.04 | 2.33 ± 0.04 | 85.11 | +2.03 | −1.23 |
| ARC-TPT β=0.5 | 70.97 ± 0.03 | 2.49 ± 0.02 | 85.06 | +1.76 | −1.07 |
| ARC-TPT β=1.0 | 70.72 ± 0.07 | 2.26 ± 0.08 | 84.97 | +1.51 | −1.30 |

四个 β 点 ΔECE 全部超出噪声带 3.5 倍以上，ΔAcc 亦全部超出 0.3 噪声带；Top-5 变化仅 −0.20～+0.06，说明校正只在头部候选间重排，不破坏大类知识。ARC-TPT 突破了"用准确率换校准"的常见权衡。需要强调，这一结论只在 Flower102 上成立，不具有跨数据集普适性（见 6.5 节）。

### 6.3 与事后校准的头对头（同数据忠实复现）

表 2：Flower102 上 O-TPT 及其事后校准 vs ARC-TPT。SaLS/ZAEC 由仓库 `scripts/zaec_posthoc_sim.py` 在配对全后验上离线复现（从后验取 log 恢复 logits，温度缩放与原始 logits 严格等价）。

| 方法 | 类型 | Acc | ECE | NLL | Brier |
|---|---|---|---|---|---|
| zero-shot | — | 67.28 | 2.52 | 1.644 | 0.436 |
| O-TPT | 适配 | 69.14 | 3.53 | 1.653 | 0.413 |
| O-TPT + SaLS | 事后 | 69.14 | 2.71 | 1.643 | 0.419 |
| O-TPT + ZAEC | 事后 | 69.14 | **4.11（恶化）** | 1.606 | 0.417 |
| **ARC-TPT β=0.1** | **优化内** | **71.47** | **2.30** | — | — |

**ZAEC 过冲的机理（10/15/20/25 bin 结论一致）**：O-TPT 的 ECE 几乎全为过自信（3.32/3.53）。ZAEC 对 80.8% 被锐化样本无差别软化，虽把过自信分量压到 1.42，却制造 2.69 的欠自信分量，净 ECE 反升；其 argmax 翻转数为 0、熵恢复误差 1e-6，证明复现忠实，失效源于方法本身的目标设定（零样本熵并非校准最优，且惩罚了 W→C 的合理置信提升）。SaLS 仅部分改善（ECE 2.71）且同样 Acc 中性。ARC-TPT 则在 ECE 与 Acc 上同时占优。需客观指出：ZAEC 的设计主场是 ImageNet-A 等严重漂移（PA 样本 ECE 恶化 8–20 点），在细粒度温和失准区的过冲恰好反证了"优化内、可改变决策"路线的必要性。

### 6.4 消融实验

**门控形式（固定 β=0.5，3 次重复）。**

| 门控 | Acc | ECE | 相对 entropy 门控 |
|---|---|---|---|
| entropy（无参数，$H(p_{\mathrm{zs}})/\log K$） | 70.97 ± 0.03 | 2.49 ± 0.02 | — |
| linear（$1-\max p_{\mathrm{zs}}$） | 70.81 ± 0.03 | 2.49 ± 0.07 | Acc −0.16，ECE 持平 |
| none（恒等，$g\equiv1$） | 69.95 ± 0.09 | 2.47 ± 0.07 | Acc −1.02，ECE 持平 |

三种门控 ECE 几乎相同，但去门控 Acc 显著回落 1.02：**门控的职责是保护准确率而非改善 ECE**——它让高置信样本豁免校正、保住 W→C 收益。无参数熵门控即最优，无需引入可学习参数。

**β 超参鲁棒性。** β 从 0.1 到 1.0 跨一个数量级，ECE 始终落在 2.26–2.49 窄带；Acc 随 β 减小单调上升（70.72→71.47），曲线平滑无尖峰。β=0.1 为准确率最优点，β=0.25 运行间波动更小（std=0.04），可作稳健备选。

### 6.5 跨数据集泛化

固定 β=0.1 与 entropy 门控，不针对数据集重新调参。除特别说明外，Acc 与 ECE 为 3 次重复的均值 ± 总体标准差；NLL 与 Brier 取自第 1 次重复导出的逐样本后验。括号内为相对同数据集 O-TPT 的差值。

表 3：跨数据集结果（ViT-B/16，seed=0）。

| 数据集 | 配置 | Acc ↑ | ECE ↓ | NLL ↓ | Brier ↓ |
|---|---|---|---|---|---|
| Flower102（K=102，N=2463） | O-TPT | 69.21 ± 0.05 | 3.56 ± 0.16 | 1.653 | 0.413 |
| | ARC-TPT β=0.1 | 71.47 ± 0.04（+2.26） | 2.30 ± 0.08（−1.26） | — | — |
| DTD（K=47，N=1692） | zero-shot | 44.48 ± 0.03 | 8.17 ± 0.01 | 2.129 | 0.703 |
| | O-TPT | 45.67 ± 0.10 | 7.92 ± 0.07 | 2.203 | 0.704 |
| | ARC-TPT β=0.1 | 43.48 ± 0.08（−2.19） | 6.31 ± 0.04（−1.61） | 2.266 | 0.725 |
| OxfordPets（K=37，N=3669） | zero-shot | 88.10 ± 0.01 | 4.38 ± 0.01 | 0.457 | 0.179 |
| | O-TPT | 88.02 ± 0.01 | 2.06 ± 0.05 | 0.402 | 0.174 |
| | ARC-TPT β=0.1 | 86.77 ± 0.01（−1.25） | 1.50 ± 0.06（−0.56） | 0.521 | 0.191 |

Flower102 上 ARC-TPT 的逐样本后验尚未导出，因此 NLL 与 Brier 缺失。

**发现 1：第 4 节的前提不具有普适性。** 按第 1 次重复的后验，把 ECE 拆成过自信与欠自信两部分：

| 数据集 | zero-shot（过自信 / 欠自信） | O-TPT（过自信 / 欠自信） | 适配对 ECE 的影响 |
|---|---|---|---|
| Flower102 | 1.47 / 1.04 | 3.32 / 0.21 | 2.52 → 3.53，恶化 |
| DTD | 8.04 / 0.13 | 7.49 / 0.42 | 8.17 → 7.91，基本持平 |
| OxfordPets | 0.48 / 3.91 | 0.61 / 1.48 | 4.39 → 2.09，改善 |

"适配导致过度自信"只在 Flower102 上成立。DTD 的过度自信主要来自零样本模型本身，适配没有使其加重。OxfordPets 的零样本预测明显信心不足，适配带来的锐化反而改善了校准。

**发现 2：ARC-TPT 在两个新数据集上以准确率换取 ECE。** ECE 在三个数据集上都下降，但准确率只在 Flower102 上上升。在 DTD 与 OxfordPets 上，NLL 与 Brier 同时变差，说明预测分布作为概率预测并没有改善。在 OxfordPets 上，ARC-TPT 的平均置信度为 86.99%，与 86.75% 的准确率接近，ECE 的下降在很大程度上来自准确率降到了与置信度相当的水平。以 O-TPT 的预测为基准统计 argmax 的变化：DTD 上 ARC-TPT 纠正了 52 个样本、破坏了 90 个；OxfordPets 上纠正 17 个、破坏 63 个。KL 项把后验拉向零样本预测，同时也会撤销阶段一已经完成的纠错。

**发现 3：与简单方法的比较结果因数据集而异。** 表 4 的数字均由逐样本后验离线计算，其中重算的 ECE 与 CSV 的差值不超过 0.03，来自分箱边界处理上的差别。

表 4：ARC-TPT 与事后校准、简单混合的比较（第 1 次重复的后验）。

| 数据集 | 方法 | Acc ↑ | ECE ↓ | NLL ↓ | Brier ↓ |
|---|---|---|---|---|---|
| Flower102 | O-TPT | 69.14 | 3.53 | 1.653 | 0.413 |
| | O-TPT + SaLS | 69.14 | 2.71 | 1.643 | 0.419 |
| | O-TPT + ZAEC | 69.14 | 4.11 | 1.606 | 0.417 |
| | 零样本与适配后验混合，α=0.4 | 69.14 | 2.41 | 1.608 | 0.415 |
| | ARC-TPT β=0.1 | 71.47 | 2.30 | — | — |
| DTD | O-TPT | 45.80 | 7.91 | 2.203 | 0.704 |
| | O-TPT + SaLS | 45.80 | 7.03 | 2.183 | 0.697 |
| | O-TPT + ZAEC | 45.80 | 5.13 | 2.167 | 0.695 |
| | 零样本与适配后验混合，α=0.6 | 46.51 | 5.91 | — | — |
| | ARC-TPT β=0.1 | 43.56 | 6.29 | 2.266 | 0.725 |
| OxfordPets | O-TPT | 88.01 | 2.09 | 0.402 | 0.174 |
| | O-TPT + SaLS | 88.01 | 3.81 | 0.403 | 0.177 |
| | O-TPT + ZAEC | 88.01 | 4.57 | 0.401 | 0.176 |
| | 零样本与适配 logit 插值，α=0.1 | 88.06 | 2.23 | — | — |
| | ARC-TPT β=0.1 | 86.75 | 1.43 | 0.521 | 0.191 |

α 是零样本一方的权重，表中列出的是各组中 ECE 最低的取值。

- Flower102：简单的后验混合最高只达到 69.22 的准确率（ECE 3.35）；ECE 最低时为 2.41（准确率 69.14）。两者都不能解释 ARC-TPT 的 71.47 / 2.30，所以 ARC-TPT 在该数据集上的增益不是"与零样本预测做集成"的结果。
- DTD：事后 ZAEC（45.80 / 5.13）和不需要任何梯度步的后验混合（46.51 / 5.91）在准确率、ECE、NLL 和 Brier 上都优于 ARC-TPT（43.56 / 6.29）。
- OxfordPets：ZAEC 与 SaLS 都使 ECE 变差，与 Flower102 上的过冲现象一致。ARC-TPT 的 ECE 最低（1.43），但准确率、NLL 和 Brier 均不如 O-TPT。

**对论文主张的影响。** 第 3.3 节的目标 (ii)"准确率不低于 O-TPT"在 DTD 与 OxfordPets 上没有达成。现有证据支持的表述是：ARC-TPT 在 Flower102 上同时提高准确率并降低 ECE；在另外两个细粒度数据集上，固定 β=0.1 时它以准确率下降换取 ECE 下降。它在哪些条件下能够保留准确率，以及 Flower102 的增益是否来自 KL 校正本身，都需要第 7 节列出的对照实验来回答。

---

## 7 讨论与局限

- **计算开销**：第二阶段仅增加一次原始视图前向与一次反向，锚点缓存无梯度；不增加可学习参数。精确 wall-clock 开销将在终稿补充。
- **证据广度**：全部结果来自 ViT-B/16、seed=0 的三个细粒度数据集。文中的"3 次重复"是同一随机种子下的重复运行，其标准差只反映 CUDA 运行间的波动，不代表跨随机种子的变异。跨种子、跨骨干网络以及分布偏移数据集上的结果均缺失。ZAEC 过冲的现象只在 Flower102 与 OxfordPets 上观察到；在 DTD 上，ZAEC 使 ECE 从 7.91 降到 5.13。
- **优化器状态混杂（尚未排除）**：两个阶段共用同一个 AdamW 优化器（默认 β1=0.9、β2=0.999），阶段二开始时，优化器的一阶矩和二阶矩中仍保留阶段一梯度的信息。按偏差修正后的更新量推算，阶段二的更新方向约为 (0.47·g1 + 0.53·g2) / sqrt(0.5·g1² + 0.5·g2²)，其中 g1、g2 分别是两个阶段的梯度，运算逐元素进行。即使阶段二的梯度 g2 为零，提示词仍会沿阶段一的方向再移动约 0.67 倍的阶段一步长。因此现有结果无法区分 Flower102 上的增益有多少来自 KL 校正、多少来自"多走了一步"。需要补充的对照包括：两步 O-TPT、校正权重设为 0 的 ARC-TPT、阶段二之前重置优化器状态。
- **撤销正确的纠错**：KL 项把后验拉向零样本预测。当零样本预测错误而阶段一已经纠正时，这一项会惩罚有益的变化。6.5 节的翻转统计显示，在 DTD 与 OxfordPets 上，这种撤销多于它带来的纠正。能否根据多个增强视图是否一致支持新的预测来减弱回拉，是一个有待验证的假设。
- **与 ZAEC 的串联**：ARC-TPT 作用于优化内，ZAEC 作用于事后，二者可以叠加。离线计算的结果是：串联后 DTD 的 ECE 从 6.29 降到 3.36，OxfordPets 则从 1.43 升到 4.31，准确率都不变。串联是否有益取决于数据集。
- **理论边界**：本文给出单步梯度静默的必要性论证与 $p_{\mathrm{ad}}-p_{\mathrm{zs}}$ 梯度解释，完整的收敛/校准界分析留待未来工作。

## 8 结论

我们提出 ARC-TPT，在 TPT 提示优化内部以无参数零样本熵门控执行零样本后验 KL 守恒，并论证了两阶段结构在单步协议下的必要性。在 Flower102 上，它同时提升了准确率（+2.26）与校准（ECE −1.26），β 在 0.1 到 1.0 之间表现稳定，门控保护准确率的作用得到了消融实验的支持。
>
> 这些结论的适用范围有限。在 DTD 与 OxfordPets 上，固定的 β=0.1 使 ECE 下降的同时准确率下降 1.25–2.19，NLL 与 Brier 变差；在 DTD 上不如事后 ZAEC 和简单的后验混合。Flower102 上的增益也还没有与"额外一步更新"的效应分离。在完成优化器状态对照和跨随机种子验证之前，ARC-TPT 应被视为一个有前景但证据尚不充分的初步结果。

---

## 参考文献

[1] Shu et al. *Test-Time Prompt Tuning for Zero-Shot Generalization in Vision-Language Models.* NeurIPS 2022.
[2] Sheng et al. *A Systematic Benchmark of Calibration in VLM Test-Time Adaptation.* 2026.
[3] Jiang et al. *Respect Your Zero-Shot Uncertainty: Conservative Calibration for Test-Time-Adapted Vision-Language Models (ZAEC).* arXiv:2608.05945, 2026.
[4] Sharifdeen et al. *Orthogonal Test-Time Prompt Tuning (O-TPT).* 2025.
[5] Yoon et al. *C-TPT: Calibrated Test-Time Prompt Tuning.* 2024.
[6] Ahamed et al. *Angular Test-Time Prompt Tuning (A-TPT).* 2026.
[7] Fillioux et al. *SoC: Semantic-Orthogonal Control for Test-Time Prompt Tuning.* 2026.
[8] Murugesan et al. *SaLS: Sharpening while Learning to Scale.* 2024.
[9] Choi et al. *Rethinking the Test-Time Prompt Tuning Objective from the Perspective of Calibration.* arXiv:2608.30230, 2026.
[10] Jang et al. *Improving Calibration in TPT via Data-Free Flatness-Aware Prompt Pretraining (FPP).* CVPR 2026.
[11] You et al. *Reliable Test-time Adaptation via Evidential Uncertainty Modeling (RTA).* CVPR 2026.
[12] Wang et al. *Confidence-Aware Contrastive Distillation for Test-time Prompt Tuning (CaCoD).* PMLR 2025.
[13] *Towards Calibrating Prompt Tuning of Vision-Language Models.* arXiv:2602.19024, 2026.
[14] *Von Mises-Fisher Mixture Model with Dynamic Shrinkage for Realistic Test-Time Transduction (MOON).* arXiv:2607.15851, 2026.
[15] *AT-TTA: Dual-View Anchor-Tethered Test-Time Adaptation for LLMs.* EMNLP 2026.
[16] *Bridging the Confidence Gap: Temperature Scaling for Calibrating Test-Time Prompt Tuning (CoTS).* arXiv:2609.17386, 2026.

## 附录 A 复现命令与产物索引

```bash
# Flower102 主网格 + 消融（每点 3 重复）
GPU_ID=0 REPS=3 TAG_LIST="otpt_baseline v3_b0.5" bash scripts/run_arc_v3_full.sh
GPU_ID=1 REPS=3 TAG_LIST="v3_b0.1 v3_b0.25 v3_b1" bash scripts/run_arc_v3_full.sh
# 汇总（21 CSV，噪声带判定）
python scripts/summarize_arc_v3.py log/arc_v3_full_Flower102_seed0_gpu0 log/arc_v3_full_Flower102_seed0_gpu1
# ZAEC/SaLS 离线头对头
python scripts/zaec_posthoc_sim.py
# 跨数据集逐样本分析：前提检查、事后校准头对头、翻转统计、简单混合基线
python scripts/analyze_multi_posthoc.py
# 跨数据集
GPU_ID=0 DATASET=DTD  REPS=3 DUMP_POST=1 TAG_LIST="zeroshot otpt_baseline v3_b0.1" bash scripts/run_arc_v3_multidata.sh
GPU_ID=1 DATASET=Pets REPS=3 DUMP_POST=1 TAG_LIST="zeroshot otpt_baseline v3_b0.1" bash scripts/run_arc_v3_multidata.sh
```

证据目录：`log/arc_v3_full_*`（主网格/消融 CSV）、`log/arc_v3_ablation_summary.txt`（汇总）、`log/cal_post/`（配对全后验 JSONL）、`log/zaec_headtohead/zaec_report.txt`（Flower102 事后校准头对头）、`log/arc_v3_multi_*`（DTD / OxfordPets 跨数据集 CSV）、`log/arc_v3_multi_posthoc.txt`（跨数据集逐样本分析）。逐样本后验 JSONL 体积较大，未纳入仓库，可按附录命令重新导出。
