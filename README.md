<div align="center">

# AIGC 伪造图像检测

### Detection of AI-Generated Images

*从同域近乎满分，到跨域几乎失效，再到混合缓解与真·未见域泛化边界的系统实验报告*

![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Models](https://img.shields.io/badge/Backbone-ResNet--50%20%7C%20ConvNeXt--Tiny-2B5C8F?style=flat-square)
![Domains](https://img.shields.io/badge/Domains-ProGAN%20%2B%2029%20Modern-2E8B8B?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-6B7280?style=flat-square)

</div>

---

> **核心发现一览**
>
> | ProGAN 同域平衡准确率 | 仅 ProGAN 跨 29 现代域宏 AP | 混合训练 29 现代域宏 AP | 留出 3 个真·未见域宏 AP 变化 |
> | :---: | :---: | :---: | :---: |
> | **99.95%** | **54.00%** | **95.55%** | **89.35% → 74.06% (−15.28 pp)** |

---

## 目录

- [一、实验介绍](#一实验介绍)
- [二、方法与实验设计](#二方法与实验设计)
  - [2.1 任务定义与数据划分](#21-任务定义与数据划分)
  - [2.2 端到端 CNN 方案与四阶段流程](#22-端到端-cnn-方案与四阶段流程)
  - [2.3 图像预处理、增强与训练配置](#23-图像预处理增强与训练配置)
  - [2.4 评估指标与阈值标定策略](#24-评估指标与阈值标定策略)
- [三、实验与结果分析](#三实验与结果分析)
  - [3.1 阶段一：ProGAN 同域对照实验](#31-阶段一progan-同域对照实验)
  - [3.2 阶段二：跨现代生成域零样本测试](#32-阶段二跨现代生成域零样本测试)
  - [3.3 阶段三：混合数据训练改善](#33-阶段三混合数据训练改善)
  - [3.4 阶段四：留出未见生成域验证](#34-阶段四留出未见生成域验证)
- [四、实验总结与局限性讨论](#四实验总结与局限性讨论)
- [五、快速运行与现场演示](#五快速运行与现场演示)
- [六、项目结构](#六项目结构)
- [七、参考文献](#七参考文献)

---

## 一、实验介绍

随着生成对抗网络（GAN）和扩散模型（Diffusion / Flow Matching）的快速发展，AI 生成图像的视觉逼真度已经很难仅凭肉眼稳定分辨。本实验面向静态图像真伪判别任务，将每张输入图像二分类为 **真实照片（标签 0）** 或 **整图 AI 生成图（标签 1）**。核心目标是在控制真实照片误报率的前提下，尽量提高对 AI 生成图像的检出能力，并进一步检验模型面对新型生成器时的跨生成器泛化表现。

围绕这一目标，本实验采用两条经典的端到端卷积神经网络（CNN）方案——**ResNet-50** 与 **ConvNeXt-Tiny**，设计并完成了四个递进阶段的系统实验：

1. **阶段一（同域对照）**：在 ProGAN 同域数据上对比两套模型的基础检测能力与训练效率；
2. **阶段二（跨域失效）**：将仅由 ProGAN 训练的权重直接迁移到 29 个现代生成域进行零样本测试，暴露单源模型的跨域失效现象；
3. **阶段三（混合缓解）**：对性能与效率更优的 ConvNeXt-Tiny 引入 30 域混合数据全参数微调，量化多源数据带来的改善；
4. **阶段四（真·未见域验证）**：将两个代表性现代生成器家族整体移出训练集和验证集，重新训练并评估，定量揭示模型对已见及同源生成分布的依赖边界。

---

## 二、方法与实验设计

### 2.1 任务定义与数据划分

实验数据由 ProGAN 图像（来自 CNNDetection 的 `progan_train` 子集）与公开现代生成图像数据集（包括 GenImage、OpenFake 等来源）汇总构成，共覆盖 **30 个生成域**（1 个 ProGAN 域 + 29 个现代生成域，涵盖 `FLUX.1-dev`、`FLUX.1-schnell`、`imagen3`、`Imagen-3`、`DALL-E-2`、`DALL-E-3`、`OpenFake-Midjourney-7`、`SD3-Medium`、`Stable-Diffusion-1.4`、`Adobe-Firefly` 等）。每张图像仅进入训练、验证、测试三个集合中的一个。

为防止同一张照片的不同版本或相关样本同时出现在训练集与测试集中造成虚高指标，数据划分脚本对 `sample_id`、`group_id` 和图像路径三个字段执行严格互斥检查，确保三个集合之间零重叠。正式混合清单共包含 **27,603 张** 图像：

| 划分 | ProGAN | 29 个现代域 | 合计 | 主要用途 |
| --- | ---: | ---: | ---: | --- |
| 训练集 (`train.csv`) | 16,000 | 6,080 | 22,080 | 模型参数微调训练 |
| 验证集 (`validation.csv`) | 1,998 | 764 | 2,762 | 选择最佳轮次与标定分类阈值 |
| 测试集 (`test.csv`) | 1,999 | 762 | 2,761 | 最终指标评估（全部阶段共用） |
| **总计** | **19,997** | **7,606** | **27,603** | **30 个生成域全覆盖** |

下图展示了从正式测试集中抽取的 4 张代表性样本（与现场演示脚本 `scripts/demo_predict.py` 完全一致），对比原始图像与实际送入网络的 `224×224` 居中裁剪输入：

<div align="center">
  <img src="reports/assets/fig0_input_samples.png" alt="输入数据示例与预处理对比" width="96%">
  <br>
  <sub><b>图 1</b>　输入数据示例（上：原始图像与分辨率；下：保持宽高比居中裁剪后的 224×224 网络实际输入）</sub>
</div>

### 2.2 端到端 CNN 方案与四阶段流程

| 模型 | 核心架构特点 | 可训练参数 | 权重大小 | 初始化方式 |
| --- | --- | ---: | ---: | --- |
| **ResNet-50** | 残差连接 + 标准卷积 | 23,510,081 | 90.0 MiB | ImageNet 预训练全参微调 |
| **ConvNeXt-Tiny** | 大核深度可分离卷积 + LayerNorm | 27,820,897 | 106.2 MiB | ImageNet V1 预训练全参微调 |

两者均将分类头末层替换为单 logit 二分类输出，并复用同一套训练、验证与评估骨架。两套网络的详细结构如图 2 和图 3 所示，整体四阶段实验流程如图 4 所示：

<div align="center">
  <img src="reports/assets/fig_arch_resnet50.png" alt="ResNet-50 网络结构图" width="98%">
  <br>
  <sub><b>图 2</b>　ResNet-50 端到端检测网络架构与 Bottleneck 残差模块</sub>
</div>

<div align="center">
  <img src="reports/assets/fig_arch_convnext_tiny.png" alt="ConvNeXt-Tiny 网络结构图" width="98%">
  <br>
  <sub><b>图 3</b>　ConvNeXt-Tiny 端到端检测网络架构与 ConvNeXt 模块</sub>
</div>


<div align="center">
  <img src="reports/assets/fig1_pipeline.png" alt="四阶段递进实验流程图" width="96%">
  <br>
  <sub><b>图 4</b>　四阶段递进实验流程图</sub>
</div>

### 2.3 图像预处理、增强与训练配置

- **在线数据增强（两类对称）**：按图像路径和随机种子确定性地应用缩放（缩放因子从 `0.65 / 0.8 / 1.0 / 1.2` 中选取，Lanczos 重采样）和 JPEG 重压缩（保留原图或质量 `70 / 85 / 95`，`4:4:4` 编码），减少模型对单一分辨率或压缩痕迹的过拟合风险。
- **输入规格**：保持宽高比居中裁剪并缩放到 `224 × 224`，按 ImageNet 均值和标准差归一化。
- **训练超参数**：`AdamW`（学习率 `5×10⁻⁵`，权重衰减 `0.01`）+ `CosineAnnealingLR`，FP16 自动混合精度训练 **10 轮**，实际批大小 `16`、梯度累积步数 `2`（等效批大小 `32`），固定随机种子 `17`。

### 2.4 评估指标与阈值标定策略

实验同时报告阈值无关的排序指标（**AP**、分域等权平均的 **Macro AP**）与阈值相关的分类指标（**Accuracy**、**Balanced Accuracy**、**Recall**、**FPR**）。每轮在验证集上按 AP 选最佳权重（平局取验证损失更低者）；在最佳权重上，以 **“验证集真图组误报率 ≤ 6.00%”** 为约束标定阈值，测试集严格复用该阈值而不做重新调优。

---

## 三、实验与结果分析

### 3.1 阶段一：ProGAN 同域对照实验

在 16,000 张 ProGAN 图像上分别微调两套模型，在 1,998 张验证图上选优标定阈值，最终于 1,999 张同域测试图（999 张真图、1,000 张生成图）上评估：

| 模型 | 最佳轮次 | 训练耗时 | 验证集 FPR | Accuracy | Balanced Acc | Recall | FPR | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 9 | 78.6 min | 0.60% | 99.75% | 99.75% | 100.00% | 0.50% | 99.9977% |
| **ConvNeXt-Tiny** | **6** | **19.4 min** | **0.10%** | **99.95%** | **99.95%** | **99.90%** | **0.00%** | **99.9999%** |

同域测试下两套模型均接近满分：ResNet-50 误报 5 张、漏检 0 张；ConvNeXt-Tiny 误报 0 张、漏检 1 张，且训练耗时仅 **19.4 分钟**（约为 ResNet-50 的四分之一）。因此，后续混合训练与留出实验选取 **ConvNeXt-Tiny** 作为主力模型推进。

### 3.2 阶段二：跨现代生成域零样本测试

直接加载阶段一保存的两套 ProGAN 最佳权重与阈值，在 **29 个现代生成域（762 张测试图：377 张真图、385 张生成图）** 上进行零样本评估：

| 模型 | 测试范围 | 样本数 | Accuracy | Balanced Acc | Recall | FPR | Macro AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 29 个现代域 | 762 | 48.29% | 48.77% | 3.12% (12/385) | 5.57% (21/377) | 54.10% |
| ConvNeXt-Tiny | 29 个现代域 | 762 | 50.00% | 50.52% | 1.04% (4/385) | 0.00% (0/377) | 54.00% |

> **关键现象**：单源 ProGAN 训练得到的模型主要依赖该类 GAN 特有的伪影线索，一旦面对扩散模型、Flow Matching 等现代生成机制，召回率暴跌至 **1%–3%**，宏平均 AP 接近随机猜测（约 **54%**）。

<div align="center">
  <img src="reports/assets/fig2_stage123_metrics.png" alt="阶段一至阶段三核心指标对比" width="90%">
  <br>
  <sub><b>图 5</b>　阶段一至阶段三核心指标对比（Macro AP、Recall 与 FPR）</sub>
</div>

### 3.3 阶段三：混合数据训练改善

使用全部 30 个生成域的混合训练集（22,080 张图）重新对 ConvNeXt-Tiny 进行全参数微调。最佳权重来自第 10 轮，验证集标定阈值为 `0.0991209`（验证真图组 FPR `5.59%`）。在同一份 2,761 张测试图上对照结果如下：

| 训练数据 | 测试范围 | 样本数 | Accuracy | Balanced Acc | Recall | FPR | Macro AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅 ProGAN | ProGAN | 1,999 | 99.95% | 99.95% | 99.90% | 0.00% | 99.9999% |
| 仅 ProGAN | 29 个现代域 | 762 | 50.00% | 50.52% | 1.04% | 0.00% | 54.00% |
| 仅 ProGAN | 全测试集 | 2,761 | 86.16% | 86.21% | 72.42% | 0.00% | 55.53% |
| 混合数据 | ProGAN | 1,999 | 99.05% | 99.05% | 100.00% | 1.90% | 99.9998% |
| **混合数据** | **29 个现代域** | **762** | **86.22%** | **86.16%** | **91.69%** | **19.36%** | **95.55%** |
| **混合数据** | **全测试集** | **2,761** | **95.51%** | **95.50%** | **97.69%** | **6.69%** | **95.70%** |

混合训练后，29 个现代域的宏平均 AP 提升了 **+41.55 pp**，召回率提升了 **+90.65 pp**（检出数由 `4/385` 增至 `353/385`）；同时现代域真图误报率也升至 **19.36%（73/377）**，体现出统一阈值下“提高检出率 vs 控制误报率”的权衡。

| 生成域 | 仅 ProGAN 检出 | 混合训练检出 | 混合训练误报 | AP（仅 ProGAN → 混合） |
| --- | ---: | ---: | ---: | ---: |
| `FLUX.1-dev` | 0/18 | 18/18 | 5/18 | 51.01% → 95.65% |
| `imagen3` | 0/20 | 15/20 | 6/20 | 49.90% → 87.63% |
| `DALL-E-3` | 2/14 | 14/14 | 2/14 | 57.73% → 100.00% |
| `DALL-E-2` | 0/49 | 43/49 | 7/49 | 46.92% → 92.78% |

<div align="center">
  <img src="reports/assets/fig3_key_domains_ap.png" alt="重点现代生成域 AP 对比" width="84%">
  <br>
  <sub><b>图 6</b>　重点现代生成域 AP 对比（仅 ProGAN vs 混合数据训练）</sub>
</div>

<br>

<div align="center">
  <img src="reports/assets/fig5_confusion_matrices.png" alt="ConvNeXt-Tiny 混合训练测试集混淆矩阵" width="84%">
  <br>
  <sub><b>图 7</b>　ConvNeXt-Tiny 混合训练模型测试集混淆矩阵</sub>
</div>

### 3.4 阶段四：留出未见生成域验证

阶段三的 29 个现代测试域在混合训练集中均有同域样本，衡量的是“已覆盖多源域的留出样本性能”。为定量检验模型对 **真正未知生成器** 的泛化能力，本阶段将两个代表性现代生成器家族整体移出训练集和验证集：

- **留出域（3 个条目，2 个生成器家族）**：`Imagen-3`、`imagen3`、`OpenFake-Midjourney-7`（移出训练图 806 张 / 占比 3.65%，验证图 113 张）
- **保留域（27 个）**：`ProGAN` + 其余 26 个现代域
- **测试集**：保持原始 `test.csv`（2,761 张）不变，与阶段三模型逐图对齐对比

留出实验共训练 10 轮（耗时 50.5 分钟），最佳权重来自第 8 轮（验证 AP = `99.71%`），验证标定阈值 `0.0270148`（验证真图组 FPR `5.98%`）。

<div align="center">
  <img src="reports/assets/fig4_training_curves.png" alt="混合训练与留出实验训练曲线" width="94%">
  <br>
  <sub><b>图 8</b>　混合训练与留出实验的训练/验证损失及验证 AP 曲线</sub>
</div>

#### 分组对比结果

| 测试范围 | 模型 | 样本数 | Accuracy | Recall | FPR | 合并 AP | Macro AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ProGAN | 原混合（已见） | 1,999 | 99.05% | 100.00% | 1.90% | 100.00% | 100.00% |
| ProGAN | 留出实验（3 域未见） | 1,999 | 99.25% | 100.00% | 1.50% | 100.00% | 100.00% |
| 其余 26 现代域 | 原混合（已见） | 661 | 87.44% | 93.67% | 18.84% | 95.59% | 96.27% |
| 其余 26 现代域 | 留出实验（3 域未见） | 661 | 87.75% | 95.48% | 20.06% | 95.60% | 95.37% |
| **留出 3 域** | 原混合（已见） | **101** | **78.22%** | **79.25%** | **22.92%** | **88.89%** | **89.35%** |
| **留出 3 域** | **留出实验（真·未见）** | **101** | **62.38%** | **62.26%** | **37.50%** | **73.77%** | **74.06%** |
| 全测试集 | 原混合（已见） | 2,761 | 95.51% | 97.69% | 6.69% | 99.49% | 95.70% |
| 全测试集 | 留出实验（3 域未见） | 2,761 | 95.15% | 97.47% | 7.19% | 99.32% | 93.40% |

#### 留出 3 域逐域明细

| 留出域 | 样本数 | 模型 | Accuracy | Recall | FPR | AP | AP 变化 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `Imagen-3` | 36 | 原混合（已见） | 80.56% | 83.33% (15/18) | 22.22% (4/18) | 83.99% | — |
| `Imagen-3` | 36 | 留出实验（未见） | **55.56%** | **55.56% (10/18)** | **44.44% (8/18)** | **66.46%** | **−17.53 pp** |
| `imagen3` | 40 | 原混合（已见） | 72.50% | 75.00% (15/20) | 30.00% (6/20) | 87.63% | — |
| `imagen3` | 40 | 留出实验（未见） | **55.00%** | **55.00% (11/20)** | **45.00% (9/20)** | **59.86%** | **−27.77 pp** |
| `OpenFake-Midjourney-7` | 25 | 原混合（已见） | 84.00% | 80.00% (12/15) | 10.00% (1/10) | 96.43% | — |
| `OpenFake-Midjourney-7` | 25 | 留出实验（未见） | **84.00%** | **80.00% (12/15)** | **10.00% (1/10)** | **95.88%** | **−0.55 pp** |

<div align="center">
  <img src="reports/assets/fig6_unseen_comparison.png" alt="留出 3 个现代域对比" width="94%">
  <br>
  <sub><b>图 9</b>　留出 3 个现代域在已见与真·未见条件下的 AP 和准确率对比</sub>
</div>

拆解分析可见：

1. **已见域不受影响**：`ProGAN`（99.05% → 99.25%）与其余 26 个现代域（87.44% → 87.75%）基本持平，排除了“移出少量样本导致整体能力下降”的干扰。
2. **真·未见家族大幅退化**：彻底移出 `Imagen-3` 与 `imagen3` 后，训练集不再含任何 Imagen 系列样本，两者测试准确率双双跌至约 **55%**（接近随机猜测），AP 分别暴跌 **17.53 pp** 和 **27.77 pp**。
3. **同源数据可能提供隐性线索**：`OpenFake-Midjourney-7` 的准确率（84.00%）和 AP（96.43% → 95.88%）几乎未受影响，一个合理解释是训练集中仍保留了同来源数据集 `OpenFake` 下的其他生成器样本，模型可能借用了相近来源的分布或后处理线索（尚未通过整源留出实验进一步验证）。

---

## 四、实验总结与局限性讨论

- **单源同域极强**：ResNet-50 与 ConvNeXt-Tiny 在 ProGAN 同域测试集分别取得 **99.75%** 与 **99.95%** 的平衡准确率，ConvNeXt-Tiny 训练速度约快 4 倍。
- **跨生成器零样本几乎失效**：仅由 ProGAN 训练的权重直接测试 29 个现代域时，宏平均 AP 跌至约 **54%**，召回率仅 **1%–3%**。
- **多源混合训练显著缓解但存在误报代价**：引入 30 域混合数据后，ConvNeXt-Tiny 现代域宏平均 AP 升至 **95.55%**、召回率升至 **91.69%**，真图误报率升至 **19.36%**。
- **真·未见生成器泛化仍是核心瓶颈**：彻底移出 `Imagen-3` 系列后准确率跌至约 **55%**；当前 CNN 检测器仍明显依赖训练集见过（或同源相近）的生成分布。

**局限性与后续方向**：阶段三与阶段四仅使用 ConvNeXt-Tiny 完成，未补跑 ResNet-50 混合对照；关于 `OpenFake` 同源线索的解释有待整源留出实验验证。后续可探索频域/残差特征融合、更强的对抗性后处理增强以及通用视觉基础模型表征，以提升对未知生成器的稳健性。

---

## 五、快速运行与现场演示

> **说明**：原始图像数据集（`train/`）与大体积权重（`.pt`）因体积限制未上传至仓库。在本地准备好环境、数据和权重后，可直接运行以下命令：

```bash
# 安装依赖（推荐在 Conda 环境 torch_env 中）
pip install -r requirements.txt

# 一键运行 4 张代表图的三权重对照（仅 ProGAN / 混合 30 域 / 留出 27 域）
python -m scripts.demo_predict

# 检测任意单张图片
python -m scripts.demo_predict --image "path/to/photo.jpg"

# 复现 ConvNeXt-Tiny 训练与完整测试集评估
python -m models.convnext_tiny.train --domain all --device cuda
python -m models.convnext_tiny.evaluate --domain all --checkpoint models/convnext_tiny/weights/progan-stage3-train/all_best.pt --device cuda
```

---

## 六、项目结构

```text
AIGC_picture/
├─ models/
│  ├─ cnn_training.py              # ResNet-50 与 ConvNeXt-Tiny 共用训练与评估逻辑
│  ├─ convnext_tiny/               # 主力模型（model.py / train.py / evaluate.py）
│  ├─ resnet50/                    # 对照模型（model.py / train.py / evaluate.py）
│  └─ clip_local/                  # 历史保留代码（报告未采用，未删除）
├─ scripts/
│  ├─ demo_predict.py              # 单图三权重现场演示脚本
│  ├─ detection_data.py            # 清单读取与跨集合互斥检查
│  ├─ detection_images.py          # 居中裁剪与缩放/JPEG 在线增强
│  ├─ detection_metrics.py         # 验证阈值标定与指标计算
│  ├─ prepare_data.py              # 原始数据整理
│  └─ shuffle_data.py              # 按 group_id 分层划分
├─ manifests/                      # 正式 30 域划分（train / validation / test.csv）
├─ reports/
│  ├─ assets/                      # README 内嵌的 6 张高清实验图表
│  ├─ progan_cnn_stage1.md         # 表 1：ProGAN 同域对照
│  ├─ progan_cnn_stage2.md         # 表 2：跨 29 个现代生成域评估
│  ├─ progan_cnn_stage3.md         # 表 3：混合数据训练改善
│  └─ progan_cnn_stage5_unseen.md  # 表 5：留出 3 个未见生成域验证
├─ requirements.txt
└─ LICENSE
```

---

## 七、参考文献

1. He K, Zhang X, Ren S, et al. *Deep Residual Learning for Image Recognition*. CVPR, 2016: 770–778.
2. Liu Z, Mao H, Wu C Y, et al. *A ConvNet for the 2020s*. CVPR, 2022: 11976–11986.
3. Wang S Y, Wang O, Zhang R, et al. *CNN-Generated Images Are Surprisingly Easy to Spot... for Now*. CVPR, 2020: 8695–8704.
4. Karras T, Aila T, Laine S, et al. *Progressive Growing of GANs for Improved Quality, Stability, and Variation*. ICLR, 2018.
5. Zhu M, Chen H, Yan Q, et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. NeurIPS, 2023.
6. Livernoche V, Arodi A, Musulan A, et al. *OpenFake: An Open Dataset and Platform Toward Real-World Deepfake Detection*. 2025.
7. Rombach R, Blattmann A, Lorenz D, et al. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR, 2022: 10684–10695.
8. Loshchilov I, Hutter F. *Decoupled Weight Decay Regularization*. ICLR, 2019.
9. Saito T, Rehmsmeier M. *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. PLOS ONE, 2015, 10(3): e0118432.
