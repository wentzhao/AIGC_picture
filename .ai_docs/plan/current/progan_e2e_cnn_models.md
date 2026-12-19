# 端到端 CNN 对照实验与目录整理计划

> 四阶段实验已完成。混合训练将 ConvNeXt-Tiny 的现代域召回率从 1.04% 提高到 91.69%，宏平均 AP 从约 54.00% 提高到 95.55%。最终复跑中，混合 ConvNeXt-Tiny 的现代域召回和宏平均 AP 更高，clip-local 的全测试集准确率更高、真图误报率更低。 [表 1](../../../reports/progan_cnn_stage1.md) · [表 2](../../../reports/progan_cnn_stage2.md) · [表 3](../../../reports/progan_cnn_stage3.md) · [表 4](../../../reports/progan_cnn_stage4.md)

## 1. 背景与目标

当前项目使用冻结的 OpenAI CLIP `ViT-L/14` 双尺度特征与轻量局部高通残差分支（架构名 `clip-local`），交付分类头权重 `models/clip_local/weights/mixed.pt` 约 15 KB。在课程设计评审中，可能被质疑“训练参数过少、主要依赖 CLIP”。

结合课程发放的 ProGAN 训练集与本机算力（`RTX 3060 Laptop GPU`, 6 GB 显存；`E:` 盘剩余约 161 GB），本计划在不推翻现有成果的前提下，构建一条**逐级验证、以实测结果为准**的完整实验主线：

1. **阶段 1（ProGAN 同域对比）**：仅用课程发放的 `ProGAN` 数据端到端全参数微调 `ResNet-50` 和 `ConvNeXt-Tiny`，在不引入外部测试集的情况下比较两者，选出同域表现更好的模型。
2. **阶段 2（引入外部现代测试集）**：用 29 个现代生成域测试集评估纯 `ProGAN` 端到端模型，检验其跨生成器泛化表现。
3. **阶段 3（混合数据端到端训练）**：改用完整多源混合训练集（22,080 张）对 CNN 进行端到端训练（可优先跑阶段 1 胜出者，视耗时决定是否两个都跑），检验“仅扩充训练数据”能否解决泛化瓶颈。
4. **阶段 4（冻结强语义骨干方案）**：引入现有 `clip-local`（冻结双尺度 CLIP + 局部高频残差），与前三个阶段在同一套测试集上做最终横向对比。

> **报告原则**：上述四阶段是**待验证的实验叙事假设**，不预先写死阶段 3 的结论；若实际运行结果与预期不同（例如混合数据端到端 CNN 表现接近甚至优于 `clip-local`），最终报告按实测结果客观调整分析口径。

## 2. 已确认决策

| 决策项 | 已确认方案 |
| --- | --- |
| 现有 `clip-local` 迁移方式 | **直接移入** `models/clip_local/`，同步更新相对路径与相关文档（不复制 `ViT-L-14.pt`） |
| 阶段 1 训练数据 | **仅使用 `ProGAN`**（`domain == "ProGAN"`） |
| 阶段 3 训练数据 | 使用完整混合训练集 `manifests/train.csv`（22,080 张），通过脚本参数 `--domain progan` / `--domain all` 切换，**不新增额外模型文件夹** |
| 结论口径 | 以真实实验结果为准，若结果与预期流向不一致则按实测调整报告结构 |
| 已执行范围 | 四阶段实验及冻结 CLIP 的目录迁移。阶段 3 的混合训练使用 ConvNeXt-Tiny。 |

## 3. 目标目录结构

数据目录 `train/`、划分清单 `manifests/` 以及共享工具脚本保留在根目录，三个模型各自独立维护代码、权重与结果：

```text
AIGC_picture/
├── train/                      # 只读图像数据（不变）
├── manifests/                  # 统一 train/validation/test 清单（不变）
├── scripts/
│   ├── detection_data.py       # 共享：清单读写、泄漏检查、输出路径校验
│   └── detection_metrics.py    # 共享：阈值标定、指标计算、分组置信区间
├── reports/                    # 实验报告（不变）
└── models/
    ├── clip_local/             # 现有方案：双尺度 CLIP + 局部高频残差
    │   ├── train.py            # 原根目录 train.py 移入
    │   ├── evaluate.py         # 原根目录 evaluate.py 与 scripts/evaluate.py 整理
    │   ├── detection_model.py  # 原 scripts/detection_model.py 移入
    │   ├── clip/               # 原 scripts/clip/ 移入
    │   ├── weights/            # 原 weights/（ViT-L-14.pt, mixed.pt）移入
    │   ├── results/            # 原 results/mixed/ 移入
    │   └── README.md
    ├── resnet50/               # 新建：ResNet-50 端到端全参数微调
    │   ├── model.py
    │   ├── train.py            # 支持 --domain progan | all
    │   ├── evaluate.py
    │   ├── weights/            # 按数据模式区分命名（如 progan_best.pt / mixed_best.pt）
    │   ├── results/            # 分阶段保存 metrics.json / predictions.csv / training.json
    │   └── README.md
    └── convnext_tiny/          # 新建：ConvNeXt-Tiny 端到端全参数微调
        ├── model.py
        ├── train.py            # 支持 --domain progan | all
        ├── evaluate.py
        ├── weights/
        ├── results/
        └── README.md
```

迁移后需同步核对并更新的文件：`README.md`、`HANDOFF.md`、`HANDOFF_FILES.md`、`.ai_docs/rules/project_overview.md`。

```mermaid
graph TD
    A["阶段 1: 仅 ProGAN 端到端训练 (ResNet-50 与 ConvNeXt-Tiny)"] --> B["同域对比选优 (仅 ProGAN 验证与测试)"]
    B --> C["阶段 2: 引入 29 个现代生成域测试集"]
    C --> D["阶段 3: 改用混合训练集端到端训练 (--domain all)"]
    D --> E["阶段 4: 对比现有冻结方案 models/clip_local"]
    E --> F["按实测结果汇总 4 张报告对比表与结论"]
```

## 4. 四阶段数据与评估口径

| 阶段 | 训练数据 | 验证与阈值标定（FPR ≤ 6%） | 测试评估范围 | 计划对应报告表格 |
| --- | --- | --- | --- | --- |
| 阶段 1：ProGAN 同域对比 | `domain == "ProGAN"`（16,000） | `domain == "ProGAN"`（1,998） | `test.csv` 中 `ProGAN`（1,999） | 表 1：`ResNet-50` vs `ConvNeXt-Tiny` 同域对比 |
| 阶段 2：外部测试集评估 | 复用阶段 1 权重 | 复用阶段 1 阈值 | `test.csv` 中其余 29 域（762）+ 总体（2,761） | 表 2：纯 ProGAN 模型在现代生成域的泛化表现 |
| 阶段 3：混合数据端到端训练 | 完整 `manifests/train.csv`（22,080） | 完整 `manifests/validation.csv`（2,762） | 完整 `manifests/test.csv`（2,761） | 表 3：混合数据端到端 CNN 提升与剩余瓶颈 |
| 阶段 4：冻结强骨干对比 | 已有 `models/clip_local/`（混合训练） | 复用既有标定阈值 | 完整 `manifests/test.csv`（2,761） | 表 4：纯 ProGAN CNN vs 混合 CNN vs `clip-local` 总对比 |

最终评估同时报告三组数字，避免只看 ProGAN 占比 72.4% 的总体准确率：

1. **ProGAN 同域指标**（1,999 张）：Accuracy、Balanced Accuracy、Recall、FPR、AP。
2. **现代生成域汇总指标**（剔除 ProGAN 后的 29 个域，762 张）：Macro AP、Recall、FPR。
3. **全测试集总体指标与难域明细**（2,761 张）：重点列出 `FLUX.1-dev`、`imagen3`、`DALL-E-3`、`DALL-E-2`，并与现有 `clip-local`（总体 Accuracy 95.83%、分域宏 AP 94.33%）同表对比。

## 5. 两个新建 CNN 的训练配置

两套模型均适配本机 `RTX 3060 Laptop GPU`（6 GB 显存），使用 `AMP`（FP16 混合精度）、`BCEWithLogitsLoss`、输入尺寸 `224 × 224`、全参数端到端微调：

| 配置项 | `models/resnet50/` | `models/convnext_tiny/` |
| --- | --- | --- |
| 主干权重 | `torchvision.models.resnet50`（ImageNet 预训练） | `torchvision.models.convnext_tiny`（ImageNet 预训练） |
| 分类头 | `fc` 替换为 `Linear(2048, 1)` | `classifier[2]` 替换为 `Linear(768, 1)` |
| 优化器 | `AdamW(lr=1e-4, weight_decay=1e-4)` | `AdamW(lr=5e-5, weight_decay=1e-2)` |
| 学习率调度 | `CosineAnnealingLR` | `CosineAnnealingLR` |
| Batch Size | 32（如显存不足降为 16 + 梯度累积 2） | 16 + 梯度累积 2（等效 32） |
| Epochs | 10–15（按验证集 AP / Loss 保存最佳权重） | 10–15（按验证集 AP / Loss 保存最佳权重） |
| 预计权重体积 | 约 95 MB | 约 110 MB |
| 数据模式开关 | `--domain progan`（阶段 1） / `--domain all`（阶段 3） | 同左 |
| 增强选项 | 默认复用双类一致缩放与 JPEG 增强，可保留 `--aug` 开关 | 同左 |

阶段 3 使用完整混合训练集时，可在训练脚本中关注 `ProGAN` 占比过高（72.4%）的问题，必要时再决定是否补充域均衡采样对照。

所有模型权重、中间产物和日志均写入 `E:` 盘项目目录下（如 `models/<name>/weights/` 与 `models/<name>/results/`），避免占用空间紧张的 `C:`/`D:` 盘。

## 6. 分步执行计划

1. **环境检查**
   - 激活 Conda `torch_env` 环境（此前默认 `python` 未指向 `torch_env`，存在 Torch DLL 加载失败）。
   - 确认 `torch.cuda.is_available()` 为 `True`、`torchvision` 可用，且预训练权重缓存位于 `E:` 盘或可用目录。
2. **迁入 `models/clip_local/`**
   - 直接移动现有 `train.py`、`evaluate.py`、`scripts/evaluate.py`、`scripts/detection_model.py`、`scripts/clip/`、`weights/` 和 `results/mixed/` 到 `models/clip_local/`。
   - 修正 `models/clip_local/` 内指向项目根目录、`scripts/` 和 `manifests/` 的相对路径。
   - 执行一次小批量或单图推理，验证迁移后 `clip_local` 可正常加载 `weights/mixed.pt` 并输出分数。
   - 更新 `README.md`、`HANDOFF.md`、`HANDOFF_FILES.md` 和 `.ai_docs/rules/project_overview.md` 中的路径说明。
3. **阶段 1 & 2：`models/resnet50/` 与 `models/convnext_tiny/`（仅 ProGAN）**
   - 分别编写 `model.py`、`train.py`、`evaluate.py`、`README.md`，支持 `--domain progan | all`。
   - 先运行极小样本冒烟检查（确认前向/反向、显存占用、权重保存、预测 CSV 字段符合 `detection_data.PREDICTION_FIELDS`）。
   - 使用 `--domain progan` 训练两个模型，在 `ProGAN` 验证集标定阈值，在 `ProGAN` 测试集完成同域对比选优（表 1）。
   - 复用同一权重与阈值在 29 个现代生成域测试集上完成评估（表 2）。
4. **阶段 3：混合数据端到端训练（`--domain all`）**
   - 使用完整 `manifests/train.csv`（22,080 张）对阶段 1 胜出的 CNN（或两个 CNN）进行端到端全参数微调。
   - 在完整 `manifests/validation.csv` 上选最佳权重并标定阈值，在完整 `manifests/test.csv` 上评估（表 3）。
5. **阶段 4：统一汇总与报告口径校准**
   - 汇总三个模型文件夹下 `results/` 的全部指标，生成最终横向对比表（表 4：权重大小、可训练参数量、ProGAN 同域指标、29 个现代域宏 AP、总体指标、典型难域表现、推理耗时）。
   - 根据实测结果核对四阶段叙事是否成立；若实际表现与预设流向不一致，按真实证据调整报告分析结论。

## 7. 验收标准

- `models/` 下存在且仅存在三个模型文件夹：`clip_local/`、`resnet50/`、`convnext_tiny/`，各自可独立运行训练/评估。
- `models/clip_local/` 迁移后单图及测试集评估结果与迁移前一致（无重复复制 890 MB 骨干权重）。
- `models/resnet50/` 与 `models/convnext_tiny/` 均完成阶段 1（`--domain progan`）训练与阶段 2（29 个现代域）评估；至少完成阶段 1 胜出模型的阶段 3（`--domain all`）训练与评估。
- 三个模型均在同一份 `manifests/test.csv` 上完成评估，并清晰区分 ProGAN 同域与 29 个现代生成域指标。
- `train/` 保持只读，未写入任何生成产物。

## 8. 风险与注意

- **结论偏差风险**：不得预先把阶段 3 写成“混合数据训练一定很差”，需以实测指标为准；若结果超出预期，直接对比分析原因并调整报告。
- **相对路径变动**：`clip_local` 移入 `models/clip_local/` 后，原来相对于项目根目录的 `PROJECT_ROOT = Path(__file__).resolve().parent` 或 `parents[1]` 需要调整为 `parents[2]`，必须在冒烟测试中核验。
- **环境依赖**：`torch_env` 以外的 Python 环境可能存在 Torch DLL 加载错误，运行命令前需确认解释器路径。
- **磁盘空间**：`C:`/`D:` 盘剩余空间仅约 10–11 GB，如 `torchvision` 默认缓存到 `C:` 盘，运行前可设置 `TORCH_HOME` 指向 `E:` 盘目录。
- **显存占用**：`RTX 3060 Laptop` 为 6 GB 显存；若运行前有其他进程占用显存（曾观测到可用约 2.7 GB），需先释放或适当减小 batch size。
