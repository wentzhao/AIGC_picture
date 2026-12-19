# 逐文件说明（HANDOFF_FILES）

**配合阅读**：先看 [HANDOFF.md](HANDOFF.md) 了解现场演示步骤，再按本文件查具体代码、清单、报告和实验产物。

---

## 1. 根目录文件

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 项目入口与简要运行说明。 |
| [HANDOFF.md](HANDOFF.md) | 老师现场演示指南：推荐演示链路、命令、每一步讲解口径。 |
| [HANDOFF_FILES.md](HANDOFF_FILES.md) | 本文件：逐目录、逐文件说明。 |
| [requirements.txt](requirements.txt) | Python 依赖列表（在 Conda 环境 `torch_env` 中安装）。 |
| [AGENTS.md](AGENTS.md) | AI 协作开发原则与项目规则索引。 |
| [LICENSE](LICENSE) | 开源许可证。 |

---

## 2. `scripts/`（演示与通用工具）

| 文件 | 职责说明 |
| --- | --- |
| [scripts/demo_predict.py](scripts/demo_predict.py) | **现场演示主脚本**。一键加载阶段一（仅 ProGAN）、阶段三（混合 30 域）、阶段四（留出 27 域）三套 `ConvNeXt-Tiny` 权重，跑 4 张代表性测试图对比；也支持 `--image <路径>` 检测老师现场指定的任意图片。 |
| [scripts/detection_data.py](scripts/detection_data.py) | 读取 `manifests/*.csv`，校验字段完整、标签为 `0/1`、路径位于项目根目录内，并对 `sample_id`、`group_id`、`path` 做跨集合互斥检查（防数据泄漏）；也提供 JSON/CSV 写入与输出目录校验（禁止写入 `train/`）。 |
| [scripts/detection_images.py](scripts/detection_images.py) | 图像预处理与增强工具：`fit_square` 保持宽高比居中裁剪缩放到 `224×224`；`augment_image` 按图像路径和随机种子确定性地执行缩放与 JPEG 重压缩增强。 |
| [scripts/detection_metrics.py](scripts/detection_metrics.py) | 在验证集上按“真图组误报率 ≤ 6%”约束标定分类阈值（`select_threshold`），并汇总 Accuracy、Balanced Accuracy、Recall、FPR、AP 及分域宏平均 AP。 |
| [scripts/prepare_data.py](scripts/prepare_data.py) | 数据整理脚本：汇总本地数据集并生成原始划分清单。 |
| [scripts/shuffle_data.py](scripts/shuffle_data.py) | 按同源组（`group_id`）和标签分层重新打乱并切分训练/验证/测试清单。 |

---

## 3. `models/`（模型代码、权重与评估结果）

| 路径 | 职责说明 |
| --- | --- |
| [models/cnn_training.py](models/cnn_training.py) | **`ResNet-50` 与 `ConvNeXt-Tiny` 共用的训练与评估核心**。包含 `Images` 数据集、AdamW + CosineAnnealingLR、FP16 AMP、按验证 AP 选最佳轮次、真图组 FPR ≤ 6% 标定阈值、权重保存及测试评估逻辑。 |
| [models/convnext_tiny/model.py](models/convnext_tiny/model.py) | 主力模型定义：加载 ImageNet V1 预训练 `convnext_tiny`，将末层 `classifier[2]` 改为单 logit 输出。 |
| [models/convnext_tiny/train.py](models/convnext_tiny/train.py) | `ConvNeXt-Tiny` 训练命令行入口（调用 `cnn_training.train`）。 |
| [models/convnext_tiny/evaluate.py](models/convnext_tiny/evaluate.py) | `ConvNeXt-Tiny` 批量评估命令行入口（调用 `cnn_training.evaluate`）。 |
| [models/convnext_tiny/README.md](models/convnext_tiny/README.md) | `ConvNeXt-Tiny` 的参数与运行命令说明。 |
| `models/convnext_tiny/weights/` | 保存已训练权重：`progan-stage1-train/progan_best.pt`（阶段一）与 `progan-stage3-train/all_best.pt`（阶段三）。 |
| `models/convnext_tiny/results/` | 保存阶段一～四的 `training.json`、`metrics.json`、`modern_metrics.json` 与逐图 `predictions.csv`。 |
| [models/resnet50/model.py](models/resnet50/model.py) | 对照模型定义：加载 ImageNet 预训练 `resnet50`，将末层替换为单 logit 输出。 |
| [models/resnet50/train.py](models/resnet50/train.py) | `ResNet-50` 训练命令行入口。 |
| [models/resnet50/evaluate.py](models/resnet50/evaluate.py) | `ResNet-50` 批量评估命令行入口。 |
| `models/resnet50/weights/` | 保存阶段一 ProGAN 权重（`progan-stage1-train/progan_best.pt`）。 |
| `models/resnet50/results/` | 保存阶段一、阶段二、阶段四复评的指标与预测明细。 |
| `models/clip_local/` | **历史保留代码**：早期冻结 CLIP 实验实现与权重，定稿报告未采用，按要求保留不删除。 |

---

## 4. `manifests/`（正式 30 域数据划分）

| 文件 | 行数（不含表头） | 说明 |
| --- | ---: | --- |
| `manifests/train.csv` | 22,080 | 正式混合训练集（16,000 ProGAN + 6,080 现代域）。 |
| `manifests/validation.csv` | 2,762 | 正式混合验证集（1,998 ProGAN + 764 现代域），用于选轮次和标定阈值。 |
| `manifests/test.csv` | 2,761 | 正式测试集（1,999 ProGAN + 762 现代域），全部阶段共用同一份测试集。 |
| `manifests/split.json` | — | 划分元信息与统计记录。 |

所有清单统一包含 8 列：`sample_id`、`path`、`label`、`category`、`source`、`domain`、`group_id`、`split`。图片路径均相对于项目根目录。

---

## 5. `reports/`（定稿报告与阶段表格）

| 文件 | 说明 |
| --- | --- |
| [reports/AIGC伪造图像检测 实验报告_v3.docx](reports/AIGC伪造图像检测 实验报告_v3.docx) | **最新定稿报告**（已移除小组分工、嵌入 6 张高清图表）。 |
| `reports/AIGC伪造图像检测 实验报告.docx` | 旧版报告（仅作为排版模板保留）。 |
| `reports/AIGC伪造图像检测 实验报告_v2.docx` | 中间版本（关闭 Word 后可自行删除）。 |
| [reports/progan_cnn_stage1.md](reports/progan_cnn_stage1.md) | 表 1：ProGAN 同域 CNN 对照（ResNet-50 vs ConvNeXt-Tiny）。 |
| [reports/progan_cnn_stage2.md](reports/progan_cnn_stage2.md) | 表 2：ProGAN 权重跨 29 个现代生成域评估。 |
| [reports/progan_cnn_stage3.md](reports/progan_cnn_stage3.md) | 表 3：混合数据训练对 ConvNeXt-Tiny 的影响。 |
| [reports/progan_cnn_stage4.md](reports/progan_cnn_stage4.md) | 表 4：历史四组最终对照记录（含早期冻结方案，未写入 v3 报告）。 |
| [reports/progan_cnn_stage5_unseen.md](reports/progan_cnn_stage5_unseen.md) | 表 5：留出 3 个真·未见生成域（`Imagen-3`、`imagen3`、`OpenFake-Midjourney-7`）的泛化对比。 |

---

## 6. `runs/`（已清理残留，仅保留有效产物）

> 已清理 8 个早期一次性冒烟检查/旧报告构建目录（`clip-dirmove-*`、`merged-train-check-*`、`python-entry-check-*`、`standalone-check-*`、`test-*`、`torch-env-check-*`、`report_build`）以及空目录 `results/`，共释放约 **33.1 MB**。

| 目录 | 说明 |
| --- | --- |
| `runs/progan-stage1/` | 阶段一汇总产物。 |
| `runs/progan-stage2/` | 阶段二跨域评估汇总产物。 |
| `runs/progan-stage3/` | 阶段三混合训练汇总产物。 |
| `runs/progan-stage4/` | 阶段四复评核对汇总（`comparison.json`）。 |
| `runs/unseen-domain/` | **真·未见域留出实验完整产物**：`manifests/`（移出 3 域后的清单）、`weights/train-results/all_best.pt`（第 8 轮最佳权重）、`train-results/`（训练日志与验证预测）、`test-results/`（完整 2,761 张测试结果）。 |
| `runs/report-charts/` | 生成 v3 报告的 6 张高清 PNG 图表、`generate_charts.py`（matplotlib 出图脚本）和 `build_report.py`（docx 排版生成脚本）。 |
| `runs/torch-cache/` | torchvision ImageNet 预训练权重本地缓存。 |

---

## 7. `train/`（本地原始图像输入）

只读存放 `progan_train/` 与其他公开数据集（`genimage/`、`openfake/`、`synthclic/`、`synthbuster_plus/`、`ai_detector_arena/`、`coco/`、`laion_400m/` 等）的原始图像。所有训练、评估和演示脚本均默认只读访问此目录，不写入任何产物。
