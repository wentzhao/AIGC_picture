# 项目概览

项目区分真实照片和整图 AI 生成图。当前运行版本使用混合数据训练的双尺度 CLIP 分类头和局部高通残差分支。

- `models/clip_local/` 包含原有冻结 CLIP 实验。`clip/` 保存 CLIP 实现，`weights/ViT-L-14.pt` 是本地骨干，`weights/mixed.pt` 保存交付分类头和阈值。训练与评估使用 `torch_env` 中的 PyTorch、NumPy 和通过 `requirements.txt` 安装的依赖。
- `models/clip_local/evaluate.py` 提供单图推理、批量评分和指标诊断。`models/clip_local/train.py` 从本地清单提取冻结的 CLIP 特征并训练混合数据分类头。
- `scripts/detection_data.py` 管理清单和划分检查，`models/clip_local/detection_model.py` 定义项目模型及预处理，`scripts/detection_metrics.py` 计算指标和阈值。
- 用户提供的 ProGAN 图像位于 `train/progan_train/`，公开图像按来源保存在 `train/` 的同级子目录。`manifests/` 描述正式训练、验证、测试划分，图片路径相对于项目根目录。
- `models/clip_local/results/` 保存已有实验结果。新产物写入 `runs/`，运行脚本时只读访问 `train/`。
- [交接文档](../../HANDOFF.md) 提供无需训练的导师演示流程。`.ai_docs/experiments/` 中的实验记录保留历史设置和结果。
- `models/resnet50/` 和 `models/convnext_tiny/` 提供 ImageNet 初始化的端到端 CNN 对照。两个模型复用 `models/cnn_training.py` 和现有清单、指标工具，默认使用 ProGAN 同域划分。模型目录下的 `weights/` 和 `results/` 保存本地权重和结果，预训练缓存放在 `runs/torch-cache/`。
