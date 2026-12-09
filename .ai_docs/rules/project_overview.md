# 项目概览

首轮实验使用 CNNDetection 和 UniversalFakeDetect 作者预训练模型，在项目外执行公开样本推理与评估。

## 项目目标

基于用户已有的本地数据集开展 AIGC 伪造图像检测。

## 当前结构

- 根目录的 `README.md` 提供项目入口，`HANDOFF.md` 提供给新接手者的运行说明，`AGENTS.md` 索引 `.ai_docs/rules/` 中的协作规则。
- `scripts/prepare_data.py` 只读盘点图像，按解码像素排查完全重复，支持先导入已核实的同源组，再按类别和标签分层输出训练和验证清单。
- `scripts/train.py` 按清单提取冻结的 CLIP 特征，训练线性头或结合局部高通残差的分类头。它支持固定优化步数和可复现的 JPEG、缩放增强，在跨生成器开发集上确定工作阈值并保存权重和运行记录。
- `scripts/evaluate.py` 支持项目权重、作者 CNNDetection 和 UniFD 权重，执行单图推理或同清单评分。批量入口支持开发阈值标定、按组配对比较及同图 JPEG 转码诊断。
- 本地输入位于 `train/progan_train/`。已确认 20,000 张图与 ForenSynths 作者训练发布一致，清理后的正式清单包含 16,997 张训练图与 3,000 张同域验证图。新增数据和运行输出保存在同级实验目录。
- [首轮公开复跑](../experiments/aigc_image_detection.md) 记录模型、输入清单、依赖、设备和命令。第三方代码、图像、权重和原始日志放在同级实验目录 `AIGC_picture_experiments/`。
- [课程实验记录](../experiments/aigc_detection_project.md) 记录 GLIDE 与 VQDM 开发、ADM 与 BigGAN 终测及四方同图盲测。
- [模型研发与交付](../experiments/aigc_detector_delivery.md) 记录新增扩散训练样本、三组消融设计和新终测协议。
- [第九轮实验](../experiments/aigc_detector_iteration_9.md) 记录双尺度 CLIP 与局部高通残差分类头在独立 OpenFake 原图上的验收证据。交付权重位于根目录 weights/model.pt，单图命令见根目录 README。
- 本地 Git 仓库已关联 GitHub，仓库链接见根目录 README。

## 数据划分

训练、同域验证、跨生成器开发和独立终测分别用清单描述。正式实验来源、同源组、可使用范围、数据缺口和实验结果由对应的实验记录提供。首轮公开复跑的 LAION 和 GLIDE 路径及候选配对保留在原实验清单。
