# 表 4　CNN 全参数微调与冻结 CLIP 的最终对照

四组权重在同一份测试清单上重新评分，使用各自保存在权重中的验证阈值。全测试集有 2,761 张图，ProGAN 子集有 1,999 张，29 个现代域合计 762 张。所有图像均评分成功。

宏平均 AP 对各生成域等权平均，召回率和误报率按逐图计数计算。ProGAN 为单域，其宏平均 AP 等于 AP。

| 模型与训练数据 | 范围 | 准确率 | 平衡准确率 | 召回率 | 真图误报率 | 宏平均 AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 · ProGAN | ProGAN | 99.75% | 99.75% | 100.00% | 0.50% | 99.99760% |
| ResNet-50 · ProGAN | 29 个现代域 | 48.29% | 48.77% | 3.12% | 5.57% | 54.10% |
| ResNet-50 · ProGAN | 全测试集 | 85.55% | 85.59% | 73.07% | 1.89% | 55.63% |
| ConvNeXt-Tiny · ProGAN | ProGAN | 99.95% | 99.95% | 99.90% | 0.00% | 99.99990% |
| ConvNeXt-Tiny · ProGAN | 29 个现代域 | 50.00% | 50.52% | 1.04% | 0.00% | 54.00% |
| ConvNeXt-Tiny · ProGAN | 全测试集 | 86.16% | 86.21% | 72.42% | 0.00% | 55.53% |
| ConvNeXt-Tiny · 混合 | ProGAN | 99.05% | 99.05% | 100.00% | 1.90% | 99.99980% |
| ConvNeXt-Tiny · 混合 | 29 个现代域 | 86.22% | 86.16% | 91.69% | 19.36% | 95.55% |
| ConvNeXt-Tiny · 混合 | 全测试集 | 95.51% | 95.50% | 97.69% | 6.69% | 95.70% |
| clip-local · 混合 | ProGAN | 99.60% | 99.60% | 100.00% | 0.80% | 99.99880% |
| clip-local · 混合 | 29 个现代域 | 85.96% | 85.92% | 89.61% | 17.77% | 94.13% |
| clip-local · 混合 | 全测试集 | 95.83% | 95.83% | 97.11% | 5.45% | 94.33% |

## 重点现代域

| 生成域 | 模型与训练数据 | 检出生成图 | 误报真图 | AP |
| --- | --- | ---: | ---: | ---: |
| FLUX.1-dev | ResNet-50 · ProGAN | 1/18 | 2/18 | 47.13% |
| FLUX.1-dev | ConvNeXt-Tiny · ProGAN | 0/18 | 0/18 | 51.01% |
| FLUX.1-dev | ConvNeXt-Tiny · 混合 | 18/18 | 5/18 | 95.65% |
| FLUX.1-dev | clip-local · 混合 | 14/18 | 6/18 | 82.88% |
| imagen3 | ResNet-50 · ProGAN | 0/20 | 1/20 | 44.46% |
| imagen3 | ConvNeXt-Tiny · ProGAN | 0/20 | 0/20 | 49.90% |
| imagen3 | ConvNeXt-Tiny · 混合 | 15/20 | 6/20 | 87.63% |
| imagen3 | clip-local · 混合 | 14/20 | 3/20 | 89.66% |
| DALL-E-3 | ResNet-50 · ProGAN | 1/14 | 1/14 | 45.54% |
| DALL-E-3 | ConvNeXt-Tiny · ProGAN | 2/14 | 0/14 | 57.73% |
| DALL-E-3 | ConvNeXt-Tiny · 混合 | 14/14 | 2/14 | 100.00% |
| DALL-E-3 | clip-local · 混合 | 13/14 | 3/14 | 93.51% |
| DALL-E-2 | ResNet-50 · ProGAN | 2/49 | 2/49 | 52.16% |
| DALL-E-2 | ConvNeXt-Tiny · ProGAN | 0/49 | 0/49 | 46.92% |
| DALL-E-2 | ConvNeXt-Tiny · 混合 | 43/49 | 7/49 | 92.78% |
| DALL-E-2 | clip-local · 混合 | 48/49 | 10/49 | 95.55% |

## 权重、可训练参数与推理耗时

耗时为在本机 RTX 3060 Laptop GPU 上依次运行各模型 CLI 的单次端到端墙钟时间。批大小均为 4，计时包含进程启动、加载权重、读取图像和写出结果。CLIP 每张图提取两个视图，CNN 每张图使用一个视图。

| 模型与训练数据 | 可训练参数 | 训练产出权重 | 推理所需权重 | 全集耗时 | 吞吐量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 · ProGAN | 23,510,081 | 90.0 MiB | 90.0 MiB | 49.5 秒 | 55.8 张/秒 |
| ConvNeXt-Tiny · ProGAN | 27,820,897 | 106.2 MiB | 106.2 MiB | 47.0 秒 | 58.7 张/秒 |
| ConvNeXt-Tiny · 混合 | 27,820,897 | 106.2 MiB | 106.2 MiB | 48.7 秒 | 56.7 张/秒 |
| clip-local · 混合 | 2,945 | 14.7 KiB | 889.6 MiB | 139.2 秒 | 19.8 张/秒 |

## 结果解释

混合训练后，ConvNeXt-Tiny 的现代域宏平均 AP 从 54.00% 升至 95.55%。29 个现代测试域均有同域生成图进入混合训练集，本轮比较覆盖这些域的留出样本。

在 385 张现代生成图和 377 张现代真图上，混合 ConvNeXt-Tiny 比 clip-local 多检出 8 张生成图，多误报 6 张真图。现代域宏平均 AP 分别为 95.55% 和 94.13%，现代域平衡准确率分别为 86.16% 和 85.92%。clip-local 在全测试集少误报 17 张真图，因此即使多漏检 8 张生成图，总体准确率仍高 0.33 个百分点（按原始计数计算）。

混合 ConvNeXt-Tiny 用 106.2 MiB 权重完成推理，单次全量评分用时 48.7 秒。clip-local 只训练 2,945 个参数，部署需要一并加载冻结骨干，推理权重合计 889.6 MiB，同次测量用时 139.2 秒。课程报告可据此说明混合数据对 CNN 的收益，以及两套混合方案在检测表现、训练参数量和推理开销上的取舍。

## 复跑核对与产物

- ResNet-50 · ProGAN 复跑后有 0 张判定与原评估不同，最大分数绝对差为 0.00335559。 [指标](../models/resnet50/results/stage4-progan-test/metrics.json) · [逐图预测](../models/resnet50/results/stage4-progan-test/predictions.csv) · [权重](../models/resnet50/weights/progan-stage1-train/progan_best.pt)
- ConvNeXt-Tiny · ProGAN 复跑后有 0 张判定与原评估不同，最大分数绝对差为 0.000921905。 [指标](../models/convnext_tiny/results/stage4-progan-test/metrics.json) · [逐图预测](../models/convnext_tiny/results/stage4-progan-test/predictions.csv) · [权重](../models/convnext_tiny/weights/progan-stage1-train/progan_best.pt)
- ConvNeXt-Tiny · 混合 复跑后有 0 张判定与原评估不同，最大分数绝对差为 0.00312507。 [指标](../models/convnext_tiny/results/stage4-all-test/metrics.json) · [逐图预测](../models/convnext_tiny/results/stage4-all-test/predictions.csv) · [权重](../models/convnext_tiny/weights/progan-stage3-train/all_best.pt)
- clip-local · 混合 复跑后有 0 张判定与原评估不同，最大分数绝对差为 0。 [指标](../models/clip_local/results/stage4-test/metrics.json) · [逐图预测](../models/clip_local/results/stage4-test/predictions.csv) · [权重](../models/clip_local/weights/mixed.pt)

[表 1 同域对比](progan_cnn_stage1.md) · [表 2 跨域评估](progan_cnn_stage2.md) · [表 3 混合训练](progan_cnn_stage3.md) · [汇总数据](../runs/progan-stage4/comparison.json)
