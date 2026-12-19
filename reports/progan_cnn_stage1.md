# 表 1　ProGAN 同域 CNN 对照

两套模型均从 torchvision 的 ImageNet 预训练权重开始，使用 16,000 张 ProGAN 图全参数微调 10 轮。两者使用种子 17、224 × 224 输入、FP16 AMP、实际批大小 16 和梯度累积 2。

在 1,998 张验证图上按 AP 选出各自最佳轮次，AP 相同时取验证损失较低者。使用最佳权重的验证分数标定阈值，使验证集真图组误报率不超过 6%。两套模型在 1,999 张 ProGAN 测试图上各自复用验证阶段确定的阈值，AP 根据连续分数计算。两套模型的测试覆盖率均为 100%。

| 模型 | 最佳轮次 | 验证集真图组 FPR | Accuracy | Balanced Accuracy | Recall | FPR | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 9 | 0.60% | 99.75% | 99.75% | 100.00% | 0.50% | 99.99770% |
| ConvNeXt-Tiny | 6 | 0.10% | 99.95% | 99.95% | 99.90% | 0.00% | 99.99990% |

按测试集平衡准确率选优，平局以测试 AP 决定。本轮胜出模型为 **ConvNeXt-Tiny**。在 999 张真图和 1,000 张生成图中，ConvNeXt-Tiny 误报 0 张、漏检 1 张，ResNet-50 误报 5 张、漏检 0 张。

## 实验产物

- ResNet-50 有 23,510,081 个可训练参数，训练耗时 78.6 分钟，权重 90.0 MiB。 [训练记录](../models/resnet50/results/progan-stage1-train/training.json) · [测试指标](../models/resnet50/results/progan-stage1-test/metrics.json) · [测试预测](../models/resnet50/results/progan-stage1-test/predictions.csv) · [模型权重](../models/resnet50/weights/progan-stage1-train/progan_best.pt)
- ConvNeXt-Tiny 有 27,820,897 个可训练参数，训练耗时 19.4 分钟，权重 106.2 MiB。 [训练记录](../models/convnext_tiny/results/progan-stage1-train/training.json) · [测试指标](../models/convnext_tiny/results/progan-stage1-test/metrics.json) · [测试预测](../models/convnext_tiny/results/progan-stage1-test/predictions.csv) · [模型权重](../models/convnext_tiny/weights/progan-stage1-train/progan_best.pt)
