# 表 2　仅用 ProGAN 微调的 CNN 跨生成器评估

复用第一阶段的最佳权重和验证阈值，对同一份测试清单的 2,761 张图片评分。现代域子集包含 29 个域的 762 张图片，其中真图 377 张、生成图 385 张。两套模型的测试覆盖率均为 100%。

宏平均 AP 对各域的 AP 等权平均。召回率和误报率按各范围内的逐图计数汇总。

| 模型 | 范围 | 样本数 | Accuracy | Balanced Accuracy | Recall | FPR | Macro AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | ProGAN | 1,999 | 99.75% | 99.75% | 100.00% | 0.50% | 99.99770% |
| ResNet-50 | 29 个现代域 | 762 | 48.29% | 48.77% | 3.12% | 5.57% | 54.121% |
| ResNet-50 | 全测试集 | 2,761 | 85.55% | 85.59% | 73.07% | 1.89% | 55.650% |
| ConvNeXt-Tiny | ProGAN | 1,999 | 99.95% | 99.95% | 99.90% | 0.00% | 99.99990% |
| ConvNeXt-Tiny | 29 个现代域 | 762 | 50.00% | 50.52% | 1.04% | 0.00% | 53.996% |
| ConvNeXt-Tiny | 全测试集 | 2,761 | 86.16% | 86.21% | 72.42% | 0.00% | 55.530% |

在现代域的 385 张生成图中，ResNet-50 检出 12 张，ConvNeXt-Tiny 检出 4 张。ProGAN 占整套测试清单的 72.4%，因此两套模型的全测试集准确率分别达到 85.55% 和 86.16%，现代域的平衡准确率分别为 48.77% 和 50.52%。

## 指定现代域明细

| 域 | 模型 | 样本数 | 检出生成图 | 误报真图 | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| FLUX.1-dev | ResNet-50 | 36 | 1/18 | 2/18 | 47.25% |
| FLUX.1-dev | ConvNeXt-Tiny | 36 | 0/18 | 0/18 | 51.01% |
| imagen3 | ResNet-50 | 40 | 0/20 | 1/20 | 44.46% |
| imagen3 | ConvNeXt-Tiny | 40 | 0/20 | 0/20 | 49.90% |
| DALL-E-3 | ResNet-50 | 28 | 1/14 | 1/14 | 45.54% |
| DALL-E-3 | ConvNeXt-Tiny | 28 | 2/14 | 0/14 | 57.73% |
| DALL-E-2 | ResNet-50 | 98 | 2/49 | 2/49 | 52.11% |
| DALL-E-2 | ConvNeXt-Tiny | 98 | 0/49 | 0/49 | 46.92% |

## 实验产物

- ResNet-50 在 ProGAN 测试子集复跑时有 0 张判定与第一阶段不同，最大分数绝对差为 0.000386596。 [全测试集指标](../models/resnet50/results/progan-stage2-test/metrics.json) · [现代域指标](../models/resnet50/results/progan-stage2-test/modern_metrics.json) · [逐图预测](../models/resnet50/results/progan-stage2-test/predictions.csv)
- ConvNeXt-Tiny 在 ProGAN 测试子集复跑时有 0 张判定与第一阶段不同，最大分数绝对差为 0。 [全测试集指标](../models/convnext_tiny/results/progan-stage2-test/metrics.json) · [现代域指标](../models/convnext_tiny/results/progan-stage2-test/modern_metrics.json) · [逐图预测](../models/convnext_tiny/results/progan-stage2-test/predictions.csv)
