# ResNet-50

从 torchvision 的 ImageNet V2 权重初始化，替换全连接层为单 logit 输出，并全参数微调。默认使用 AdamW，学习率为 0.0001，权重衰减为 0.0001，采用余弦学习率调度。CUDA 使用 FP16 AMP。

在 `torch_env` 中从项目根目录运行。以下是 6 GiB 显卡上使用实际批大小 16、梯度累积 2 的配置，默认训练 10 轮。

```powershell
python -m models.resnet50.train --domain progan --device cuda --batch-size 16 --accumulation 2 --output models/resnet50/results/progan-example
python -m models.resnet50.evaluate --domain progan --device cuda --batch-size 16 --checkpoint models/resnet50/weights/progan-example/progan_best.pt
```

默认启用按图像路径和种子确定的缩放及 JPEG 增强，两类使用同一组设置。使用 `--no-aug` 可关闭增强。输入保持宽高比居中裁剪至 224 × 224，再按 ImageNet 均值和标准差归一化。

训练在验证集按 AP 选轮次，AP 相同时取验证损失较低的轮次。保存的权重包含根据验证集标定的阈值，要求真图组误报率不超过 6%。测试复用该阈值。训练记录和验证预测写入 `results/`，最佳权重写入 `weights/`，测试另存 `metrics.json` 和 `predictions.csv`。使用 `--domain all` 时读入完整清单，评估需指定对应数据模式的权重。

用 ProGAN 权重评估完整测试集时，评估命令使用 `--domain progan --test-domain all`。测试继续使用权重中保存的验证阈值。
