# 冻结 CLIP 与局部高通残差

现有混合数据实验使用冻结的 OpenAI CLIP ViT-L/14 提取双尺度特征，训练局部高通残差分支和真假分类头。交付分类头和验证阈值保存在 [weights/mixed.pt](weights/mixed.pt)，骨干使用本地的 `weights/ViT-L-14.pt`。已有训练记录和测试结果保存在 [results/](results/)。

在 `torch_env` 中从项目根目录运行：

```powershell
python -m models.clip_local.evaluate --image "E:/photos/my photo.jpg"
python -m models.clip_local.evaluate
python -m models.clip_local.train
```

评估入口无参数时使用项目的 `manifests/test.csv`。训练默认使用项目的三份清单，在验证集标定阈值，并用新权重评估测试集。新产物写入项目的 `runs/`，可用 `--device cpu` 或 `--device cuda` 指定设备。依赖与演示步骤见 [项目交接](../../HANDOFF.md)。
