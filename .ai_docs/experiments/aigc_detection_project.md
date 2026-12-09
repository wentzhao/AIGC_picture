# AIGC 图像真伪检测实验记录

2026 年 12 月 5 日在 Windows 的 Conda `torch_env` 中训练冻结 CLIP ViT-L/14 上的二分类头，在 GenImage 的 ADM 与 BigGAN 上做独立终测。另用同一批匿名 JPEG 和本机 Qwen3-VL-2B-Instruct 对照。模型、阈值、数据分区与工具口径在首次终测打分前确定。

## 数据与训练

本地 20,000 张文件与 CNNDetection 作者发布的训练归档成员路径、长度和 CRC32 一一匹配。从归档拉取的 40 张抽查文件也与本地字节完全一致。保留 16,997 张训练图和 3,000 张同域验证图。排除一张解码像素重复图片及两张人工确认与验证图同源的训练图片。清理后跨分区原图组、完全重复及近重复筛查均为零。

用 6,800 张 ForenSynths 官方验证归档重新划分的样本作候选对照。两个候选均使用 batch 8、30 个训练轮次、种子 20261205。开发集共 280 张，从 GLIDE 与 VQDM 取样，误报率限制为 10%。

- 作者归档候选的训练量为 6,800，开发宏 AP 96.47%，开发召回 92.86%，开发误报 10.00%。 [训练结果](../../../AIGC_picture_experiments/project-detection/progan-official-full/training.json)
- 本地可溯源模型的训练量为 16,997，开发宏 AP 97.29%，开发召回 92.14%，开发误报 9.29%。 [训练结果](../../../AIGC_picture_experiments/project-detection/progan-local-full/training.json)

依据开发指标选定本地可溯源模型进入终测，阈值为 `0.40123549`。训练、同域验证、开发、终测的标签分布和命令见归档。

## 原图终测

ADM 与 BigGAN 各 400 张，其中真图与生成图各 200 张。AP 在域内计算后等权平均。误报率以唯一真实图组为分母。下列宏 AP 区间使用 2,000 次同源组配对重采样。

- 项目模型宏 AP 94.55%（95% 区间 92.07% 至 96.74%），ADM AP 89.30%，BigGAN AP 99.80%。误报率 9.25%，召回率 86.00%。
- UniFD 宏 AP 93.66%（95% 区间 91.41% 至 95.69%），ADM AP 88.54%，BigGAN AP 98.77%。误报率 2.25%，召回率 62.25%。
- CNNDetection 宏 AP 72.05%（95% 区间 68.07% 至 76.40%），ADM AP 62.46%，BigGAN AP 81.63%。误报率 0.25%，召回率 10.75%。

在相同原图上，项目与 UniFD 的宏 AP 差为 +0.89 个百分点，配对 95% 区间为 −0.67 至 +2.52 个百分点。

## 同图盲测与编码诊断

在每个终测域的两类各抽 25 张，共 100 张。统一中心裁切并重新编码为 224×224 RGB JPEG，质量 90，4:4:4，移除原文件名、EXIF 和 ICC。Qwen 使用作者发布的 GGUF Q4_K_M 与 Q8_0 视觉投影，通过 llama.cpp b13006 本地调用。

- 项目模型的全样本正确率为 76.00%，有效输出 100/100，有效样本平衡准确率 76.00%。
- UniFD 的全样本正确率为 75.00%，有效输出 100/100，有效样本平衡准确率 75.00%。
- CNNDetection 的全样本正确率为 59.00%，有效输出 100/100，有效样本平衡准确率 59.00%。
- Qwen3-VL 的全样本正确率为 56.00%，有效输出 100/100，有效样本平衡准确率 56.00%。

Qwen 各域各标签的有效输出为 ADM 标签 0 25/25，ADM 标签 1 25/25，BigGAN 标签 0 25/25，BigGAN 标签 1 25/25。有效输出门槛为每格 80%。Qwen 只返回离散标签，原始返回、拒答与有限重试记录可在盲测归档查询。

- 项目模型在同图重编码后有 16 张改变预测。 [配对指标差](../../../AIGC_picture_experiments/project-detection/terminal-20261205/reencode-project-paired/comparison.json)
- UniFD 在同图重编码后有 10 张改变预测。 [配对指标差](../../../AIGC_picture_experiments/project-detection/terminal-20261205/reencode-unifd-paired/comparison.json)
- CNNDetection 在同图重编码后有 5 张改变预测。 [配对指标差](../../../AIGC_picture_experiments/project-detection/terminal-20261205/reencode-cnn-detection-paired/comparison.json)

逐张配对后，项目模型有 13 张由判对变为判错，3 张由判错变为判对。13 张退化样本中有 9 张是 ADM 生成图。转码后宏 AP 变化为 −4.74 个百分点，95% 配对区间为 −11.04 至 +0.43 个百分点。处理同时包含缩放、裁切、重编码和元数据清理，各项的独立影响仍待控制实验。

## 复跑与交付

用同一项目模型和输入清单重复评分 800 张，所有标签一致，分数最大绝对差为 0。从交付模型包在新目录启动 CPU 进程测一真一假，两张图的 CPU 与 CUDA 判定一致，分数最大绝对差为 0.001626。临近阈值时，设备精度差异可能影响标签。另一台实体机器复核、组员信息及实际分工留给课程验收。 [CPU 重载记录](../../../AIGC_picture_experiments/project-detection/delivery/模型包重载.jsonl)

从项目根运行实验目录内保存的命令。原图与共用盲图均保留在实验归档。

```powershell
$projectLab = 'E:/2027/project/AIGC_picture_experiments/project-detection'
$env:PYTHONPATH = 'E:/2027/project/AIGC_picture_experiments/python-deps'
$selectedRun = Join-Path $projectLab 'progan-local-full'
& (Join-Path $projectLab 'score_three.ps1') `
    -Manifest (Join-Path $projectLab 'terminal-20261205/terminal-manifest.csv') `
    -Output (Join-Path $projectLab 'repeat-original') `
    -Checkpoint (Join-Path $selectedRun 'model.pt')
```

- [数据来源和许可](../../../AIGC_picture_experiments/project-detection/data/dataset-notes.md)
- [本地完整清单隔离审计](../../../AIGC_picture_experiments/project-detection/data/local-clean-partitions-audit.json)
- [模型与阈值选定](../../../AIGC_picture_experiments/project-detection/terminal-20261205/selection.json)
- [终测前评估口径](../../../AIGC_picture_experiments/project-detection/terminal-20261205/protocol.md)
- [原图逐图结果](../../../AIGC_picture_experiments/project-detection/terminal-20261205/original)
- [原图配对区间](../../../AIGC_picture_experiments/project-detection/terminal-20261205/original-paired/comparison.json)
- [盲测配对区间](../../../AIGC_picture_experiments/project-detection/terminal-20261205/blind-paired/comparison.json)
- [独立复跑与覆盖](../../../AIGC_picture_experiments/project-detection/terminal-20261205/evaluation-verification.json)
- [实验报告](<../../../AIGC_picture_experiments/project-detection/delivery/AIGC 图像真伪检测 实验报告.docx>)
- [答辩 PPT](<../../../AIGC_picture_experiments/project-detection/delivery/AIGC 图像真伪检测 答辩.pptx>)
- [模型包 ZIP](<../../../AIGC_picture_experiments/project-detection/delivery/AIGC 图像真伪检测 模型包.zip>)
- [权重与离线推理说明](../../../AIGC_picture_experiments/project-detection/delivery/模型包/README.md)

## 强化版报告与答辩稿

新增数据溯源与去重、两个候选的选择依据和转码前后逐图判定变化。复算使用已保存的逐图结果。

- [实验报告强化版](<../../../AIGC_picture_experiments/project-detection/delivery/AIGC 图像真伪检测 实验报告（强化版）.docx>)
- [答辩 PPT 强化版](<../../../AIGC_picture_experiments/project-detection/delivery/AIGC 图像真伪检测 答辩（强化版）.pptx>)
