# AIGC 图像检测第四轮实验

## 固定模型与阈值

第三轮原图未同时满足验收目标。第四轮保留已经训练的两尺度 CLIP 分类头、局部支路与 Community Forensics 384 等权 logit 融合。项目权重中只改工作阈值，沿用第三轮的设备、批大小、作者权重与输入处理。将第三轮已查阅的 640 张图加入原开发集，并将开发真实图组误报上限从 7.5% 收紧至 5%。四项基线在同一扩展开发集各自标定。 [第三轮实验](aigc_detector_iteration_3.md)

冻结前的开发清单共 2,202 张，为已有 1,562 张开发图和第三轮 640 张已查阅图。项目阈值定为 `0.5140187937001928`，开发宏 AP 为 96.83%，误报 52/1,101（4.72%），召回 951/1,101（86.38%）。UniFD、CNNDetection、Community Forensics、AIDE 的阈值依次为 `0.4865170121`、`0.0082446979`、`0.4926114082`、`0.9205273390`。这些配置在第四轮首次评分前写入选模记录。 [第四轮选择记录](../../../AIGC_picture_experiments/detector-next/round-four-evaluation/selection.json)

## 第四轮独立原图清单

从 AI Detector Arena v0.1 预先选出 Seedream、GLM Image、Hunyuan v3、Grok Aurora、Recraft v3、Z-Image 和 Leonardo Phoenix 七个生成器域。按动物、食物、风景、肖像和产品类别匹配各域的真图数量。Leonardo Phoenix 各 48 张，其余各域真、假各 50 张，合计 696 张。每张图的来源组各自独立，同一照片不会在多个域复用。排除与训练和已查看图像重复或疑似近重复的样本。此次终测各域均来自同一公开发布版本，结论的适用范围以这批输入为准。 [发布来源](https://github.com/AI-Detect-Arena/benchmark-dataset/releases/tag/v0.1) · [独立清单](../../../AIGC_picture_experiments/detector-next/round-four-holdout/terminal.csv) · [样本溯源](../../../AIGC_picture_experiments/detector-next/round-four-holdout/terminal-provenance.csv)

## 独立原图结果

696 张原图上，项目模型宏 AP 为 94.03%，误报 11/348（3.16%），召回 238/348（68.39%）。达到 70% 召回需检出至少 244 张，本轮少 6 张。最强基线 Community Forensics 384 的宏 AP 为 91.81%。项目与其差值为 +2.21 个百分点，同源组配对重采样 2,000 次得到的 95% 区间为 +1.17 至 +3.27 个百分点。排序和误报达到本轮要求，召回仍未达要求。最弱域为 Grok Aurora，检出 20/50。原图中 348 张真图全部为 JPEG，生成图中 JPEG、PNG、WebP 分别为 198、100、50 张。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-four-evaluation/original/paired-comparison.json)

## 转码、重载与归档

统一 224 × 224、Q90 JPEG 转码下，项目模型宏 AP 为 75.84%，比最强转码基线 Community Forensics 高 4.71 个百分点（95% 区间 +2.15 至 +7.18）。原图阈值下误报为 0/348，召回为 9/348（2.59%）。原图和转码的五个方法各覆盖同样的 696 张图，共验证了 6,960 条逐图结果。 [JPEG 配对结果](../../../AIGC_picture_experiments/detector-next/round-four-evaluation/jpeg224-q90/paired-comparison.json)

归档权重与第三轮权重的全部训练张量逐项相同。三个新 CUDA 进程成功推理一真、一假和带空格路径的照片。开发临界样本 `next-clic-sd3-1-0082` 的 CUDA 批量得分等于阈值，CPU 单图得分为 `0.5149221099`，两者均判为 `1`。第四轮保持原始评估记录，后续另用新的独立清单。 [第四轮权重](../../../AIGC_picture_experiments/detector-next/round-four-delivery/model.pt) · [重载日志](../../../AIGC_picture_experiments/detector-next/round-four-delivery/single-image.log) · [第五轮实验](aigc_detector_iteration_5.md)
