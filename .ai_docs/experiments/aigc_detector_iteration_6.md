# AIGC 图像检测第六轮实验

## 预先固定的比较

本轮沿用第五轮的融合权重、完整开发清单、设备配置和阈值。项目阈值保持 `0.46354146525493145`，四项开源基线的工作阈值也沿用第五轮，不再次标定。对新独立原图的要求为误报率不超过 10%、召回率至少 70%，并且等权分域宏 AP 超过核验前指定的最强开源基线，按组配对重采样 2,000 次的 95% 差值区间下界为正。使用相同清单评估所有方法，另报告对原图统一裁切、缩放及 JPEG Q90 编码的诊断。 [第五轮实验](aigc_detector_iteration_5.md)

## 排除源尺寸完全分离

尺寸可行性筛查覆盖 AI Detector Arena v0.1 的 GPT Image 1.5、Gemini 3 Pro、FLUX.2 Flex，以及 COCOXGEN 的 Fooocus 长提示图片。FLUX.2 Flex 仅有 8 对满足原图短边与内容匹配点，因样本稀少在首次评分前从正式新清单排除。采用 GPT Image 1.5、Gemini 3 Pro 和 Fooocus。Arena 的类别匹配保留动物、食物、风景、肖像、产品五类，每一生成图与独立同类照片搭配。COCOXGEN 的照片使用发布记录对应的 COCO 原始图，生成图来自同一照片的描述提示，两张图使用同一来源组。所有组合中，配对两张图短边的最大值与最小值之比不得超过 1.25；使用实际解码尺寸验证。禁止复用先前训练、开发、已查看终测中的源组、像素重复及疑似近重复图像。样本按元数据、尺寸与查重选取，正式评分均在选模文件写入后运行。 [Arena 发布](https://github.com/AI-Detect-Arena/benchmark-dataset/releases/tag/v0.1) · [COCOXGEN 发布](https://huggingface.co/datasets/heikeadel/cocoxgen) · [COCOXGEN 论文](https://aclanthology.org/2025.genaidetect-1.2/)

终测包含 476 张图，真图和生成图各 238 张。Fooocus 有 150 对同源图，真图和生成图短边均为 480 像素。GPT Image 1.5 按内容匹配 50 对，Gemini 3 Pro 按内容匹配 38 对，Arena 图像各用独立来源组。重采样共覆盖 326 个组，其中 150 组各含两张图，176 组各含一张图。最大配对短边比例为 1.25。原图编码仍与标签完全相关，238 张真图均为 JPEG，238 张生成图均为 PNG。统一 JPEG 转码用于测量这种条件变化下的表现。 [终测清单](../../../AIGC_picture_experiments/detector-next/round-six-holdout/terminal.csv) · [样本溯源](../../../AIGC_picture_experiments/detector-next/round-six-holdout/terminal-provenance.csv) · [选模记录](../../../AIGC_picture_experiments/detector-next/round-six-evaluation/selection.json)

## 独立原图结果

项目在固定阈值下误报 7/238（2.94%），检出 185/238（77.73%），两项均达到要求。等权分域宏 AP 为 87.06%。四项预定开源基线按宏 AP 排名依次为 AIDE 98.60%、Community Forensics 384 83.63%、UniFD 55.32%、CNNDetection 44.38%。项目比 AIDE 低 11.54 个百分点，配对 95% 区间为 −16.18 至 −7.27 个百分点，第三项未达到要求。配对比较覆盖相同的 476 张原图和 326 个组，重采样 2,000 次。AIDE 自身在冻结阈值下误报 0/238，检出 29/238（12.18%）。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-six-evaluation/original/paired-comparison.json)

- Fooocus 误报 0/150，检出 150/150，AP 100.00%。
- GPT Image 1.5 误报 3/50，检出 15/50，AP 76.97%。
- Gemini 3 Pro 误报 4/38，检出 20/38，AP 84.20%。

88 张 Arena 生成图中检出 35 张（39.77%）。总体召回受 Fooocus 的 150 张全检出拉高。对 Community Forensics 384 的提升为 3.43 个百分点，配对 95% 区间为 +0.81 至 +6.14 个百分点。达标判断使用四个预定基线中宏 AP 最高的 AIDE。 [各域明细](../../../AIGC_picture_experiments/detector-next/round-six-evaluation/original/project-metrics.json)

## 转码诊断和单图复跑

将同一批图统一裁切、缩放并转码为 224 × 224 JPEG Q90 后，项目宏 AP 为 68.77%，超过此输入下最高的基线 Community Forensics 384（62.68%）。差值为 +6.09 个百分点，配对 95% 区间为 +2.93 至 +9.48 个百分点。使用原图工作阈值时，项目误报 1/238（0.42%），召回 100/238（42.02%）。AIDE 宏 AP 降至 48.63%。诊断同时改变了尺寸和编码，因而无法单独归因于其中一项。原图和转码的 4,760 条预测均有效，逐行核对了样本、域、标签、来源组、分数和判定阈值。 [转码配对结果](../../../AIGC_picture_experiments/detector-next/round-six-evaluation/jpeg224-q90/paired-comparison.json)

归档的 `model.pt` 逐字节等于评分候选。三个新 CUDA 进程分别以终测真图、终测生成图和带空格路径的自选照片测试单图入口，均成功重载阈值并得到 `0`、`1`、`0`。使用同一归档权重和带空格的路径进行 CPU 单图测试，也得到 `0`。该归档保留本轮复现所需的检查点。 [归档权重](../../../AIGC_picture_experiments/detector-next/round-six-delivery/model.pt) · [CUDA 单图重载日志](../../../AIGC_picture_experiments/detector-next/round-six-delivery/single-image.log) · [CPU 单图重载日志](../../../AIGC_picture_experiments/detector-next/round-six-delivery/cpu-single.json)

## 后续开发试验

本轮归档后，将其原图分数用于评估 AIDE 融合。把 AIDE 的 logit 权重设为 0.85，可将已查看的第六轮宏 AP 从 87.06% 提高到 98.77%，同时把此前 2,898 张开发图的宏 AP 从 95.68% 降到 80.42%。这一试验发现了两路模型的互补性及固定高权重的代价。将项目的原图分数与 224 像素 JPEG 分数直接平均，也未改善已查看的第三、四、六轮宏 AP。 [AIDE 融合试验](../../../AIGC_picture_experiments/detector-next/round-seven-aide-fusion-pilot.json) · [双输入试验](../../../AIGC_picture_experiments/detector-next/round-seven-preprocessing-pilot.json)
