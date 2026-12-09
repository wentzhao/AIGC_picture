# AIGC 图像检测第三轮实验

## 验收口径

在新独立原图上，整体真实图误报率须不超过 10%，生成图召回须达到 70%。项目的等权分域宏 AP 还须超过最强预定开源基线，项目减基线的按同源组配对重采样 95% 区间下界须为正。阈值用开发组标定，真实图组误报上限为 7.5%。转码诊断对相同测试图施加 224 × 224 裁切及 Q90 JPEG 编码，使用原图工作阈值。 [第一轮记录](aigc_detector_delivery.md) · [第二轮记录](aigc_detector_iteration_2.md)

## 训练和数据

模型使用原尺寸和保持宽高比缩放后裁切至 224 × 224 的双尺度输入。CLIP 语义向量拼接，局部支路对两种尺度的高通残差图块编码并平均。正式训练使用 4,000 张图，含前两轮已有样本和新增的 200 对 CLIC/Imagen 3 配对。两类各有 1,000 张 GenImage/SD 1.4、400 张 RAISE/DALL·E 2、200 张 CLIC/FLUX.1-dev、200 张 CLIC/Imagen 3 和 200 张 ProGAN。新增 Imagen 3 来自 SynthCLIC 官方训练划分，核对原图 ID、解码像素及近重复，排除了已用于第二轮开发和终测的组。第二轮已查阅的 718 张图与原 844 张开发图合并为第三轮开发集。验证保留 320 张 ProGAN 图。 [第三轮训练清单](../../../AIGC_picture_experiments/detector-next/data/round-three-training.csv) · [第三轮开发清单](../../../AIGC_picture_experiments/detector-next/data/round-three-development.csv)

正式双尺度训练用满 4,000 张图，RTX 3060 上完成 630 步，种子为 17。训练、验证和开发特征提取用时分别为 384.4、13.2 和 125.6 秒，峰值分配 1,068.3 MiB。分类头优化用时 5.36 秒，峰值分配 79.93 MiB。训练候选阈值为 `0.8506447077`，开发宏 AP 为 89.37%，误报 56/781（7.17%），召回 554/781（70.93%）。

第二个候选将项目头和 Community Forensics 384 作者模型的分数映射为 logit，取均值再转回分数。两项权重均固定，融合阈值单独在第三轮开发集标定。开源基线保留 CNNDetection、UniFD 和 AIDE，并新增 Community Forensics 384 作者检查点 `6076002bf0d9dd37537f965ee2f06f826c333b61`。同一作者检查点也用于项目融合。开源预训练语料的逐图覆盖无法全部审计，项目训练与阈值标定输入可逐项核对。 [Community Forensics 作者权重](https://huggingface.co/OwensLab/commfor-model-384)

独立清单有 640 张图、470 个同源组。SynthCLIC 的 SD3 Medium 域有摄影真图与生成图各 170 张，共 170 个配对组。AI Detector Arena v0.1 的 Qwen 2512、Ideogram v3、Wan v2.6 分别有真、假各 50 张。Arena 按五类内容匹配抽样，原图来源独立，每张真图只用于一个域。清单通过了解码和跨分区检查，开发时未使用这些图的模型分数。 [独立清单](../../../AIGC_picture_experiments/detector-next/round-three-holdout/terminal.csv) · [来源记录](../../../AIGC_picture_experiments/detector-next/round-three-holdout/terminal-provenance.csv) · [Arena 发布](https://github.com/AI-Detect-Arena/benchmark-dataset/releases/tag/v0.1) · [SynthCLIC 发布](https://huggingface.co/datasets/marco-willi/synthclic)

## 开发选择

融合模型在 1,562 张开发图上宏 AP 为 96.55%，误报 58/781（7.43%），召回 696/781（89.12%）。相对独立双尺度组，宏 AP 增加 7.18 个百分点（同源组配对 95% 区间 +5.37 至 +8.89），召回增加 18.18 个百分点（+14.83 至 +21.51）。选定融合模型，冻结工作阈值 `0.38024818199741556`。UniFD、CNNDetection、Community Forensics、AIDE 的工作阈值依次为 `0.2113608569`、`0.0016261302`、`0.3185632229`、`0.9205273390`。前三轮曾用的 1,562 张图只用于这次开发比较。 [开发配对结果](../../../AIGC_picture_experiments/detector-next/round-three-development-comparison.json) · [评分前选择记录](../../../AIGC_picture_experiments/detector-next/round-three-evaluation/selection.json)

## 独立原图结果

冻结阈值后，项目在 640 张独立原图上的宏 AP 为 97.26%，误报 36/320（11.25%），召回 291/320（90.94%）。四域的误报率分别为 SD3 Medium 14.12%、Qwen 2512 6.00%、Ideogram v3 6.00%、Wan v2.6 12.00%。召回率依次为 95.29%、88.00%、84.00%、86.00%。

原图最强基线 Community Forensics 384 的宏 AP 为 96.64%，误报率 5.00%，召回率 80.63%。项目减基线的宏 AP 差为 +0.63 个百分点，同源组配对重采样 2,000 次所得 95% 区间为 −0.07 至 +1.34 个百分点。项目的召回过线，误报超出 10% 上限，且对最强基线的 AP 领先缺少统计证据。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-three-evaluation/original/paired-comparison.json)

## 转码、重载与归档

转码后项目宏 AP 为 81.81%，超过最强转码基线 Community Forensics 的 77.91%，差值 +3.90 个百分点（95% 区间 +1.36 至 +6.45）。使用原图阈值时误报 1/320（0.31%），召回 13/320（4.06%）。原图漏报和这一转码退化均保留。两种输入上共核对 6,400 条逐图预测，五种方法均覆盖相同的 640 张图。 [JPEG 配对结果](../../../AIGC_picture_experiments/detector-next/round-three-evaluation/jpeg224-q90/paired-comparison.json)

项目权重在新 CUDA 进程中重载并推理一真、一假和带空格路径的自选照片，判定依次为 `0`、`1`、`0`。旧 RAISE 下载缓存复制并逐文件校验后移至 `D:/AIGC_picture_experiments_cache/round-two-raise-training-archives/`，原缓存路径通过目录联接保留。 [第三轮权重](../../../AIGC_picture_experiments/detector-next/round-three-delivery/model.pt) · [单图日志](../../../AIGC_picture_experiments/detector-next/round-three-delivery/single-image.log) · [第四轮实验](aigc_detector_iteration_4.md)
