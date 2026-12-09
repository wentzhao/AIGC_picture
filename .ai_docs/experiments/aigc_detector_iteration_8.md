# AIGC 图像检测第八轮实验

第六轮在 GPT Image 1.5 和 Gemini 3 Pro 域合计仅检出 35/88。第七轮在匹配尺寸与发布编码的两域上，项目与 Community Forensics 384 都达到 100% 宏 AP。第八轮沿用第三轮的双尺度 CLIP 和局部高通残差结构，增加已知难域的训练样本，训练后再在与训练分离的开发集比较独立新分类头和融合候选。 [第六轮实验](aigc_detector_iteration_6.md) · [第七轮实验](aigc_detector_iteration_7.md)

沿用第三轮 4,000 张训练图，从第六轮已查看的 Arena 数据按域和内容类别，用种子 89 分配真实图与生成图匹配对。新增 GPT Image 1.5 40 对和 Gemini 3 Pro 29 对，共 138 张图。剩余 19 对困难域样本与第六轮的 Fooocus、第五轮已有开发集、第七轮的发布验证集和已查看终测一并用于开发。训练、验证、开发分别为 4,138、320、3,748 张，已检查三者样本 ID、文件路径及来源组互斥且本地文件存在。第六轮及第七轮的原始评分和清单仍供复现。第八轮独立终测需要另选来源组，并在模型与阈值冻结后评分。 [训练清单](../../../AIGC_picture_experiments/detector-next/round-eight-inputs/train.csv) · [开发清单](../../../AIGC_picture_experiments/detector-next/round-eight-inputs/development.csv)

## 正式训练和开发选择

本轮在 RTX 3060 Laptop GPU 上完成 630 个优化步，4,138 张训练图全部参与。特征批大小 4，分类头批大小 64，种子 17，启用既有 JPEG 和缩放增强。训练、验证、开发特征提取分别用时 285.05、12.44、246.28 秒，峰值显存分配约 1,068 MiB。分类头优化用时 3.32 秒，最后一次记录的平均交叉熵为 0.21108。 [训练记录](../../../AIGC_picture_experiments/detector-next/round-eight-trained/training.json) · [运行参数](../../../AIGC_picture_experiments/detector-next/round-eight-trained/run.json) · [新分类头](../../../AIGC_picture_experiments/detector-next/round-eight-trained/model.pt)

在同一批 3,748 张开发原图上，各候选分别在真实图组误报上限 6% 下最大化召回。独立新分类头的宏 AP 为 90.62%，误报 112/1,874，检出 1,286/1,874。新分类头与 Community Forensics 384 等权平均 logit 后，宏 AP 为 95.29%，误报 111/1,874（5.92%），检出 1,700/1,874（90.72%）。第三轮分类头与同一作者模型的融合重新标定后，宏 AP 为 93.52%，误报 111/1,874，检出 1,651/1,874（88.10%）。选定第八轮新融合，工作阈值为 `0.2939184801981893`。仅看小规模困难域开发图，新融合在 GPT Image 1.5 上检出 0/10，在 Gemini 3 Pro 上检出 4/9。 [开发比较](../../../AIGC_picture_experiments/detector-next/round-eight-candidates/development-comparison.json)

CNNDetection、UniFD、AIDE、Community Forensics 384 继续作为四项预定基线。对应工作阈值为 `0.0036185053177177906`、`0.4983702003955841`、`0.9094412922859192` 和 `0.1890275627374649`。项目和 Community Forensics 使用 CUDA 批大小 4，UniFD 使用批大小 8，CNNDetection 与 AIDE 逐图评分。原始发布图用于正式判定，另做统一 224 × 224 JPEG Q90 处理的同图诊断。

## 独立终测方案

使用 OpenFake `d55c35d7425ae688a161c5026000352e0e91d331` 的 `core/test`，预定生成域为 GPT Image 1.5、Midjourney 7、FLUX.2 Klein 9B。保留发布样本字节并用发布行校验值核对。使用种子 97，每个 Parquet 分片从前 47 个完整行组抽两个。抽样按标注、图像尺寸、可解码性与查重进行。每对短边比不超过 1.5，优先选择与生成图编码相同且短边最接近的 DOCCI 真图。最初计划每域 60 对，首次评分之前的清单准备仅找到 55 对合格 Midjourney 7 样本，因此把三个域统一定为各 55 对，继续沿用上述尺寸和查重规则。真图和生成图没有发布方同源配对关系，独立来源组按发布行 ID 记录。排除同文本生成提示和解码像素重复、感知近重复图。按实际来源组配对重采样 2,000 次复核宏 AP 差值。 [OpenFake 发布版本](https://huggingface.co/datasets/ComplexDataLab/OpenFake/tree/d55c35d7425ae688a161c5026000352e0e91d331) · [终测数据准备](../../../AIGC_picture_experiments/detector-next/prepare_round_eight_holdout.py) · [评分脚本](../../../AIGC_picture_experiments/detector-next/score_round_eight.ps1)

终测有 330 张图，来自 13 个发布分片、26 个行组，真图与生成图各 165 张。记录的最大配对短边比为 1.5。真图全部为 JPEG。三个生成域的 JPEG 数依次为 21、0 和 53，其余为 PNG，编码和内容来源仍可能影响原图得分。开发选模和五项模型阈值在终测首次评分前写入文件。 [数据溯源](../../../AIGC_picture_experiments/detector-next/round-eight-holdout/terminal-provenance.csv) · [正式评分设置](../../../AIGC_picture_experiments/detector-next/round-eight-evaluation/selection.json)

## 独立原图结果

项目误报 3/165（1.82%），检出 89/165（53.94%）。达到 70% 召回需检出至少 116 张，本轮少 27 张。宏 AP 为 86.73%，高于最强预定基线 Community Forensics 384 的 82.64%。差值为 +4.09 个百分点，按 330 个来源组配对重采样 2,000 次得到 95% 区间 +1.84 至 +6.32 个百分点。AIDE、CNNDetection 和 UniFD 的宏 AP 分别为 77.64%、51.41%、39.91%。本轮通过误报和宏 AP 两项，召回低于目标。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-eight-evaluation/original/paired-comparison.json)

- FLUX.2 Klein 9B 检出 10/55，AP 为 71.02%。
- GPT Image 1.5 检出 33/55，AP 为 92.65%。
- Midjourney 7 检出 46/55，AP 为 96.52%。

评分后用同一批已查看样本逐一检验可用阈值。在真实图误报率不超过 10% 时，现有分数最多检出 103/165（62.42%）。该诊断用于定位改进方向，正式判定仍采用评分前保存的阈值。 [已查看样本的阈值诊断](../../../AIGC_picture_experiments/detector-next/round-eight-viewed-operating-points.json)

## 转码诊断

统一转成 224 × 224 JPEG Q90 后，项目宏 AP 为 68.01%，比最强转码基线 Community Forensics 384 的 59.77% 高 8.23 个百分点，95% 区间为 +4.17 至 +11.95 个百分点。沿用原图工作阈值时，误报 2/165（1.21%），召回 2/165（1.21%）。原图与转码五项模型的 3,300 条逐图预测均有效，已核对样本 ID、图像路径、标签、域、来源组和工作阈值。 [转码配对结果](../../../AIGC_picture_experiments/detector-next/round-eight-evaluation/jpeg224-q90/paired-comparison.json)

评估归档权重与所选检查点逐字节一致。三个新 CUDA 进程分别推理一张 DOCCI 照片、一张 Midjourney 7 图和带空格路径的自选照片，均重载阈值并得到判定 `0`、`1`、`0`。第九轮针对 FLUX.2 Klein 9B 和 GPT Image 1.5 的漏检补充同编码训练对。 [归档权重](../../../AIGC_picture_experiments/detector-next/round-eight-delivery/model.pt) · [单图重载日志](../../../AIGC_picture_experiments/detector-next/round-eight-delivery/single-image.log) · [第九轮训练记录](aigc_detector_iteration_9.md)
