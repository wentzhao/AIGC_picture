# AIGC 图像检测第七轮实验

第六轮的项目误报和召回已达到要求，宏 AP 低于 AIDE。两种原图编码与真伪标签完全重合。对相同图像统一转码后，项目和 AIDE 的排序均有明显变化。新的开发数据优先采用真实图和生成图具有相同发布预处理的来源。 [第六轮实验](aigc_detector_iteration_6.md)

本轮准备使用 AI-Generated Image Detection Dataset v2 发布版本 `fcf133e203bb70ed3ec4c6daedf7180b426f72f8` 的 Kandinsky 2.2 和 PixArt-Σ。发布方对两类图共同使用 EXIF 转正、居中裁切、Lanczos 缩放至 512 × 512、JPEG Q95 4:4:4 及 PNG 存储。生成提示来自对应真实图片的 BLIP-2 描述。连续分片按发布方的 `source_real_id` 配对并核对 `manifest.parquet` 的分区、标签和图像校验值。同源真图及生成图分到同一组，一个来源组仅用于一个域。发布验证划分用于开发，发布测试划分留作独立评估。 [发布版本](https://huggingface.co/datasets/Shanmuk4622/ai-detection-dataset-v2/tree/fcf133e203bb70ed3ec4c6daedf7180b426f72f8) · [数据准备脚本](../../../AIGC_picture_experiments/detector-next/prepare_round_seven_pairs.py)

准备脚本将图像与先前训练、开发和已经评分的终测图像进行解码像素及感知近重复检查。由于发布图经过重新裁切，检查包括既有图的原尺寸和 512 像素居中裁切两种视图。发布清单中的来源 ID 是该数据集自己的编号，无法保证覆盖跨发布版本的所有同源关系。四项开源基线继续使用 CNNDetection、UniFD、AIDE、Community Forensics 384。正式选择工作点后，才可对发布测试划分运行模型。

比对历史清单共读入 29,471 张图。发布验证划分形成 124 个配对来源组，共 248 张图。发布测试划分形成 132 个配对来源组，共 264 张图，其中 Kandinsky 2.2 为 73 对，PixArt-Σ 为 59 对。一组 PixArt-Σ 在查重时排除。全部样本在发布清单中的预处理版本为 1.2。 [开发来源](../../../AIGC_picture_experiments/detector-next/round-seven-paired/development/provenance.csv) · [终测来源](../../../AIGC_picture_experiments/detector-next/round-seven-paired/test/provenance.csv)

## 正式评分前的决定

在发布验证划分的 248 张图上，现有项目误报 1/124（0.81%）、检出 122/124（98.39%）、宏 AP 99.99%。Community Forensics 384 的宏 AP 99.95%，开发排序接近饱和。AIDE、UniFD 和 CNNDetection 分别为 60.06%、59.00% 和 50.67%。项目模型的两项工作阈值指标均有余量，开发排序优势很小。正式评分沿用第六轮模型、输入处理、阈值 `0.46354146525493145` 及四项基线的阈值。不用这批发布验证图重新标定，不增加正式训练。 [开发分数汇总](../../../AIGC_picture_experiments/detector-next/round-seven-development-comparison.json) · [评分脚本](../../../AIGC_picture_experiments/detector-next/score_round_seven.ps1)

## 独立终测结果

发布的 512 × 512 PNG 上，项目误报 0/132（0.00%），召回 131/132（99.24%），两项均达到要求。Kandinsky 2.2 检出 72/73，PixArt-Σ 检出 59/59，两个域均无误报。项目与表现最好的开源基线 Community Forensics 384 在两个域内均达到 100% AP。宏 AP 差值为 0，按 132 个来源组配对重采样 2,000 次得到的 95% 区间在浮点精度内为零。两项排序饱和，第三项仍未通过。其余基线的宏 AP 为 AIDE 61.14%、UniFD 59.13%、CNNDetection 57.08%。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-seven-evaluation/original/paired-comparison.json)

同图转成 224 × 224 JPEG Q90 后，项目宏 AP 为 99.75%，比 Community Forensics 384 的 98.92% 高 0.83 个百分点，95% 区间为 +0.15 至 +1.82 个百分点。沿用原图阈值时误报 0/132，召回降至 46/132（34.85%）。已核对原图和转码共 2,640 条有效预测及其身份、标签、同源组和固定阈值。归档检查点与评估时逐字节一致，三个新 CUDA 进程成功推理真图、生成图与带空格路径的照片，结果依次为 `0`、`1`、`0`。 [转码配对结果](../../../AIGC_picture_experiments/detector-next/round-seven-evaluation/jpeg224-q90/paired-comparison.json) · [单图重载日志](../../../AIGC_picture_experiments/detector-next/round-seven-delivery/single-image.log)

第八轮将第六轮已经查看且漏检较多的 GPT Image 1.5 和 Gemini 3 Pro 用于补充训练和开发，另行寻找独立终测。 [第八轮训练记录](aigc_detector_iteration_8.md)
