# AIGC 图像检测第五轮实验

## 第五轮标定规则

沿用第三轮训练的双尺度 CLIP 和 Community Forensics 384 等权 logit 融合参数。本轮在开发数据中纳入第四轮已查看的 696 张原图，与原 2,202 张开发图合并。将每个模型的开发组误报上限定为 6%，在满足约束的阈值中最大化召回。四项预定开源基线为 CNNDetection、UniFD、AIDE、Community Forensics 384。独立原图验收仍按总体误报不超过 10%、召回至少 70%，以及项目对最强预定基线的宏 AP 配对 95% 区间下界大于零。仍用按组重采样 2,000 次。 [第四轮实验](aigc_detector_iteration_4.md)

只在已查看图上的比较显示，合并数据使用 6% 上限时，先前三个分区的误报率依次为 5.12%、9.06%、4.60%，召回依次为 86.81%、89.69%、71.55%。其中最后一项对应已查看的第四轮原图。分区结果用于决定第五轮工作点，与新终测成绩分开记录。

## 新独立测试设计

从 EvalGEN 作者发布 `9477ec39a78f37620f560b44dd8f8c3080e1bc33` 提取 Infinity、NOVA、OmniGen 的完整图像，固定随机种子 53。同一 GenEval 提示只抽一个生成模型、一个发布渲染。真实照片来自 MS COCO `val2017` 作者发布，按提示中至少一个主要物体类别匹配，限制为来源许可可追溯且物体占照片面积至少 1.5% 的非拥挤标注。照片及生成图使用各自发布的原始图像文件。在采用清单前，与之前所有训练、开发和已查看图像做已知来源组、解码像素和近重复检查。生成提示与匹配的真实照片使用各自来源组。 [EvalGEN 作者发布](https://huggingface.co/datasets/Junwei-Xi/EvalGEN) · [GenEval 提示](https://github.com/djghosh13/geneval/blob/main/prompts/evaluation_metadata.jsonl) · [MS COCO](https://cocodataset.org/)

实际终测共 900 张图，Infinity、NOVA、OmniGen 每域各 150 张生成图和 150 张 COCO 照片，合计 900 个来源组。COCO 原图从官方 S3 镜像取得，和 EvalGEN 生成图按主要物体类别匹配。三个生成器域与先前训练、开发、已查看终测的生成器域分开，样本通过原图 ID、解码像素与近重复核查。 [独立清单](../../../AIGC_picture_experiments/detector-next/round-five-holdout/terminal.csv) · [图像溯源](../../../AIGC_picture_experiments/detector-next/round-five-holdout/terminal-provenance.csv)

## 标定后的工作点

新开发集共 2,898 张。项目工作阈值冻结为 `0.46354146525493145`。开发集误报 85/1,449（5.87%），召回 1,214/1,449（83.78%）。四项基线的工作阈值为 UniFD `0.5797311664`、CNNDetection `0.0073109926`、Community Forensics `0.2948343754`、AIDE `0.9139884710`。在独立 900 图的首次评分前保存所有阈值及设备配置。 [选模记录](../../../AIGC_picture_experiments/detector-next/round-five-evaluation/selection.json)

## 原图结论

融合模型在 900 张独立原图中误报 0/450（0.00%），检出 449/450 张生成图（99.78%）。融合模型和 Community Forensics 384 在三个域内均把全部生成图排在全部真图之前，宏 AP 均为 100.00%，配对差值和区间在数值精度内均为零。两个实用指标达到要求，排序优势无法判定。五项方法的原图评价使用了相同的 900 张图。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-five-evaluation/original/paired-comparison.json)

发布版本的真图和生成图均为 JPEG，但源尺寸截然分开。生成图短边全部为 1,024 像素，真图短边介于 176 至 640 像素。该数据适合记录两个模型的工作阈值效果，也暴露了源尺寸和过易排序带来的判别上限。下一轮保留本轮模型参数、阈值和输入处理，在尺寸重叠的独立原图上复核。 [第六轮实验](aigc_detector_iteration_6.md)

## 转码与归档

同一批图统一处理至 224 × 224 JPEG Q90 后，项目宏 AP 为 99.63%，高于最强基线 Community Forensics 的 98.21%。差值 +1.43 个百分点，95% 区间 +0.80 至 +2.14。这一诊断的误报为 0/450，召回降至 155/450（34.44%）。已核对原图和转码的 9,000 条逐图结果，全部有效。第五轮权重在三个新进程中成功推理一张真图、一张生成图及带空格路径的自选图。 [JPEG 配对结果](../../../AIGC_picture_experiments/detector-next/round-five-evaluation/jpeg224-q90/paired-comparison.json) · [归档权重](../../../AIGC_picture_experiments/detector-next/round-five-delivery/model.pt) · [单图日志](../../../AIGC_picture_experiments/detector-next/round-five-delivery/single-image.log)

补做尺寸诊断。对同一已查阅清单仅用 Lanczos 把长边超过 640 的图等比缩至 640，不实施 JPEG 重编码。两项方法宏 AP 仍都为 100.00%，误报均为 0。使用原工作阈值，项目召回 446/450（99.11%），Community Forensics 召回 434/450（96.44%）。该诊断表明，消除输入宽高上的完全分离，仍不足以打破这个队列的排序平局。 [尺寸诊断结果](../../../AIGC_picture_experiments/detector-next/round-five-size-control/metrics.json)
