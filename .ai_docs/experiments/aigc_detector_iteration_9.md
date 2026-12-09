# AIGC 图像检测第九轮实验

第八轮项目在 OpenFake 原图上超过最强预定基线，固定工作点召回为 53.94%。FLUX.2 Klein 9B 检出 10/55，GPT Image 1.5 检出 33/55。评分后对已查看原图的阈值诊断表明，在 10% 误报上限内，项目现有分数最多达到 62.42% 召回。第九轮调整训练构成以改善这两个域的分离。 [第八轮实验](aigc_detector_iteration_8.md)

从第八轮缓存中尚未参与评分的 OpenFake 公开发布行抽取 230 对真图和生成图。FLUX.2 Klein 9B 占 180 对，GPT Image 1.5 占 50 对。真图来自 DOCCI。460 张新增图均采用发布 JPEG 字节，两类图的配对短边比不超过 1.5。筛除重复提示、原尺寸或居中裁切后的像素重复及感知近重复，并校验历史分区与新增训练组的独立性。原训练集中 Stable Diffusion 1.4 从真、假各 1,000 张减到各 500 张，按类别轮流抽取。训练总数为 3,598 张，验证为 320 张，开发为 4,078 张。第八轮已评分的 330 张图加入开发。 [训练清单](../../../AIGC_picture_experiments/detector-next/round-nine-inputs/train.csv) · [新增样本溯源](../../../AIGC_picture_experiments/detector-next/round-nine-inputs/training-provenance.csv) · [开发清单](../../../AIGC_picture_experiments/detector-next/round-nine-inputs/development.csv)

正式训练沿用双尺度 CLIP 与局部高通残差分类头、既有 JPEG 和缩放增强、630 个优化步和 6% 开发组误报上限。训练结束后比较分类头、新融合和上一版融合。独立终测从相同发布版本的其他 Parquet 行组准备，沿用三个生成域，所有样本在首次评分前与训练、开发和已查看终测做跨组、提示、像素和感知近重复检查。生成器覆盖包含训练中已有的生成器，独立性按样本及来源组界定。 [CUDA 启动脚本](../../../AIGC_picture_experiments/detector-next/train_round_nine.ps1) · [终测准备脚本](../../../AIGC_picture_experiments/detector-next/prepare_round_nine_holdout.py)

## 训练核验和开发选模

RTX 3060 Laptop GPU 已完成 630 个优化步，3,598 张训练图均参与。训练、验证和开发特征提取分别用时 395.88、13.71 和 354.60 秒。特征提取峰值显存分配为 1,068.30 MiB，分类头优化耗时 4.72 秒，最后一次记录的平均交叉熵为 0.23093。实际清单与训练前清单逐项一致。 [训练记录](../../../AIGC_picture_experiments/detector-next/round-nine-trained/training.json) · [运行参数](../../../AIGC_picture_experiments/detector-next/round-nine-trained/run.json)

在同一批 4,078 张开发图上，独立新分类头宏 AP 为 92.04%，误报 122/2,039，检出 1,460/2,039（71.60%）。新融合宏 AP 为 96.08%，误报 121/2,039，检出 1,801/2,039（88.33%）。第八轮融合重新按同批开发数据标定后，宏 AP 为 94.26%，误报 122/2,039，检出 1,800/2,039（88.28%）。

终测计划面向 OpenFake 三个生成域。选择时要求候选在全开发集达到 6% 组误报上限和 70% 召回，在已归档的 OpenFake 开发子集也达到 10% 误报上限和 70% 召回，再按子集宏 AP 排序。独立新分类头在子集上误报 0/165，检出 136/165（82.42%），其中 FLUX.2 Klein 9B、GPT Image 1.5 和 Midjourney 7 分别检出 49/55、43/55 和 44/55。新融合检出 99/165（60.00%），上一版融合检出 90/165（54.55%）。选定独立新分类头，使用全开发集标定阈值 `0.8639933466911316`，保留原图输入及检查点内双尺度预处理。四项预定基线继续为 CNNDetection、UniFD、AIDE 和 Community Forensics 384。 [候选比较和选择记录](../../../AIGC_picture_experiments/detector-next/round-nine-candidates/development-comparison.json)

## 独立终测清单

从同一 OpenFake 发布版本的 13 个分片中，用种子 107 各抽 3 个新增行组，共 39 个。每域选出 55 张发布生成图和 55 张 DOCCI 真图，共 330 张图、330 个来源组。训练、验证、开发与终测的样本 ID、路径和已知来源组均互斥。终测的所有 Parquet 行组与第八轮终测及第九轮新增训练图的行组互斥。配对只用于约束两张图短边比不超过 1.5。330 张中，165 张真图均为 JPEG。FLUX.2 Klein 9B 的 55 张生成图均为 JPEG，GPT Image 1.5 的 21 张为 JPEG、34 张为 PNG，Midjourney 7 的 55 张均为 PNG。 [数据溯源](../../../AIGC_picture_experiments/detector-next/round-nine-holdout/terminal-provenance.csv)

在首次终测评分之前保存 CUDA 批大小、输入处理、检查点、阈值和重采样设置。CNNDetection、UniFD、AIDE、Community Forensics 384 的阈值依次为 `0.0036185053177177906`、`0.6041316390037537`、`0.9059388637542725`、`0.15582261979579926`。用 330 个来源组进行 2,000 次配对重采样，评价项目相对最强预定基线的等权分域宏 AP 差值。 [评分前设置](../../../AIGC_picture_experiments/detector-next/round-nine-evaluation/selection.json)

## 独立原图验收

项目误报 **0/165（0.00%）**，检出 **141/165（85.45%）**，等权分域宏 AP 为 **99.57%**。四项预定基线中，Community Forensics 384 的宏 AP 最高，为 **79.64%**。项目高 **19.93 个百分点**，配对 95% 区间为 **+14.72 至 +23.81 个百分点**。AIDE、CNNDetection 和 UniFD 的宏 AP 分别为 78.03%、51.27% 和 44.21%。三项预定验收条件均达到。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-nine-evaluation/original/paired-comparison.json)

- FLUX.2 Klein 9B 检出 44/55（80.00%），AP 为 99.64%。
- GPT Image 1.5 检出 48/55（87.27%），AP 为 99.97%。
- Midjourney 7 检出 49/55（89.09%），AP 为 99.11%。

这次验证覆盖同一 OpenFake 发布版本中独立抽取的来源组，真图为 DOCCI 照片，部分生成器在训练中出现过。生成与真实图像的内容来源不同。Midjourney 7 域的编码与标签重合，FLUX.2 Klein 9B 域的真图短边为 1,535 至 1,536 像素，生成图短边均为 1,024 像素。配对比例限制了两类的尺寸差，尺寸分布仍有偏差。结论限于本轮抽样和原图条件。各轮失败证据保留在实验报告及相应逐图分数中。 [第八轮实验及前序记录](aigc_detector_iteration_8.md)

## 转码诊断

将同一批图统一裁切、缩放并重编码成 224 × 224 JPEG Q90 后，项目宏 AP 为 92.27%，高于此输入下最强基线 Community Forensics 384 的 60.71%。差值为 +31.56 个百分点，配对 95% 区间为 +23.53 至 +37.42 个百分点。沿用原图工作阈值时，误报 1/165（0.61%），召回 38/165（23.03%）。该诊断同时改变尺寸和编码。 [转码配对结果](../../../AIGC_picture_experiments/detector-next/round-nine-evaluation/jpeg224-q90/paired-comparison.json)

## 权重与单图推理

原图及转码的五项方法共 3,300 条逐图预测均有效。已核对样本 ID、图像路径、标签、域、来源组、固定阈值和配对重采样次数。交付的 `model.pt` 与评分检查点逐字节一致。用三个新 CUDA 进程分别推理终测照片、终测生成图和带空格路径的自选照片，判定依次为 `0`、`1`、`0`。新的 CPU 进程也以交付权重成功推理带空格路径的照片，重载同一阈值并判为 `0`。正式批量指标使用 CUDA，单图入口返回判定、分数和阈值。 [交付权重](../../../AIGC_picture_experiments/detector-next/round-nine-delivery/model.pt) · [CUDA 重载日志](../../../AIGC_picture_experiments/detector-next/round-nine-delivery/single-image.log) · [CPU 重载日志](../../../AIGC_picture_experiments/detector-next/round-nine-delivery/cpu-single.json) · [单图命令](../../README.md)
