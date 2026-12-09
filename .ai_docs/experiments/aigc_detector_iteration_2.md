# AIGC 图像检测第二轮实验

## 验收

原图独立终测的真实图误报率不超过 10%，生成图召回率至少 70%。项目模型的等权分域宏 AP 需高于最强的预定开源基线，且按来源组配对重采样所得 95% 差值区间下界为正。候选、阈值和终测清单在首次读取新版终测评分前确定。CNNDetection、UniFD 与 AIDE 延续第一轮的作者权重和同图比较口径。 [第一轮交付报告](aigc_detector_delivery.md)

## 第一轮数据上的诊断

将第一轮终测的 800 张图作为已查阅的诊断队列。以下每行直接在该队列扫描阈值，计算误报率约束内的最大召回，衡量已有排序是否提供足够的工作点。

| `mixed-local` 输入或分数 | 两域宏 AP | 误报率不超过 10% 时的最高召回 |
| --- | ---: | ---: |
| 原图 | 75.74% | 35.50% |
| 统一裁切至 224 并编码为 JPEG Q90 | 79.16% | 44.50% |
| 原图和上行转码分数等权平均 | 83.02% | 41.00% |
| 统一裁切至 224，保留解码后的 RGB | 78.16% | 40.50% |
| 最短边缩放到 448 | 76.73% | 37.25% |
| 保持原尺寸，仅编码为 JPEG Q90 | 81.37% | 50.00% |

DALL·E 3 域在 10% 误报约束下的召回由原图的 8.50% 升至裁切不转码的 48.50%，只转码保留尺寸时为 28.00%。同样的 224 裁切使 Midjourney 域的召回从 87.00% 降到 40.50%。尺寸与编码都影响工作点，两域变化幅度不同，接下来同时补训练覆盖和验证两种尺度的特征。

另用已查阅的 1,080 张图作逻辑回归试验。四折均按同源组划分，阈值只用各折拟合样本确定。两尺度连接特征的折外宏 AP 为 98.79%，误报 5.37%、召回 96.67%。原尺寸特征的误报为 8.33%、召回 96.67%。整域留出 DALL·E 3 时，双尺度误报升至 64.00%，反映了同源组留出与新域泛化的区别。这些数据用于挑选候选方向。

## 数据和对照

补数从 SynthBuster+ 固定版本 `dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5` 的训练划分取 RAISE-1k 真图及同源的 DALL·E 2、DALL·E 3 生成图。已核实三个来源各有 640 个可匹配原图 ID，与首轮终测的 RAISE 组不重叠。按原图 ID 分组留出 DALL·E 3 开发对，DALL·E 2 与相应真图供增量训练。储存原始字节，并用已有原图 ID、解码 RGB 与近重复筛查处理各分区。实验只作非商业研究。 [SynthBuster+ 发布](https://huggingface.co/datasets/marco-willi/synthbuster-plus) · [原 Synthbuster 说明](https://github.com/qbammey/synthbuster) · [RAISE 声明](https://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf)

新训练对照保持 4,000 张、两类各 2,000 张、种子 17 和 630 次优化更新。新增配对图按标签替换同量 ProGAN 样本。两组用同一训练清单、优化配置和增广。原尺寸组沿用原有特征配置，双尺度组连接原尺寸中心视图与保持宽高比缩放后裁切为 224 × 224 的视图的 CLIP 特征，局部高通分支对两种尺度的图块编码后平均。两份权重分别存储输入模式和开发阈值。开发阈值以 7.5% 的真图组误报上限留出余量。

两个输入模式均已在 RTX 3060 上用小批真实图片完成两次优化更新。每组的新进程批量重载都在 8 张开发小样上逐张复现原分数，单图重载返回同一阈值。第一轮交付权重也通过重载。正式训练已备妥，由用户启动。两组共用 4,000 张训练图和 844 张开发图。

实验脚本和逐图诊断在同级 `AIGC_picture_experiments/detector-next/`，包括 `prepare_raise_pairs.py`、`make_training_manifests.py`、`measure_input_views.py` 和 `train_round_two.ps1`。第二轮独立终测评分在开发选择之后进行，结果归入本记录。

第二轮开发另纳入 SynthCLIC 官方验证划分中的 CLIC 真图与 FLUX.1-schnell 配对，已解码并核查 102 对，共 204 张图。独立终测从 SynthBuster+ 官方验证划分取 Firefly 与 RAISE 配对，从 SynthCLIC 官方测试划分取 Imagen 3 与 CLIC 配对。初筛只读取来源和组 ID。前一来源有 160 对，后一来源有 428 对候选。保留 Firefly 的 160 对并在 Imagen 3 侧按固定种子选约 200 对，实际数量以解码与跨分区去重后的清单为准。 [SynthCLIC](https://huggingface.co/datasets/marco-willi/synthclic) · [CLIC 组织方与图像许可](https://archive.compression.cc/2021/tasks/index.html)
CLIC 开发对上，旧权重在原阈值下误报 78/102（76.47%），召回 84/102（82.35%），AP 为 48.52%。即使用该队列重新选阈值，误报 4/102（3.92%）时只召回 6/102（5.88%）。因此训练清单再加入 CLIC 官方训练划分的相机真图与 FLUX.1-dev，同源组与 FLUX.1-schnell 开发图和 Imagen 3 终测图隔离。仍在相同总预算内替换等量 ProGAN，最终配额记录在训练清单。 [SynthCLIC 发布说明](https://github.com/marco-willi/clip-cues#datasets)

实际入选的新增训练样本为 RAISE/DALL·E 2 400 对、CLIC/FLUX.1-dev 200 对。训练同时保留各标签 1,000 张 Stable Diffusion 1.4 域样本，以及各标签 400 张 ProGAN 域样本。开发清单含 GLIDE 100 张、VQDM 180 张、RAISE/DALL·E 3 360 张和 CLIC/FLUX.1-schnell 204 张。验证沿用 320 张 ProGAN 图。脚本已核对分区间的样本 ID、组 ID、解析后的路径和所有文件的存在性。

从 PowerShell 启动以下命令，等待原尺寸组和双尺度组各输出一行 `Completed`。

```powershell
& 'E:/2027/project/AIGC_picture_experiments/detector-next/train_round_two.ps1'
```
## 已准备的独立终测

实际清单共 718 张、359 个同源组。Firefly/RAISE 真、假各 159 张，Imagen 3/CLIC 真、假各 200 张。Firefly 候选中有一个 RAISE 原图 ID 与此前训练图 ID 不同，但解码 RGB 完全相同，移除了该源图及其对应的生成图。新清单与训练、验证、开发及已查阅的首轮终测均通过样本 ID、同源组和解析路径的隔离核查。正式评分在四项开发阈值确定后执行。 [新终测清单](../../../AIGC_picture_experiments/detector-next/holdout/terminal.csv) · [终测来源记录](../../../AIGC_picture_experiments/detector-next/holdout/terminal-provenance.csv)

## 正式训练进度

原尺寸组已使用 4,000 张训练图完成 630 步。其 844 张开发图的宏 AP 为 89.20%。在 7.5% 的误报约束下，实际误报 31/422（7.35%），召回 285/422（67.54%）。仅用开发集把误报上限放宽到验收上限 10% 时，原尺寸的最高召回为 312/422（73.93%），实际误报 41/422（9.72%）。分域召回中 FLUX.1-schnell 为 52.94%，后续会结合双尺度组结果再定正式输入模式和阈值。

原尺寸组在 102 对 CLIC/FLUX 开发图上将 AP 从旧模型的 48.52% 提高到 73.19%。按同源组配对重采样 2,000 次，差值为 +24.67 个百分点，95% 区间 +19.81 至 +29.60。在同一开发队列把误报约束为 10% 时，最高召回由 5.88% 提高到 29.41%。这表明补数缓解了该域的排序损失，该域仍有明显的召回缺口。

双尺度组同样用满 4,000 张图、完成 630 步。两组训练和开发清单逐字节一致。双尺度组在 844 张开发图上的宏 AP 为 92.19%，阈值 `0.6632707715034485`。实际误报为 31/422（7.35%），召回为 340/422（80.57%）。相比原尺寸组，双尺度多检出 55 张生成图。DALL·E 3 开发组召回为 170/180（94.44%），FLUX.1-schnell 为 66/102（64.71%）。按预先约定的开发条件，选用双尺度组参加独立终测，每个方法的工作阈值仍各自在同一开发清单内按 7.5% 的误报上限确定。

开发集的同源组配对重采样使用 2,000 次、种子 17。双尺度组相对原尺寸组的宏 AP 差为 +2.99 个百分点（95% 区间 +1.60 至 +4.32），召回差为 +13.03 个百分点（+9.60 至 +16.48）。两组误报点估计相同，配对差值区间为 −2.09 至 +2.14 个百分点。另看 CLIC/FLUX 开发域，双尺度组的 AP 提升 +9.30 个百分点（+4.64 至 +13.54）。

RTX 3060 上，原尺寸和双尺度训练特征提取分别用时 231.9 秒和 308.2 秒，峰值分配分别约 988 MiB、1,068 MiB。两个分类头各自优化用时约 5.22 秒和 4.97 秒。统计中的训练特征时间不含模型加载，也不含验证与开发特征提取。 [开发消融配对结果](../../../AIGC_picture_experiments/detector-next/round-two-development-comparison.json)

## 独立终测结论

四个方法在原图和 JPEG 版本上均获得 718/718 项有效评分。配对区间按 359 个同源组重采样 2,000 次。工作阈值为双尺度项目 `0.6632707715`、UniFD `0.2473434657`、CNNDetection `0.0003894791`、AIDE `0.9205273390`，均在读取本轮终测评分前按同一份开发集确定。

| 方法 | 原图宏 AP | 原图误报 | 原图召回 | JPEG 宏 AP | JPEG 误报 | JPEG 召回 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双尺度项目模型 | 79.17% | 15.88% | 63.79% | 68.90% | 1.67% | 4.74% |
| UniFD | 72.61% | 6.96% | 42.90% | 44.42% | 1.95% | 0.00% |
| CNNDetection | 57.64% | 15.88% | 25.91% | 45.06% | 4.18% | 2.51% |
| AIDE | 60.95% | 6.69% | 10.58% | 46.30% | 0.00% | 0.00% |

原图上，项目对 UniFD、CNNDetection、AIDE 的宏 AP 差分别为 +6.56、+21.54 和 +18.22 个百分点。对应配对 95% 区间为 +4.56 至 +8.45、+17.08 至 +25.43、+15.61 至 +21.09 个百分点。原图排序指标达到要求，误报 57/359、召回 229/359，两个实际工作点指标均未达标。 [原图配对结果](../../../AIGC_picture_experiments/detector-next/round-two-evaluation/original/paired-comparison.json)

| 域 | 原图 AP | 原图误报 | 原图召回 | JPEG AP | JPEG 误报 | JPEG 召回 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Firefly 与 RAISE | 99.89% | 2.52%（4/159） | 98.74%（157/159） | 85.01% | 0.00%（0/159） | 6.29%（10/159） |
| Imagen 3 与 CLIC | 58.45% | 26.50%（53/200） | 36.00%（72/200） | 52.80% | 3.00%（6/200） | 3.50%（7/200） |

转码后项目模型的 263 张图发生判定翻转。两域总体召回为 17/359（4.74%）。Firefly 发布图为 JPEG、RAISE 配对真图为 PNG，尺寸也存在系统差异。转码同时统一尺寸和编码，原图得分很高的 Firefly 域受到明显影响。按已查阅的原图扫描阈值，整体在 10% 误报约束下最高召回也只有 55.43%，Imagen 3 单域约束下最高为 15.00%，需要改善排序。 [JPEG 配对结果](../../../AIGC_picture_experiments/detector-next/round-two-evaluation/jpeg224-q90/paired-comparison.json)

第二轮权重和失败证据均已归档。临界样本 `next-clic-0049-1` 在 CUDA 批量模式中分数刚好等于工作阈值，判为 `1`。CPU 单图新进程输出 `0.6612936854`，判为 `0`。另在三个新 CUDA 进程成功重载一真、一假及带空格路径的作者示例，输出分数、判定和原阈值齐全。 [第二轮权重](../../../AIGC_picture_experiments/detector-next/round-two-delivery/model.pt) · [单图日志](../../../AIGC_picture_experiments/detector-next/round-two-delivery/single-image.log)

## 第三轮依据与安排

Community Forensics 作者 384 权重作为第三轮研究对照，在本轮已查阅队列上用原开发阈值实测宏 AP 88.60%、误报 11.42%、召回 68.52%。其 Imagen 3 AP 80.27%，强于双尺度模型的 58.45%。双尺度模型在 Firefly 域表现更强。两者以等权平均 logit 融合后，在阈值仍取自原开发集的已查阅队列上，宏 AP 为 89.67%、误报 12.81%、召回 80.22%。融合试验与正式第二轮对照独立记录。第三轮在评分前将 Community Forensics 单独列为额外基线，保留 CNNDetection、UniFD 和 AIDE。 [Community Forensics 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Park_Community_Forensics_Using_Thousands_of_Generators_to_Train_Fake_Image_CVPR_2025_paper.pdf) · [作者 384 权重](https://huggingface.co/OwensLab/commfor-model-384) · [融合试验](../../../AIGC_picture_experiments/detector-next/round-three-fusion-pilot.json)

第三轮训练加入来自 SynthCLIC 官方训练划分的 200 对 CLIC/Imagen 3 样本，与第二轮的 Imagen 3 测试源图组隔离，按标签取代等量 ProGAN。总训练仍为 4,000 张，使用双尺度模式，种子 17，630 步。把已经查阅的 718 张第二轮终测图与原 844 张开发图合并用于后续选择和阈值标定，独立终测另外准备。项目候选为新训练的双尺度模型及其与 Community Forensics 384 的等权 logit 融合。小批已用真实权重验证融合计算、单图加载和缺权重提示。

第三轮训练复跑命令如下。新增下载的归档缓存位于 `D:/AIGC_picture_experiments_cache/`。此前 CLIC 训练归档复制核验后也移至该目录，原缓存路径以 Windows 目录联接保留。各轮实际样本和评分记录仍在项目同级实验目录。

```powershell
& 'E:/2027/project/AIGC_picture_experiments/detector-next/train_round_three.ps1'
```
第三轮新终测预先指定为 SynthCLIC 官方测试的 SD3 Medium 配对，以及 AI Detector Arena v0.1 的 Qwen 2512、Ideogram v3、Wan v2.6 原图。Arena 各域按动物、食物、风景、肖像、产品五类抽取数量匹配的真实照片，同一真图只用于一个域。CLIC 按配对的原图 ID 分组，排除第二轮已评分的组。正式阈值由扩展开发集确定。首次评分前还需完成全部下载、解码和分区核对。 [AI Detector Arena v0.1 发布](https://github.com/AI-Detect-Arena/benchmark-dataset/releases/tag/v0.1) · [SynthCLIC 发布](https://huggingface.co/datasets/marco-willi/synthclic)
