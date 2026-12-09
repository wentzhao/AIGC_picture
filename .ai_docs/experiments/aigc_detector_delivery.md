# AIGC 图像检测模型研发与交付

## 方法

项目冻结 OpenAI CLIP ViT-L/14 的权重，沿用 UniFD 的 RGB 与中心裁切预处理。线性头直接使用 768 维图像特征。局部候选从输入图的四个四分点裁取 48 × 48 像素块。它计算 RGB 与 3 × 3 局部均值的差，用两层卷积编码高通残差，对位置和图块求平均，再将 16 维局部特征和 768 维 CLIP 特征一并送入分类头。小图在边缘复制填充。这个结构借鉴 AIDE 组合全图语义与局部噪声的思路，采用固定位置和轻量残差卷积。 [AIDE 论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b0303773962ea1b5394c3a83cc7dd066-Abstract-Conference.html) · [作者实现](https://github.com/shilinyan99/AIDE) · [UniFD 论文](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html)

训练在两类图像上使用相同的增强分布。缩放因子从 0.65、0.8、1.0、1.2 中抽取，JPEG 从原格式、Q70、Q85、Q95 中抽取。每张训练图由种子和相对路径决定增强，三组共享的图像使用同一结果。验证和开发使用原图。终测另用同一张图的 224 × 224、Lanczos 裁切、4:4:4 JPEG Q90 运行各检测器，以测量输入格式与尺寸变化的共同影响。 [Fake or JPEG?](https://arxiv.org/abs/2403.17608)

## 数据与来源

- **原始训练池**含清理后、与作者归档核验过的 16,997 张 ProGAN 域真图和生成图。实验对照以种子 17 按类别和标签抽取 4,000 张，标签各 2,000 张。 [ProGAN 数据核验记录](aigc_detection_project.md) · [CNNDetection 作者仓库](https://github.com/PeterWang512/CNNDetection)
- **新增扩散训练数据**取自 GenImage Stable Diffusion v1.4 官方训练划分。下载固定修订 `3f4b9f921a673be09a93b335ed728cea0c6ecf33` 的两个 Arrow 镜像分片，合计 993,697,376 字节。逐图解码、按类别和标签抽样后保留 2,000 张，各标签 1,000 张。核对镜像记录的图像字节校验值，2,000 张均一致。真实图片按 ImageNet 训练原图 ID，生成图按域和发布图像 ID 分组。下载地址、原始相对路径、样本 ID 和分区记入 `sd14-provenance.csv`。样本采用 GenImage 原发布的非商业教学与研究条款。 [GenImage 论文](https://papers.neurips.cc/paper_files/paper/2023/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf) · [使用条款](https://github.com/GenImage-Dataset/GenImage/blob/main/License) · [下载镜像](https://huggingface.co/datasets/nebula/GenImage-arrow/tree/3f4b9f921a673be09a93b335ed728cea0c6ecf33/data/train/stable_diffusion_v_1_4)
- **混合训练清单**在每个标签内用 1,000 张新增图替换同数量 ProGAN 样本，保留等量的两个训练来源及两类标签。训练并集 6,000 张。开发集 280 张，GLIDE-100-27 真、假各 50 张并按同源配成 50 组，VQDM 真、假各 90 张且逐图分组。两个开发域共 230 个独立组，含真实图的组共 140 个。同域验证从 3,000 张核验过的留出图中，以固定种子按 20 个类别和两个标签等额抽出 320 张。
- 新增训练数据与原训练、验证、开发和历史终测图像通过来源 ID、解码 RGB 和 128 位双向差分图像指纹核查。近重复筛查阈值为汉明距离不超过 6。该筛查有助于发现重编码和相似图，严重裁剪或几何变化可能逃过筛查。
- **独立终测**共 800 张、600 个来源组。Midjourney v5 来自 GenImage 官方验证划分，真图和生成图各 200 张，两类的 148 个 ImageNet 类别计数相同。真图使用 ILSVRC 原图 ID，生成图使用 GenImage 发布 ID，共 400 组。DALL·E 3 来自 SynthBuster+ 的 Synthbuster 子集，使用同一源照片 ID 配对 RAISE-1k 真图和对应提示词生成图，各 200 张、共 200 组。该来源提供 PNG 版本，本文的原图比较以所下载的版本为准。终测中排除了与训练、验证、开发和历史终测重叠或疑似近重复的样本。 [GenImage 分片](https://huggingface.co/datasets/nebula/GenImage-arrow/tree/3f4b9f921a673be09a93b335ed728cea0c6ecf33/data/test/Midjourney) · [ImageNet 验证标签](https://github.com/tensorflow/models/blob/master/research/slim/datasets/preprocess_imagenet_validation_data.py) · [Synthbuster 发布](https://zenodo.org/records/10066460) · [SynthBuster+ 固定版本](https://huggingface.co/datasets/marco-willi/synthbuster-plus/tree/dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5) · [RAISE 许可](https://loki.disi.unitn.it/RAISE/data/RAISE_License.pdf)

## 实验口径

三组训练为 ProGAN 加线性头、混合数据加线性头、同一混合数据加局部特征。每组使用相同种子 17、Adam 学习率 0.001、分类头批大小 64 和 630 个优化步骤。三组复用同图同增强的冻结特征。CPU 试跑目录 `ablation-cpu` 的训练特征提取停在 512/6,000 张。三组正式权重由后续独立启动的 CUDA 运行生成。

正式运行使用 Windows Conda `torch_env`、Python 3.10.20、PyTorch 2.5.1、torchvision 0.20.1 和 CUDA 11.8，在 RTX 3060 Laptop GPU 上以批大小 4 抽取特征。预检另用三组各 2 步核验有限损失、局部卷积更新和独立进程重载。预检单图和批量分数的最大绝对差为 0.000055，所测试图像的阈值和判定一致。

工作阈值在开发集上限制真实图组误报率不超过 10%，优先选择生成图召回最高的阈值。项目候选优先选开发召回达到 70% 的模型，再按开发等权宏 AP、召回率及同域验证 AP 排序。项目终测沿用训练时的 CUDA 特征与分类头设备配置。CNNDetection 与 UniFD 使用 CUDA FP32、作者权重以及各自的默认预处理和判定，CNNDetection 卷积关闭 TF32。UniFD 单独提取完整精度特征。每个模型在开发标定和终测使用相同精度与设备配置。

用旧交付模型和两项作者基线的 280 张开发评分估计尺度。旧项目宏 AP 为 97.29%，UniFD 为 96.09%，CNNDetection 为 74.74%。旧项目相对 UniFD 的配对差为 +1.20 个百分点，2,000 次按组重采样的 95% 区间为 −0.30 至 +2.76 个百分点。区间半宽约 1.53 个百分点。按宽度与样本组数平方根的反比粗估，将组数从 230 增至约 540 可把半宽降至约 1 个百分点。该估算用于定样本量，终测的差值方差取决于新生成器域。目标终测为 600 个独立组，每域真、假各 200 张，其中 DALL·E 3 与 RAISE-1k 按源照片配对。

终测主要指标为生成器域等权宏 AP。同一张原图及其转码只用于同一终测组。用 2,000 次同源组配对重采样报告项目和各基线的差值及 95% 区间。只有对终测宏 AP 最高的预定开源基线的差值区间下界为正，才认定有证据表明超过该基线。

## 正式训练与开发消融

三组各使用 4,000 张图完成 630 次优化更新。每张图在优化批次中出现 10 次，每组累计 40,000 次。ProGAN 线性组使用 ProGAN 域真、假各 2,000 张。两组混合模型均使用 ProGAN 域真、假各 1,000 张，加上 GenImage 的 ImageNet 真图 1,000 张和 Stable Diffusion v1.4 生成图 1,000 张。

三组共用 6,000 张训练图、320 张验证图和 280 张开发图的冻结特征。训练图特征抽取累计 221.88 秒，约 27.04 张/秒。验证和开发分别用时 8.44 秒、7.90 秒，三部分的 PyTorch 峰值分配均为 987.99 MiB。两组线性头分别在 CPU 用时 1.02 秒和 0.87 秒，局部头在 CUDA 用时 4.29 秒，训练峰值分配 48.04 MiB。分段用时来自抽取和优化日志，模型装载和界面启动时间另计。

| 训练组 | GLIDE AP | VQDM AP | 开发宏 AP | 开发召回 | 同域验证 AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| ProGAN + 线性头 | 95.15% | 94.19% | 94.67% | 80.71%（113/140） | 100.00% |
| 混合数据 + 线性头 | 94.09% | 96.28% | 95.18% | 87.14%（122/140） | 99.93% |
| 混合数据 + 局部特征 | 94.90% | 96.22% | 95.56% | 87.86%（123/140） | 99.93% |

三组在各自开发阈值下均误报 14/140 个真实图组，开发和验证评分覆盖率均为 100%。加入扩散训练样本后，线性头开发宏 AP 提高 0.51 个百分点，VQDM 的增幅抵消了 GLIDE 的下降。相同混合清单上加入局部特征后，开发宏 AP 提高 0.38 个百分点，开发集多检出 1 张生成图。按开发集的 230 个同源组配对重采样 2,000 次，两次改动对应的宏 AP 差值 95% 区间分别为 −1.72 至 +3.04 个百分点和 −0.20 至 +1.05 个百分点，两个区间均含零。

三组均达到开发召回 70%、真实图组误报 10% 的约束，按开发宏 AP 选中 `mixed-local` 进入独立终测。其权重为 `ablation-cuda/mixed-local/model.pt`，开发阈值为 `0.5193761587142944`。

## 独立终测与交付

CNNDetection 使用作者 `ea0b562` 修订的 `blur_jpg_prob0.5.pth`，UniFD 使用 `030495a` 修订的 `fc_weights.pth` 和官方 CLIP ViT-L/14。AIDE 使用 `6725b71` 修订和作者 `progan_train.pth`，官方权重文件为 3,592,077,976 字节。这三份公开权重基于 ProGAN 训练，终测生成器为 Midjourney v5 和 DALL·E 3。无法从作者公开权重排查各骨干预训练中的逐图重叠。 [CNNDetection 作者实现](https://github.com/PeterWang512/CNNDetection/tree/ea0b5622365e3a9cd31d1b54b6b5971131a839ab) · [UniFD 作者实现](https://github.com/WisconsinAIVision/UniversalFakeDetect/tree/030495aea3300a8b54c0ec37ec7fe1dd7e63c619) · [AIDE 作者实现与权重](https://github.com/shilinyan99/AIDE/tree/6725b710d5c437ab2f59792908ce0377dfc907de#model-zoo)

AIDE 作者权重在 CPU 上用 GLIDE 和 VQDM 各一真一假验证，4 张均有有效评分。正式 AIDE 在 CPU FP32 做 DCT，在 CUDA 对语义主干用 FP16，高通、局部残差分支和分类头保持 FP32。开发小批与 CUDA 全 FP32 比较，8 张默认判定一致，分数最大绝对差 0.001967。CNNDetection 与 UniFD 各用 4 张开发图对照 CPU 与 CUDA，默认判定均一致，分数最大绝对差分别为 0.00000296 和 0.00000090。配置与设备决定均记录在首次终测评分前的 `pre-test-protocol.md` 和 `terminal-cuda/selection.json`。

### 原图与转码评分

四个模型在每种输入上都得到 800/800 个有效评分。各域真、假各 200 张。表中误报率、召回率和平衡准确率均使用开发工作阈值，总体 AP 为两个域的等权宏 AP。开发工作阈值为项目 `0.5193761587`、UniFD `0.1089396775`、CNNDetection `0.0000047841` 和 AIDE `0.2343292981`。三项作者模型的默认阈值均为 `0.5`，逐图文件保留默认和工作阈值的判定。

| 模型 | 数据域 | 原图 AP | 原图误报率 | 原图召回率 | 原图平衡准确率 | JPEG AP | JPEG 误报率 | JPEG 召回率 | JPEG 平衡准确率 | 每种输入有效数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 项目模型 | DALL·E 3 | 55.51% | 62.50% | 79.50% | 58.50% | 79.66% | 12.00% | 52.00% | 70.00% | 400/400 |
| 项目模型 | Midjourney v5 | 95.97% | 11.50% | 88.00% | 88.25% | 78.66% | 3.00% | 21.00% | 59.00% | 400/400 |
| 项目模型 | 总体 | 75.74% | 37.00% | 83.75% | 73.38% | 79.16% | 7.50% | 36.50% | 64.50% | 800/800 |
| UniFD | DALL·E 3 | 42.23% | 12.50% | 2.50% | 45.00% | 41.66% | 4.00% | 0.00% | 48.00% | 400/400 |
| UniFD | Midjourney v5 | 73.44% | 9.50% | 34.00% | 62.25% | 45.85% | 6.00% | 2.50% | 48.25% | 400/400 |
| UniFD | 总体 | 57.83% | 11.00% | 18.25% | 53.62% | 43.76% | 5.00% | 1.25% | 48.12% | 800/800 |
| CNNDetection | DALL·E 3 | 32.89% | 31.50% | 2.00% | 35.25% | 36.30% | 12.50% | 1.00% | 44.25% | 400/400 |
| CNNDetection | Midjourney v5 | 72.60% | 14.00% | 50.00% | 68.00% | 50.26% | 8.50% | 10.50% | 51.00% | 400/400 |
| CNNDetection | 总体 | 52.75% | 22.75% | 26.00% | 51.62% | 43.28% | 10.50% | 5.75% | 47.62% | 800/800 |
| AIDE | DALL·E 3 | 31.18% | 82.00% | 4.50% | 11.25% | 44.22% | 3.50% | 4.50% | 50.50% | 400/400 |
| AIDE | Midjourney v5 | 88.82% | 7.00% | 66.00% | 79.50% | 48.99% | 3.00% | 2.00% | 49.50% | 400/400 |
| AIDE | 总体 | 60.00% | 44.50% | 35.25% | 45.38% | 46.61% | 3.25% | 3.25% | 50.00% | 800/800 |

原图默认阈值下，UniFD、CNNDetection、AIDE 的总体误报率分别为 4.00%、1.00%、36.50%，召回率分别为 7.50%、0.50%、29.25%。转码版在同一默认阈值下的误报率分别为 2.00%、0.75%、0.00%，召回率均为 0.25%。项目模型默认阈值等于工作阈值。

### 配对比较和误判诊断

原图最强预定基线为 AIDE。项目模型比 AIDE 高 15.74 个百分点，配对 95% 区间为 +13.34 至 +19.15 个百分点，达到本轮预定的原图排序指标。转码结果用于测量输入变化后的表现。两套结果按相同的 600 个来源组各重采样 2,000 次，随机种子为 17。

| 基线 | 原图项目减基线 | 原图配对 95% 区间 | JPEG 项目减基线 | JPEG 配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| AIDE | +15.74 | +13.34 至 +19.15 | +32.55 | +28.23 至 +36.43 |
| UniFD | +17.91 | +14.49 至 +21.54 | +35.40 | +31.82 至 +38.35 |
| CNNDetection | +23.00 | +18.93 至 +27.26 | +35.88 | +31.53 至 +39.48 |

所有差值和区间均为百分点，每项比较共有 800 个双方有效样本。

工作阈值在原图上检出 335/400 张生成图，同时误报 148/400 张真图。原图召回达到 70% 目标，误报率 37.00% 超过 10% 目标。其中 RAISE 真图误报 125/200（62.50%），Midjourney 域的 ImageNet 真图误报 23/200（11.50%）。转码后误报降至 30/400（7.50%），召回也降至 146/400（36.50%）。项目模型在工作阈值下翻转 339/800 张，其余三组分别为 UniFD 108 张、CNNDetection 156 张和 AIDE 315 张。统一裁切、缩放、JPEG 编码是一次联合干预，单独影响尚未测量。

两个人工复核的例子来自 DALL·E 3 域。RAISE 真图 `r1c5a4928t` 是带强光和浅景深的红色花朵特写，花瓣有细密亮色边缘，原图分数 `0.9975`，转码后 `0.9266`，两次均误报。DALL·E 3 生成样本 `r00869422t` 表现为有窗框的天顶壁画，原图分数 `0.0210`，转码后 `0.0719`，两次均漏检。图像描述来自逐图检查，错例本身不能确定模型使用了哪些特征。

回到开发集，以正式权重、阈值和相同转码重跑 280 张图。误报从 14/140 降到 6/140，召回从 123/140 降到 95/140，44/280 张判定翻转。这说明输入处理可改变同一批图在固定阈值下的工作点。开发真图来自 LAION-400M 与 ImageNet，RAISE 真实照片只出现在独立终测。本轮保留原始阈值和终测记录。下一轮若继续改进，需把更多相机来源纳入开发，分别控制缩放和 JPEG，再用新的独立样本核验误报与召回。

### 权重与新进程验证

交付文件为 [model.pt](../../../AIGC_picture_experiments/detector-workflow/delivery/model.pt)，包含局部特征分支和分类头的训练参数、标签、预处理配置及阈值 `0.5193761587142944`。检测器入口为 [scripts/evaluate.py](../../scripts/evaluate.py)。运行时从指定的本地 CLIP 源码与预训练骨干加载模型。适用对象为静态照片和整图 AI 生成图像，输出用于估计生成倾向，分数未经概率校准。

从交付目录分别启动三个 CUDA 进程，重载同一份权重完成以下检查。耗时包含 Python 和 CLIP 骨干启动。 [新进程复载日志](../../../AIGC_picture_experiments/detector-workflow/delivery/single-image.log)

| 样本 | 生成图分数 | 判定 | 耗时 |
| --- | ---: | ---: | ---: |
| Midjourney 域真图 `ILSVRC2012_val_00000096` | 0.009672 | 0 | 15.21 秒 |
| Midjourney v5 生成图 `537_midjourney_100` | 0.892790 | 1 | 13.64 秒 |
| 路径带空格的 CNNDetection 作者示例真图 | 0.014382 | 0 | 13.46 秒 |

坏图、缺项目权重和缺骨干权重已用小批权重在独立进程覆盖，三种情况均返回退出码 1，并分别输出可定位的错误。

## 历史回归与阈值边界

在课程实验的 800 张 ADM/BigGAN 原图上以 CUDA 批大小 4 复跑，800 张均有效。新版宏 AP 为 90.16%，ADM AP 为 85.53%，BigGAN AP 为 94.80%。旧交付权重在同批图上为 94.55%。按同源组配对重采样 2,000 次，新版宏 AP 变化为 −4.39 个百分点，95% 区间 −6.98 至 −2.08 个百分点。新版沿用本轮工作阈值时误报为 45/400（11.25%），召回为 289/400（72.25%）。这些样本已在早期实验中使用，本轮独立终测不含这 800 张图。 [历史实验说明](aigc_detection_project.md)

用正式权重在开发样本 `VQDM_1000_200_00_014_vqdm_00074` 复测阈值边界。CUDA 批大小 4 的分数为 `0.5193761587`，与阈值相等，判为 `1`。同一张图用新进程在 CUDA 单图入口得到 `0.5169332623`，在 CPU 单图入口得到 `0.5162987709`，均判为 `0`。这条样本可复现同一设备批量与单图间的判定变化，也测到了同批大小的设备分数差。单图进程实测约 23.2 秒（CUDA）和 25.7 秒（CPU），均包含进程启动及骨干加载，运行时还有其他模型评分。开发和终测的误报与召回指标对应实际批大小 4 的 CUDA 流程。 [PyTorch 数值说明](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html#batched-computations-or-slice-computations)

## 复跑

实验数据、原始日志和运行产物位于项目同级的 `AIGC_picture_experiments/detector-workflow/`。其中 `data/` 包含实际使用的训练、验证、开发与终测清单。每条新增图像可在来源清单中追溯到固定版本的远端归档。下载、解包、交叉查重和每轮运行的路径均相对于 `E:/2027/project`。

```powershell
$dataRoot = (Resolve-Path ..).Path
$exp = Join-Path $dataRoot 'AIGC_picture_experiments'
$work = Join-Path $exp 'detector-workflow'
$clipSource = Join-Path $exp 'UniversalFakeDetect-030495aea3300a8b54c0ec37ec7fe1dd7e63c619'
$run = Join-Path $work 'ablation-cuda-reproduction'
$env:PYTHONPATH = Join-Path $exp 'python-deps'
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue

conda run --no-capture-output -n torch_env python -B -s "$exp/workflow_ablation.py" `
  --progan "$work/data/progan-training.csv" --mixed "$work/data/mixed-training.csv" `
  --validation "$work/data/validation-320.csv" --development "$work/data/development.csv" `
  --data-root $dataRoot --clip-source $clipSource --backbone "$exp/clip-cache/ViT-L-14.pt" `
  --run-dir $run --device cuda --threads 4 --batch-size 4 `
  --chunk-size 32 --head-batch-size 64 --steps 630 --seed 17
```

正式运行保存在 `ablation-cuda/`。复跑选择新的输出目录。中断运行可在原命令中保留同一输出目录和参数并追加 `--resume`。各分段的特征抽取时间和显存记录在 `shared_extraction.json`，每组的样本使用计数、损失、阈值及分域评分记录在对应的 `training.json`，开发逐图结果见各组的 `development_predictions.csv`。

复跑正式同图评估及重载检查可执行以下命令。它沿用上文设置的 `$work`，使用已准备的 AIDE 作者权重和三组正式训练权重。该命令可在同一配置下恢复评分和统计。

```powershell
& "$work/run_terminal.ps1" -Baselines aide -Ablation "$work/ablation-cuda" `
  -BaselineDevice cuda -AideDevice cuda
```

两套逐图结果、默认与工作指标、配对区间分别保存在 `terminal-cuda/original/` 和 `terminal-cuda/jpeg224-q90/`。`terminal-cuda/selection.json` 记录候选、阈值和设备。`data/terminal-provenance.csv` 记录终测来源，原数据整理、下载与重叠排查过程保存在 `prepare_workflow_data.py`、`prepare_terminal.py`、`extract_synthbuster.py` 及对应日志中。单图命令见[项目 README](../../README.md#使用本轮交付权重预测单图)。

评估缓存只供同一设备和批大小续跑。中断可能发生在写入 `selection.json` 之前，清单与逐图文件也无法透露生成分数的设备，所以新运行先把评分设备和批大小记入输出目录内的 `score-devices.json`。已有选模记录继续提供原运行的设备信息。需要切换配置、或旧缓存缺少设备记录时，使用新的输出目录并保留旧结果。AIDE 续跑复用成功行、重试失败行与未评分样本，新的错误追加到对应的 `*.errors.log`。消融续跑、评分与交付的输出路径均先解析并检查 `train/` 只读边界。
