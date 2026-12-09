# AIGC 生成图像检测实施计划

## 概述

先复用作者发布的代码、预训练权重和有标签的公开数据。首轮按顺序跑通 CNNDetection 官方 demo 和最小批量评估，再对比 CNNDetection 与 UniversalFakeDetect 在同一公开扩散切片的表现。交付可复跑命令、使用的数据与权重记录以及评估结果。严格复现某张论文表格或用本地数据重新训练，均在有明确研究问题时启动。[1][2]

制定计划时已核对文献、作者源码与可用环境。作者模型推理、公开切片整理与 AP 对比的实际结果见首轮复跑报告。

首轮覆盖真实照片与整图生成的静态图像，输出生成图像得分用于研究。局部编辑、换脸定位、视频检测与线上服务留待单独立项。计划分支名为 `feat/aigc_image_detection`。

仓库目前没有检测源码、运行环境清单或自动化测试。只读盘点发现 `train/progan_train/` 有 20 个类别，每类 `0_real` 和 `1_fake` 各 500 个 `.png` 文件，合计 20,000 张。每类每标签按文件名排序取前两张，80 张均经 Pillow 解码成功，均为 256×256 RGB PNG。全量解码、标签语义、许可和数据来源待核实。目录与 CNNDetection 公开结构相似，其论文实验使用 720,000 张训练图和 4,000 张验证图。本地数据的确切归属和与作者数据的重叠待查，本轮保持目录只读，不纳入公开复跑统计。[1]

## 需求分析

1. 用 CNNDetection 的作者权重在 CPU 上运行两张作者示例，并用两张自带有标签样例验证批量入口。保存命令、得分和运行日志。
2. 用两套作者发布的权重在同一份公开扩散样本清单上算 AP，记录各自的预处理、正负样本数、失败项、权重来源、软件版本和设备。
3. 说明结果对应哪一种复现实验，并保留公开复跑样本与后续项目开发、独立终测的来源和分组关系。
4. 只有在需要统一样本、导出逐图得分、修复已证实的兼容问题或交付本地工具时，在隔离环境增加必要的最薄适配。项目 CLI、训练代码和通用模型框架均留到出现实际项目需求时。

作者仓库放在主项目外的实验目录，优先使用现有 Conda 环境 `torch_env`。已用该环境的 Python 3.10.20、PyTorch 2.5.1 和 torchvision 0.20.1 验证 CPU 张量运算、图像转换及 RTX 3060 Laptop GPU 上的 CUDA 张量运算。此前 `c10.dll` 的 WinError 1114 出现在默认 Python 3.11.7 环境。`torch_env` 已能导入 NumPy 和 Pillow，CNNDetection 批量脚本需要补齐 `scikit-learn` 和 `tqdm`。运行 UniFD 前再核对 SciPy、FTFY、regex 及 `pkg_resources` 等额外依赖，遇到需要更换核心包版本的冲突时再使用单独环境。模型权重加载、小批推理及显存占用仍待验证。记录代码修订、Python、依赖版本和运行设备。CNNDetection 仓库许可证为 CC BY-NC-SA 4.0，UniversalFakeDetect 代码采用 MIT，GenImage 数据许可仅限非商业用途。实施时再单独核实权重和数据条款、下载和加载结果。第三方代码、权重、外部图像与原始日志留在实验目录，项目文档可记录结果与复跑命令。[1][2][3]

## 技术设计

### 复现层次与证据

1. **官方 demo。** 作者脚本能加载正确文件并对两张示例产生逐图得分，可验证输入、模型加载与推理链路。两张示例的输出只用于连通性检查。
2. **公开子集复跑。** 作者权重在指定公开样本上的 AP 和样本数可重跑。UniversalFakeDetect 对每个公开扩散域发布 1,000 张真图和 1,000 张生成图，而 README 说明论文扩散结果使用了更大的随机样本。即使跑完公开小版，结论也限于公开数据和实际设置。[2]
3. **严格重现指定论文实验。** 有论文表值对齐需求时，先选定表、列、训练及测试变体，确认原始划分、样本清单、权重或训练过程、预处理、配置、指标与差异容忍范围。缺少原评估样本或协议时，结果按公开复跑或近似复跑记录。
4. **本地 20,000 张重训。** 若后续需衡量本地域适应或有实验要求，先核实真实来源、生成器、许可和独立性，再沿用作者训练入口做本地实验。可用经验证的作者权重作对照。重训结果对应本地清单及其测试范围。

### 第 1 阶段运行命令

在 CNNDetection 实验目录内通过 `torch_env` 运行作者脚本，从作者指引取得 `weights/blur_jpg_prob0.5.pth`。本机探测两个作者仓库的 Git 连接被重置，已在内存读取两份 GitHub 官方源码 ZIP，修订为 CNNDetection `ea0b5622365e3a9cd31d1b54b6b5971131a839ab`、UniFD `030495aea3300a8b54c0ec37ec7fe1dd7e63c619`。可用同源 ZIP 安装并记录实际修订。CNNDetection 官方权重用 `?dl=1` 请求前 64 字节返回 HTTP 206，文件约 282 MB。完整下载和模型加载待执行。先确认作者批量脚本依赖已就绪，再运行以下命令。[1][2]

```text
conda run -n torch_env python -s -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.tensor([1, 2]).sum().item())"
conda run -n torch_env python -s demo.py --use_cpu -f examples/real.png -m weights/blur_jpg_prob0.5.pth
conda run -n torch_env python -s demo.py --use_cpu -f examples/fake.png -m weights/blur_jpg_prob0.5.pth
conda run -n torch_env python -s demo_dir.py --use_cpu -j 0 -b 1 -d examples/realfakedir -m weights/blur_jpg_prob0.5.pth
```

仓库自带的 `examples/realfakedir` 含真实与生成样例各一张，字节内容分别与单图示例相同，整批只验证目录读取及 AP 计算。单图使用作者默认无裁剪流程。批量设为 1 便于保留原有输入尺寸，Windows 将 DataLoader 工作进程设为 0。第 2 阶段用更大的有标签公开切片比较性能。[1]

### 第 2 阶段的公开对照

官方扩散 ZIP 对前 64 字节的请求返回 HTTP 206，文件约 918 MB。CLIP ViT-L/14 下载入口的 HEAD 返回 200，文件约 933 MB。两项合计约 1.85 GB，另需解包空间。完整下载、解包后的样本数和模型加载待核验。[2]

- **权重。** 保留 CNNDetection 的 `blur_jpg_prob0.5.pth`。UniversalFakeDetect 的源码 ZIP 内已查到 `pretrained_weights/fc_weights.pth` 分类头（4,083 字节），还需按作者代码加载对应的 CLIP ViT-L/14 图像编码器。分别记录主干与分类头的实际来源及加载结果。按作者预处理分别记录 CNNDetection 的无裁剪与归一化，以及 UniFD 的 224 中心裁剪与 CLIP 归一化。[1][2]
- **样本。** 首选 UniFD 官方扩散数据的 `glide_100_27` 生成图与配套 `laion` 真实图，按该作者的 `dataset_paths.py` 配置确认两类来源。共享输入清单按相对路径记录 `sample_id`、`label`（生成图为 1）、`dataset`、`source`、`generator` 及已知 `group_id`。有足够设备时跑作者公开的完整切片，资源有限先从两类等量固定抽样，例如各 50 张，保存实际样本 ID 和选择规则。避免两个脚本分别采样。若官方扩散包无法取得，核实许可后使用 GenImage GLIDE 的有标注 `val` 子集，按 GenImage 切片报告。[2][3]
- **执行。** 准备仅包含共享清单所选文件的 `0_real/1_fake` 目录，CNNDetection 读取其父目录。UniFD 在独立实验副本的 `DATASET_PATHS` 保留一条 `key=glide_100_27` 的记录，配置同一对目录并保留 `data_mode=wang2020`，路径保留 `0_real/1_fake` 以匹配作者过滤规则。选样后两类各有 `N` 张，显式传 `--max_sample N --batch_size 1` 与新的 `--result_folder`。实际可读取数低于 `N` 时，作者脚本可能回退至 100 样本上限，应先修复输入和选择规则再运行。CNNDetection 的 `ImageFolder.samples` 与 UniFD 的 `total_list/labels_dict` 可核对实际样本和标签，计数以可评分样本为准。README 的单域示例有缺参和结果键问题，当前作者脚本还硬编码 CUDA 与工作进程数，并会删除已存在的结果目录。仅在实验副本调整已证实的设备、工作进程、结果键或导出问题，并保留改动记录。[1][2]
- **指标。** 主指标用按生成图为正类的 AP，目录标签和 `sample_id` 应一一对应。若只需共同样本的 AP，沿用两套作者脚本输出。若需逐图诊断或 ROC-AUC，最薄适配导出 `sample_id, score`。记录每类预期、成功和失败样本数。缺样时修正输入后重跑，或在双方可评分的同一样本交集重算并列明排除。AP 差值反映两套完整检测器及其预处理在这个切片上的表现。作者分数用于排序与诊断，项目阈值另在开发集确定；UniFD 在评估集搜索阈值的输出只作诊断。[1][2]

### 项目开发与独立终测

公开复跑数据只承担复跑、开发或诊断任务。将其真实来源、样本 ID 和派生组登记到后续项目开发来源记录。项目需选模型或阈值时，优先在有 GAN 与扩散来源、且有明确分组的开发集完成，再记录模型、权重、预处理和阈值。开发覆盖不足时，先报告 AP、ROC-AUC 等无需阈值的结果，保留预先指定的 CNNDetection 作为对照。

后续项目终测可考察 GenImage BigGAN 和 Stable Diffusion v1.4，或 AIGIBench 的 FLUX1-dev，并补充来源可查的独立真实照片估计误报率。GenImage 多个目录的真实图来自 ImageNet，应核查跨切片真实图原图 ID；AIGIBench 训练部分复用了 ForenSynths 与 GenImage，须逐切片查证。以真实来源与原图标识组织派生组，检查各阶段的原图、裁切及重编码副本重叠。隔离证据不足的切片，其结果只作探索。公开真实照片与预训练可能接触的边界也应记录。[3][7]

跨生成器正式报告含逐域样本数、AP、ROC-AUC、有阈值时的 FPR、TPR 与独立真实来源结果。另用原图与相同 JPEG、降采样和模糊处理作成对诊断，检查语义、分辨率和压缩捷径。同源派生样本按原图汇总不确定性；真实图误报报告分子、分母及样本允许估计的区间。B-Free 提供后续降低数据偏差的路径；NTIRE 2026 可补充真实使用降质条件，其公开验证与测试划分不提供本地评估标签。[4][5][6]

## 实施策略

1. **跑通作者示例。** 获取 CNNDetection 的代码与官方权重，在 `torch_env` 中用 CPU 运行两张示例及 `examples/realfakedir`。产出实际命令、权重来源、每张示例得分、目录 AP 与计数、版本和设备。若权重下载失败，先复核作者提供的下载指引与下载内容，若仍无法取得，对作者权重的运行标记待完成。随机权重可用于环境诊断，结果记录为环境检查。
2. **对比公开切片。** 先在 CNNDetection 跑同一公共清单的小样本，再在依赖验证通过的环境从 UniFD 单批一张开始，记录耗时和峰值显存。有条件时完成双方约定的公开清单。产出两模型同表 AP、数据清单、预处理、失败数、取样规模、软硬件和执行记录。CUDA 不可用或显存不足时先完成 CNNDetection 和资料核对，随后按实际需要验证最小 CPU 兼容调整，或有合适 GPU 时补跑。受阻时记录报错和未完成边界。
3. **整理交付。** 首轮只需复跑说明、日志、样本清单及指标。仅当作者入口无法共享清单、无法提供需要的逐图分数或确认需要本地 CLI 时，新增评估适配并补 README 与必要验证。适配职责限于数据清单、设备入口与输出，模型实现、权重和预处理沿用作者来源。
4. **按需扩展。** 公开复跑结果确定下一项研究问题后，再选择重现指定论文结果、独立项目终测或本地训练。三类实验各记录独立数据清单、资源需求和所需的结果解释。若确有本地训练需求，允许在来源和许可核实后采用有依据的原始划分，或按原图组划分训练、验证及域内测试。

## 测试计划

- **官方 demo 与最小目录。** 两张示例分别能解析出有限的生成图像得分，目录实际计数与标签清单一致并输出可计算的 AP。复跑至少一条命令核对一致性，容差按实际设备记录。示例标签和模型判定是否一致只作观察。
- **同样本对照。** 对照两套入口实际读取的文件 ID、标签、每类计数及可评分分母，确保指标使用同一份输入。若新增逐图导出，用小批样本验证适配得分和作者路径一致，独立计算 AP 与作者脚本的结果核对，允许显示精度差异。
- **失败与资源。** 记录权重下载或加载失败、不可读图、误分类目录、CUDA/依赖问题、耗时和设备。UniFD 使用新输出目录。若本地 CPU 适配产生结果，保留改动、运行命令和已验证的输入范围。
- **后续项目终测。** 对两类样本应用相同的后处理，用成对原图检查指标变化。按来源与派生组核查训练、开发和终测重叠。阈值来自独立开发数据，真实来源子集只含真图时只报告 FPR。

## 验收标准

以下为实施阶段的验收项。下载、环境或运行问题分别记录在实验状态中，受影响的验收项保留待完成。

- [x] CNNDetection 作者模型在 CPU 完成两条单图命令与一条目录批量命令，留有得分、样本计数、AP、命令及运行环境证据。
- [x] CNNDetection 与 UniversalFakeDetect 在同一公开扩散切片上完成 AP 对照，记录共同样本清单、两套作者预处理与权重、实际样本数、失败项和可复跑命令。
- [x] 复跑报告注明作者 demo、公开子集、严格重现或本地训练对应的证据范围，保留复跑清单与之后项目终测之间的来源和分组记录。首轮验收以完成前两类工作为目标。
- [x] 使用保存的依赖版本、权重、样本清单和命令重跑同一公开子集，核对 AP 和样本数。

[首轮复跑报告](../../experiments/aigc_image_detection.md) 记录实际环境、命令、结果及验收证据。

## 参考文献与开源实现

- **[1]** Wang, S.-Y., Wang, O., Zhang, R., Owens, A. & Efros, A. A. *CNN-generated images are surprisingly easy to spot… for now*. CVPR 2020. ResNet-50 方法、官方评估代码与作者权重入口。 [论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_CNN-Generated_Images_Are_Surprisingly_Easy_to_Spot..._for_Now_CVPR_2020_paper.html) · [官方 CNNDetection](https://github.com/PeterWang512/CNNDetection) · [批量入口](https://github.com/PeterWang512/CNNDetection/blob/master/demo_dir.py) · [仓库许可证](https://github.com/PeterWang512/CNNDetection/blob/master/LICENSE.txt)
- **[2]** Ojha, U., Li, Y. & Lee, Y. J. *Towards Universal Fake Image Detectors That Generalize Across Generative Models*. CVPR 2023. CLIP 线性探测、作者权重、公开扩散切片与评估代码。 [论文](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html) · [官方 UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) · [评估脚本](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/main/validate.py) · [数据域配置](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/main/dataset_paths.py)
- **[3]** Zhu, M. et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. NeurIPS 2023 Datasets and Benchmarks. 提供跨生成器及降质评测和数据子集目录。 [论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f4d4a021f9051a6c18183b059117e8b5-Abstract-Datasets_and_Benchmarks.html) · [官方 GenImage](https://github.com/GenImage-Dataset/GenImage) · [数据许可证](https://github.com/GenImage-Dataset/GenImage/blob/main/License)
- **[4]** Grommelt, P., Weiss, L., Pfreundt, F.-J. & Keuper, J. *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets*. ECCV 2024 Workshops，论文集章节出版于 2025 年。支持排查 JPEG 历史与尺寸偏差。 [出版社页面](https://link.springer.com/chapter/10.1007/978-3-031-92089-9_6) · [作者预印本](https://arxiv.org/abs/2403.17608) · [官方 UnbiasedGenImage](https://github.com/gendetection/UnbiasedGenImage)
- **[5]** Guillaro, F. et al. *A Bias-Free Training Paradigm for More General AI-generated Image Detection*. CVPR 2025. 支持语义与格式偏差诊断和后续同内容配对研究。 [论文](https://openaccess.thecvf.com/content/CVPR2025/html/Guillaro_A_Bias-Free_Training_Paradigm_for_More_General_AI-generated_Image_Detection_CVPR_2025_paper.html) · [官方 B-Free](https://grip-unina.github.io/B-Free/)
- **[6]** Gushchin, A. et al. *NTIRE 2026 Challenge on Robust AI-Generated Image Detection in the Wild*. CVPR 2026 Workshops. 提供近年生成器与真实使用降质的评估参考。 [挑战报告](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/Gushchin_NTIRE_2026_Challenge_on_Robust_AI-Generated_Image_Detection_in_the_CVPRW_2026_paper.html) · [官方挑战项目与划分](https://github.com/msu-video-group/NTIRE-2026-DeepFake-Detection)
- **[7]** Li, Z. et al. *Is Artificial Intelligence Generated Image Detection a Solved Problem?* NeurIPS 2025 Datasets and Benchmarks. 提供 R3GAN、FLUX1-dev 等有标注的候选测试切片。 [论文](https://papers.neurips.cc/paper_files/paper/2025/hash/fb693c67f61e5321746ffce8b6fdd2d0-Abstract-Datasets_and_Benchmarks_Track.html) · [官方 AIGIBench](https://github.com/HorizonTEL/AIGIBench)
