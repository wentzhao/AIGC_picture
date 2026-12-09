# AIGC 生成图像检测首轮复跑

2026 年 12 月 5 日，本轮在 Windows 上用作者预训练权重执行 CNNDetection 官方示例和公开 GLIDE 子集对照。[实施计划](../plan/current/aigc_image_detection.md)

## 官方示例

CNNDetection 在 CPU 上成功加载作者权重。`examples/real.png` 的生成图得分显示为 **0.00%**，`examples/fake.png` 为 **99.86%**。复跑真图命令在原脚本显示精度内一致。`examples/realfakedir` 包含这两张图的副本，批量脚本计数为 1 真、1 假、0 失败，AP 为 **100.00%**。这两张示例验证了输入、模型加载、推理和 AP 输出。

## 公开 GLIDE 子集

```text
模型                   设备   真图  生成图  失败  首次 AP  复跑 AP
CNNDetection           CPU      50      50     0   74.97%   74.97%
UniversalFakeDetect    CUDA     50      50     0   96.11%   96.11%
```

两套模型在相同权重、设备、依赖和样本下各跑两次，计数均精确相等，AP 在各自输出精度内一致。CNNDetection 的 AP 输出精度为 0.01 个百分点。UniFD 两次均记录 `96.1112969425%`，100 张的评估循环分别用时 13.478 秒和 13.149 秒，峰值已分配显存均为 1,698.0 MiB。此前 CUDA 短批每批 1 张，共 2 张，首批用时 1.627 秒，峰值已分配显存为 1,698.0 MiB。运行时间从数据循环开始计，包含读取和推理。

评估使用 50 张 LAION 真图和 50 张 GLIDE 生成图。UniFD 作者配置将 `laion/0_real` 与 `glide_100_27/1_fake` 配对。官方发布包的中央目录记录各类 1,000 张。本次按 ZIP 内相对路径排序，每类选取前 50 张，直接按 ZIP 成员读取并经 Pillow 全量解码。两套入口的实际读取 ID 和标签均与清单一致，标签 `1` 指生成图。[100 张样本清单](aigc_image_detection_samples.csv) · [官方数据下载说明](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/README.md#data) · [作者评估配置](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/dataset_paths.py)

CNNDetection 将图像转 RGB，保留原始尺寸并按 ImageNet 均值和标准差归一化。UniFD 将图像转 RGB，中心裁剪至 224×224，再按 CLIP 均值和标准差归一化。两个作者入口均用 sigmoid 分数计算生成图作为正类的 AP。AP 适用于该固定公开子集，UniFD 论文的对应扩散结果使用更大的随机样本。[CNNDetection 批量脚本](https://github.com/PeterWang512/CNNDetection/blob/ea0b5622365e3a9cd31d1b54b6b5971131a839ab/demo_dir.py) · [UniFD 评估脚本](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/validate.py) · [UniFD 论文](https://arxiv.org/html/2302.10174)

### 后续数据划分

清单中 `archive_path` 是作者 ZIP 内路径，`sample_id` 是评估目录内的相对路径。`group_id` 用发布包内两类共有的文件名主干标记候选配对。作者论文说明 GLIDE 的输入来自配套 LAION 图像的文本描述。原图 URL、LAION 原始 ID 和跨数据集同源关系尚待核实。后续开发或诊断可以复用此清单。独立终测需用已核实的原图或描述标识检查重叠，再把同源派生图归入同一组。[UniFD 论文实验设置](https://arxiv.org/html/2302.10174) · [LAION-400M 发布说明](https://laion.ai/blog/laion-400-open-dataset/)

## 实验环境与输入

- CNNDetection 修订 `ea0b5622365e3a9cd31d1b54b6b5971131a839ab`。作者下载脚本指向 `weights/blur_jpg_prob0.5.pth`，本机从同一文件标识的 Dropbox CDN 按 34 段下载，共 282,442,597 字节，验证了各段范围和完整文件的模型加载。直连超时且经代理请求完整文件时中断，分段脚本保存在实验目录 `download_cnn_weight.py`。作者仓库采用 CC BY-NC-SA 4.0，下载脚本未另列该权重的许可。[源码 ZIP](https://codeload.github.com/PeterWang512/CNNDetection/zip/ea0b5622365e3a9cd31d1b54b6b5971131a839ab) · [权重下载脚本](https://github.com/PeterWang512/CNNDetection/blob/ea0b5622365e3a9cd31d1b54b6b5971131a839ab/weights/download_weights.sh) · [代码许可证](https://github.com/PeterWang512/CNNDetection/blob/ea0b5622365e3a9cd31d1b54b6b5971131a839ab/LICENSE.txt)
- UniversalFakeDetect 修订 `030495aea3300a8b54c0ec37ec7fe1dd7e63c619`。分类头 `pretrained_weights/fc_weights.pth` 随作者源码 ZIP 提供，共 4,083 字节。骨干使用作者代码指向的 OpenAI CLIP ViT-L/14，共 932,768,134 字节，加载时通过作者内置校验。UniFD 仓库 MIT 许可的正文涵盖软件和随附文档，发布说明未为分类头或扩散 ZIP 另列授权文本。LAION 样本图片依各自许可处理，本轮在本地使用图像。[源码 ZIP](https://codeload.github.com/WisconsinAIVision/UniversalFakeDetect/zip/030495aea3300a8b54c0ec37ec7fe1dd7e63c619) · [UniFD 代码许可证](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/LICENSE) · [CLIP 权重来源](https://github.com/WisconsinAIVision/UniversalFakeDetect/blob/030495aea3300a8b54c0ec37ec7fe1dd7e63c619/models/clip/clip.py#L38) · [LAION-400M 发布说明](https://laion.ai/blog/laion-400-open-dataset/)
- Windows 内核版本 10.0.26300，CPU 为 i7-12700H，GPU 为 RTX 3060 Laptop 6 GiB，驱动 591.74。`torch_env` 实际使用 Python 3.10.20、PyTorch 2.5.1（CUDA 11.8）、torchvision 0.20.1、Pillow 11.1.0、packaging 26.0。补充依赖安装到实验目录 `python-deps/`，版本见下方命令及 `logs/environment.log`。该目录经 `PYTHONPATH` 为实验提供依赖，Conda 环境本身未写入这些包。

## 在同一工作区复跑

项目根目录与 `AIGC_picture_experiments/` 同级。实验目录保存作者源码 ZIP、源码目录、权重、已解码核查的评估目录、安装的补充依赖、适配补丁和原始日志。项目目录保存本文及输入清单。

从项目根目录打开 PowerShell 并设置环境。若实验目录缺少 `python-deps/`，先在已有的 `torch_env` 基础上执行命令末尾的依赖安装。

```powershell
$project = (Get-Location).Path
$experiment = (Resolve-Path '../AIGC_picture_experiments').Path
$cnn = Join-Path $experiment 'CNNDetection-ea0b5622365e3a9cd31d1b54b6b5971131a839ab'
$unifd = Join-Path $experiment 'unifd-eval'
$env:PYTHONPATH = Join-Path $experiment 'python-deps'
$env:UNIFD_CLIP_CACHE = Join-Path $experiment 'clip-cache'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
if (!(Test-Path $env:PYTHONPATH)) {
    conda run --no-capture-output -n torch_env python -s -m pip install --target $env:PYTHONPATH numpy==2.2.6 scikit-learn==1.7.2 scipy==1.15.3 tqdm==4.70.1 ftfy==6.3.1 regex==2026.9.29 joblib==1.6.0 threadpoolctl==3.8.0 colorama==0.4.6 wcwidth==0.9.6 cloudpickle==3.1.3
}
```

若需从作者 ZIP 重建评估目录，将各行 `archive_path` 的内容按原字节写入 `glide_100_27_eval/<sample_id>`。从作者链接得到完整 ZIP 后，可在实验目录执行以下命令。脚本在读完清单所列成员后发布目录，已有目录会保留。

```powershell
Push-Location $experiment
@'
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

root = Path('glide_100_27_eval').resolve()
manifest = Path(sys.argv[1])
if root.exists():
    raise FileExistsError(root)
with TemporaryDirectory(dir=root.parent) as directory:
    staging = Path(directory).resolve() / root.name
    with manifest.open(encoding='utf-8-sig', newline='') as rows, ZipFile('diffusion.zip') as archive:
        for row in csv.DictReader(rows):
            target = (staging / row['sample_id']).resolve()
            if not target.is_relative_to(staging):
                raise ValueError(row['sample_id'])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as output:
                output.write(archive.read(row['archive_path']))
    staging.rename(root)
'@ | conda run --no-capture-output -n torch_env python -s - "$project/.ai_docs/experiments/aigc_image_detection_samples.csv"
Pop-Location
```

如果完整 ZIP 下载中断，可在实验目录对同一发布包执行分段恢复。脚本先请求 ZIP 尾部的 `bytes=915882723-917979874` 读取中央目录，再按现有清单获取成员，校验 ZIP CRC 并解码图像。全部成功后才生成 `glide_100_27_eval/`。已有评估目录会保留，提取失败后可直接重试。[官方扩散数据](https://drive.google.com/file/d/1FXlGIRh_Ud3cScMgSVDbEWmPDmjcrm1t/view?usp=drive_link)

```powershell
Push-Location $experiment
conda run --no-capture-output -n torch_env python -s prepare_glide_ranges.py "$project/.ai_docs/experiments/aigc_image_detection_samples.csv"
Pop-Location
```

在作者 CNNDetection 目录执行原脚本。`-b 1` 保留每张图的原尺寸，`-j 0` 使用单进程读取。最后一条与 UniFD 使用同一份评估目录。

```powershell
Push-Location $cnn
conda run --no-capture-output -n torch_env python -s demo.py --use_cpu -f examples/real.png -m weights/blur_jpg_prob0.5.pth
conda run --no-capture-output -n torch_env python -s demo.py --use_cpu -f examples/fake.png -m weights/blur_jpg_prob0.5.pth
conda run --no-capture-output -n torch_env python -s demo_dir.py --use_cpu -j 0 -b 1 -d examples/realfakedir -m weights/blur_jpg_prob0.5.pth
conda run --no-capture-output -n torch_env python -s demo_dir.py --use_cpu -j 0 -b 1 -d ../glide_100_27_eval -m weights/blur_jpg_prob0.5.pth
Pop-Location
```

UniFD 适配在 `unifd-eval/` 副本中，完整差异保存在实验目录的 `unifd-windows.patch`。需要重建副本时，复制已解包的作者源码目录为 `unifd-eval/`，再在该目录执行 `git apply ../unifd-windows.patch`。补丁为作者脚本设置唯一 `key=glide_100_27` 数据条目、0 个加载工作进程、设备选项、本地 CLIP 缓存和运行统计。独立评估显式向 `validate()` 传入设备，沿用原有调用方式时默认使用 CUDA。`pkg_resources` 的版本解析改用 `packaging.version`。每次用新结果目录，已存在的目录会使脚本停止。模型、预处理和 AP 计算沿用作者路径。[OpenAI CLIP 当前版本解析方式](https://github.com/openai/CLIP/blob/main/clip/clip.py)

```powershell
Push-Location $experiment
$sampleCount = 50
conda run --no-capture-output -n torch_env python -s verify_glide_inputs.py ./glide_100_27_eval "$project/.ai_docs/experiments/aigc_image_detection_samples.csv" ./unifd-eval $sampleCount
$inputCheck = $LASTEXITCODE
Pop-Location
if ($inputCheck -ne 0) { throw '样本清单核对失败' }
Push-Location $unifd
$result = '../runs/unifd-glide-cuda-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
conda run --no-capture-output -n torch_env python -u -s validate.py --arch='CLIP:ViT-L/14' --ckpt=pretrained_weights/fc_weights.pth --device=cuda --max_sample=$sampleCount --batch_size=1 --result_folder=$result
Pop-Location
```

原始输出保存在实验目录 `logs/`。`cnn-demo-*.log` 对应官方示例和真图复跑，`glide-inputs*.log` 记录输入比对，`cnn-glide-cpu*.log` 与 `unifd-glide-cuda*.log` 覆盖对照和复跑。UniFD 的原始 AP 输出也保存在 `runs/unifd-glide-cuda/ap.txt` 和 `runs/unifd-glide-cuda-repeat/ap.txt`。同一入口用 `--device=cpu --max_sample=1 --batch_size=1` 验证了两张图的 CPU 推理，证据见 `unifd-smoke-cpu.log`。

## 验证边界

结构评审修复后，分段恢复从官方 ZIP 重新取得全部 100 张图，逐张与原评估文件比对字节一致。已有评估目录会保留，CSV 字节未变。另用测试 ZIP 验证成员缺失、解码失败和用同一清单重新执行。UniFD 用合成小批验证原有调用方式和显式 CPU 入口，并用作者权重在 CUDA 上重跑公开切片，仍为 50 张真图、50 张生成图，AP 为 `96.1112969425%`。验证日志位于实验目录的 `logs/glide-ranges-*.log`、`logs/unifd-validate-compatibility.log` 和 `logs/unifd-glide-cuda-interface.log`。

后续严格重现论文结果须先指定论文表、实验条件及可取得的原始样本。`train/progan_train/` 的来源、许可与独立性核实后，可根据研究问题安排本地训练。本轮仅运行预训练权重推理和评估。
