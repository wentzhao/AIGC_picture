# 项目交接

本文面向第一次接触本项目的人。目标是看懂项目做什么、准备运行所需文件，并用已验收权重完成单图检测。

## 项目做什么

项目判断一张静态图片更接近真实照片，还是整图 AI 生成图。它不处理局部编辑、换脸或图片内容是否符合事实。

当前交付模型冻结 OpenAI CLIP ViT-L/14，训练一个双尺度分类头，并加入局部高通残差分支。交付权重为根目录 `weights/model.pt`，其中保存的工作阈值为 `0.8639933466911316`。

在 330 张独立 OpenFake 原图上，模型的真实图误报率为 0.00%，生成图召回率为 85.45%，等权分域宏 AP 为 99.57%。这批结果的数据范围和限制见[第九轮实验报告](.ai_docs/experiments/aigc_detector_iteration_9.md)。

## 目录与外部依赖

```text
E:/2027/project/
  AIGC_picture/                  本项目
  AIGC_picture_experiments/      同级实验目录，不纳入 Git
```

本项目中的主要入口：

- `scripts/evaluate.py`：加载权重并执行单图或批量检测。
- `scripts/train.py`：按清单训练新的分类头。
- `scripts/prepare_data.py`：只读扫描图像并生成训练、验证清单。
- `weights/model.pt`：第九轮验收权重，约 15 KB，不含 CLIP 骨干。
- `train/progan_train/`：只读本地训练图像，不提交到 Git。
- `.ai_docs/experiments/`：各轮实验记录和指标来源。

推理还依赖同级实验目录中的三个本地文件或目录：

- `AIGC_picture_experiments/python-deps/`：实验补充依赖。
- `AIGC_picture_experiments/unifd-eval/`：UniversalFakeDetect 源码，用于加载 CLIP。
- `AIGC_picture_experiments/clip-cache/ViT-L-14.pt`：OpenAI CLIP ViT-L/14 骨干，932,768,134 字节。

加载代码会校验骨干 SHA256，期望值为 `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`。文件名或目录不同不会影响结果，但内容必须匹配。

## 准备环境

已验证的运行环境是 Windows 上的 Conda 环境 `torch_env`，使用 Python 3.10.20、PyTorch 2.5.1 和 torchvision 0.20.1。不要使用系统默认 Python 3.11 运行 PyTorch，本机曾出现 `c10.dll` 初始化失败。

在项目根目录打开 PowerShell，先确认环境：

```powershell
conda run --no-capture-output -n torch_env python -s -c "import torch, torchvision, PIL; print(torch.__version__, torchvision.__version__, PIL.__version__); print(torch.cuda.is_available())"
```

输出应包含 `2.5.1 0.20.1`。最后一行是 `True` 时可以使用 CUDA；是 `False` 时，把后续命令中的 `--device cuda` 改成 `--device cpu`。

如果同级目录还没有 `python-deps/`，在项目根目录执行：

```powershell
$exp = Join-Path (Resolve-Path ..).Path "AIGC_picture_experiments"
New-Item -ItemType Directory -Force -Path (Join-Path $exp "python-deps") | Out-Null
$env:PYTHONPATH = Join-Path $exp "python-deps"

conda run --no-capture-output -n torch_env python -s -m pip install --target $env:PYTHONPATH numpy==2.2.6 scikit-learn==1.7.2 scipy==1.15.3 tqdm==4.70.1 ftfy==6.3.1 regex==2026.9.29 joblib==1.6.0 threadpoolctl==3.8.0 colorama==0.4.6 wcwidth==0.9.6 cloudpickle==3.1.3
```

CLIP 骨干可按 OpenAI 发布地址获取，并保存为实验目录中的 `clip-cache/ViT-L-14.pt`。[OpenAI CLIP 权重来源](https://github.com/openai/CLIP/blob/main/clip/clip.py)

## 运行单图检测

把下面的图片路径换成自己的 JPG、PNG 或 WebP 文件。命令从项目根目录运行。

```powershell
$exp = Join-Path (Resolve-Path ..).Path "AIGC_picture_experiments"
$env:PYTHONPATH = Join-Path $exp "python-deps"

conda run --no-capture-output -n torch_env python -B -s scripts/evaluate.py `
  --image "E:/path/my photo.jpg" `
  --checkpoint weights/model.pt `
  --clip-source "$exp/unifd-eval" `
  --backbone "$exp/clip-cache/ViT-L-14.pt" `
  --device cuda
```

正常输出是一行 JSON。三个关键字段是：

- `prediction`：`0` 倾向真实照片，`1` 倾向整图 AI 生成。
- `score`：未经概率校准的生成图分数，只用于排序和与阈值比较。
- `threshold`：权重中的工作阈值，当前应为 `0.8639933466911316`。

分数达到阈值时返回 `1`，否则返回 `0`。首次运行需要加载约 933 MB 的 CLIP 骨干，十几秒属于正常范围。

2026 年 12 月 9 日已用项目内权重在 CPU 上重载一张带空格路径的照片，输出 `prediction=0`、`status=ok`。该检查只证明入口和权重可用，不替代第九轮的 330 张原图验收。

## 批量评分

批量输入是 CSV 清单。每行至少包含：

```text
sample_id,path,label,category,source,domain,group_id,split
```

`path` 相对于 `--data-root`。`label` 为 `0` 表示真实照片，`1` 表示生成图。`group_id` 用来把同一来源图及其已知派生物放在同一组。

```powershell
conda run --no-capture-output -n torch_env python -B -s scripts/evaluate.py `
  --manifest "$exp/example-manifests/test.csv" `
  --data-root (Resolve-Path ..).Path `
  --checkpoint weights/model.pt `
  --clip-source "$exp/unifd-eval" `
  --backbone "$exp/clip-cache/ViT-L-14.pt" `
  --device cuda `
  --batch-size 4 `
  --output-dir "$exp/new-evaluation"
```

复跑正式批量指标时使用 CUDA 批大小 4。更换设备或批大小可能使临界样本的浮点分数发生变化。

## 训练边界

日常使用不需要重新训练。`train/progan_train/` 是只读输入，训练和评估产物应写到同级实验目录，不要写回 `train/`。

新训练需要已经核实的 `train.csv`、`validation.csv` 和 `development.csv`。第九轮使用的结构由以下参数表示：

```powershell
--architecture clip-local --image-view native-and-fit224 --augment --steps 630 --head-batch-size 64 --seed 17
```

更换 CLIP 骨干、预处理或模型结构后，必须重新训练分类头并重新选择阈值，不能只替换 `weights/model.pt`。

## 结果边界

第九轮结论限于已测的 OpenFake 原图抽样。部分终测生成器在训练中出现过，因此它衡量的是独立来源组上的同域泛化，不是完全未知生成器的零样本能力。

同一批图经过 224 × 224、Q90 JPEG 转码后，排序指标仍高于对照基线，但沿用原图阈值时召回率降到 23.03%。不要把原图工作点直接解释为压缩、缩放或截图场景的检出率。

## 继续查阅

- [README](README.md) 是整理后的项目使用入口。
- [第九轮实验报告](.ai_docs/experiments/aigc_detector_iteration_9.md) 记录验收数据、阈值和对照结果。
- [项目概览](.ai_docs/rules/project_overview.md) 记录当前代码职责和数据边界。
- [首轮公开复跑](.ai_docs/experiments/aigc_image_detection.md) 记录作者代码、依赖安装和原始复跑命令。
