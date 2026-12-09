# AIGC 伪造图像检测

检测真实照片与整图 AI 生成图像。当前模型冻结 OpenAI CLIP ViT-L/14，训练双尺度分类头和局部高通残差分支。

[GitHub 仓库](https://github.com/wentzhao/AIGC_picture) · [项目交接](HANDOFF.md) · [第九轮实验](.ai_docs/experiments/aigc_detector_iteration_9.md)

## 验收结果

`weights/model.pt` 是第九轮验收权重，保存的工作阈值为 `0.8639933466911316`。在 330 张独立 OpenFake 原图上：

| 指标 | 结果 |
| --- | ---: |
| 真实图误报率 | 0.00%（0/165） |
| 生成图召回率 | 85.45%（141/165） |
| 等权分域宏 AP | 99.57% |

结论限于该抽样和原图条件。统一转码后的结果、各生成器成绩及数据限制见[第九轮实验报告](.ai_docs/experiments/aigc_detector_iteration_9.md)。

## 单图检测

在项目根目录打开 PowerShell，将图片路径换成自己的文件：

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

- `prediction`：`0` 倾向真实照片，`1` 倾向整图 AI 生成。
- `score`：未经概率校准的生成图分数，达到阈值时判为 `1`。
- `threshold`：权重保存的工作阈值。

没有 CUDA 时使用 `--device cpu`。首次运行需要加载约 933 MB 的 CLIP 骨干。环境、依赖和常见问题见[项目交接](HANDOFF.md)。[OpenAI CLIP 权重来源](https://github.com/openai/CLIP/blob/main/clip/clip.py)

## 项目结构

```text
AIGC_picture/
├─ scripts/
│  ├─ evaluate.py          单图与批量检测
│  ├─ train.py             分类头训练
│  └─ prepare_data.py      只读数据扫描与清单划分
├─ weights/
│  └─ model.pt             第九轮验收分类头
├─ .ai_docs/experiments/   各轮实验记录
└─ train/progan_train/     只读本地训练图像，不纳入 Git
```

`weights/model.pt` 不包含 CLIP 骨干。运行时从同级目录读取：

- `AIGC_picture_experiments/python-deps/`
- `AIGC_picture_experiments/unifd-eval/`
- `AIGC_picture_experiments/clip-cache/ViT-L-14.pt`

## 数据约定

清单列为：

```text
sample_id,path,label,category,source,domain,group_id,split
```

- `path` 相对于同一个 `--data-root`。
- `label` 中 `0` 是真实照片，`1` 是生成图。
- `group_id` 标识同一来源图及其已知派生物，划分时不能拆开。

`train/` 是只读输入。新清单、训练输出和评估结果写到同级实验目录。

```powershell
$dataRoot = (Resolve-Path ..).Path
$exp = Join-Path $dataRoot "AIGC_picture_experiments"
$env:PYTHONPATH = Join-Path $exp "python-deps"
$manifests = Join-Path $exp "example-manifests"

conda run --no-capture-output -n torch_env python -B -s scripts/prepare_data.py `
  --input-dir train/progan_train `
  --data-root $dataRoot `
  --output-dir $manifests `
  --source local-progan-candidate `
  --domain progan `
  --seed 0
```

该命令扫描图像、移除解码后完全相同的副本，并生成 `train.csv` 与 `validation.csv`。已核实的同源关系使用 `path,group_id` 两列的 CSV，通过 `--group-map` 传入。

## 训练与批量评估

以下示例使用已经核实的清单。正式批量评分沿用 CUDA 批大小 4；更换设备或批大小可能改变临界样本的浮点分数。

```powershell
$clipSource = Join-Path $exp "unifd-eval"
$backbone = Join-Path $exp "clip-cache/ViT-L-14.pt"
$run = Join-Path $exp "example-run"

conda run --no-capture-output -n torch_env python -B -s scripts/train.py `
  --train "$manifests/train.csv" `
  --validation "$manifests/validation.csv" `
  --development "$manifests/development.csv" `
  --data-root $dataRoot `
  --clip-source $clipSource `
  --backbone $backbone `
  --device cuda `
  --batch-size 8 `
  --run-dir $run
```

第九轮结构使用：

```powershell
--architecture clip-local --image-view native-and-fit224 --augment --steps 630 --head-batch-size 64 --seed 17
```

批量评估：

```powershell
conda run --no-capture-output -n torch_env python -B -s scripts/evaluate.py `
  --manifest "$manifests/test.csv" `
  --data-root $dataRoot `
  --checkpoint weights/model.pt `
  --clip-source $clipSource `
  --backbone $backbone `
  --device cuda `
  --batch-size 4 `
  --output-dir "$exp/example-test"
```

常用评估选项：

- `--method unifd`：使用 UniversalFakeDetect 对照。
- `--method cnn-detection`：使用 CNNDetection 对照，并提供作者源码与权重。
- `--diagnostic-size 224 --diagnostic-jpeg-quality 90`：执行统一裁切、缩放和 JPEG 转码诊断。
- `--calibrate-fpr-limit 0.1`：在开发清单上选择工作阈值。
- `--compare-predictions`：按同源组比较多份逐图结果。

更换 CLIP 骨干、预处理或模型结构后，需要重新训练分类头并重新选择阈值。

## 实验记录

- [第九轮实验](.ai_docs/experiments/aigc_detector_iteration_9.md)：当前验收结果与适用范围。
- [模型研发与交付](.ai_docs/experiments/aigc_detector_delivery.md)：数据补充、消融和终测协议。
- [课程实验记录](.ai_docs/experiments/aigc_detection_project.md)：早期训练与两域终测。
- [首轮公开复跑](.ai_docs/experiments/aigc_image_detection.md)：作者模型、环境和复跑命令。
- [项目概览](.ai_docs/rules/project_overview.md)：代码职责与数据边界。
