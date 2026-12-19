# 项目交接与老师现场演示指南

**定稿报告**：[reports/AIGC伪造图像检测 实验报告_v3.docx](reports/AIGC伪造图像检测 实验报告_v3.docx)

---

## 一、给老师演示哪一块最合适？

**推荐只演示「ConvNeXt-Tiny 单图三权重对照」这一条链路**，原因很简单：

1. **和报告 100% 对应**：演示用的权重、预处理、阈值和结论与定稿报告完全一致。
2. **速度快、现场零等待**：GPU 上 3 个权重加载加 4 张图推理总共约 **6 秒**（单图前向仅 **5–10 ms**）。
3. **一眼看出全部实验发现**：同一张脚本直接对比三组权重——
   - **仅 ProGAN（阶段一）**：同域很准，但遇到现代生成图几乎全漏检；
   - **混合 30 域（阶段三）**：把现代生成图检出来了；
   - **留出 27 域（阶段四）**：没见过的 `imagen3` 再次漏检，直观证明模型仍依赖见过的生成器类型。

---

## 二、现场演示步骤（照着跑就行）

在项目根目录打开终端，激活 `torch_env` 后执行：

```powershell
# 1. 一键运行 4 张代表样本的三权重对照（推荐先跑这个）
python -m scripts.demo_predict

# 2. 如果老师现场给了一张图，直接传路径检测
python -m scripts.demo_predict --image "E:\path\to\photo.jpg"
```

> 若电脑没有可用 GPU，在命令末尾加上 `--device cpu` 即可。

### 边演示边讲：每一步在干什么？

| 演示步骤 | 终端输出/现象 | 一句话讲解口径 |
| --- | --- | --- |
| **1. 加载三套权重** | 加载 `progan_best.pt` / `all_best.pt` / 留出实验 `all_best.pt` | 三套权重网络结构完全相同（都是 `ConvNeXt-Tiny`），唯一区别是**训练数据范围不同**，每个权重里都自带验证集标定好的判定阈值。 |
| **2. 图像预处理** | `原图 W×H -> 居中裁剪缩放 224×224` | 读入图片、按 EXIF 修正方向、转 RGB，保持宽高比居中裁剪缩放到 `224×224`，再做 ImageNet 均值/方差归一化。 |
| **3. 看第 1 张（真实照片）** | 三个权重分数均为 `0.0000` → 全判「真实照片」 | 基础真图判别正常，没有乱报假。 |
| **4. 看第 2 张（ProGAN 生成图）** | 三个权重分数均为 `1.0000` → 全判「AI 生成图」 | 阶段一结论：只要训练集见过这类 GAN，检测几乎满分（同域准确率 99.95%）。 |
| **5. 看第 3 张（FLUX.1-dev 生成图）** | 仅 ProGAN：`0.0001`（**漏检**）；混合 30 域：`1.0000`（**检出**） | 阶段二与阶段三结论：单源模型遇到新生成器直接失效；补入多源混合数据后能检出。 |
| **6. 看第 4 张（imagen3 生成图）** | 混合 30 域（见过 imagen3）：`0.9406`（**检出**）；留出 27 域（**未见过** imagen3）：`0.0006`（**漏检**） | 阶段四结论：哪怕混合模型在已见域上表现不错，遇到真正没见过的新生成器家族，识别能力依然会明显下降。 |

**为什么 `score` 和 `threshold` 要分开看？**  
模型最后一层输出一个 logit，经过 `sigmoid` 得到 `0~1` 的概率分数 `score`。训练时在**验证集**上以“真图组误报率 ≤ 6%”为约束选出 `threshold` 并写进权重文件。测试和演示时直接比较 `score >= threshold`：大于等于则判为「AI 生成图」，否则判为「真实照片」。

---

## 三、老师要看代码，按这个顺序打开最清晰

不用从头翻整个仓库，只看这 **4 个核心文件** 就能讲清整个项目：

1. **[models/convnext_tiny/model.py](models/convnext_tiny/model.py)**（16 行）
   - 看点：从 torchvision 加载 ImageNet 预训练 `convnext_tiny`，只把末层 `classifier[2]` 改成单 logit 二分类输出。
2. **[scripts/demo_predict.py](scripts/demo_predict.py)**（约 90 行）
   - 看点：现场演示脚本。清晰展示了**读图 → 居中裁剪 224×224 → 归一化 → 前向推理 → sigmoid → 阈值比较**的完整推理链路。
3. **[models/cnn_training.py](models/cnn_training.py)**（约 200 行）
   - 看点：`ResNet-50` 和 `ConvNeXt-Tiny` 共用的训练与评估骨架（AdamW、CosineAnnealingLR、FP16 AMP、按验证 AP 选最佳轮次、真图组 FPR ≤ 6% 标定阈值）。
4. **[scripts/detection_data.py](scripts/detection_data.py)** & **[scripts/detection_images.py](scripts/detection_images.py)**
   - 看点：数据清单读取、防泄漏互斥检查（`sample_id` / `group_id` / `path` 跨集合零重叠）、以及缩放和 JPEG 重压缩增强。

---

## 四、整理后的项目文件结构说明

为保证原有脚本导入路径与历史产物链接不失效，目录保留原有位置，按**老师关心的优先级**归类如下：

```text
AIGC_picture/
├─ reports/                          # 【交付报告】
│  ├─ AIGC伪造图像检测 实验报告_v3.docx  # 最新定稿报告（含个人信息与 6 张高清图）
│  ├─ progan_cnn_stage1.md           # 表 1：ProGAN 同域对照
│  ├─ progan_cnn_stage2.md           # 表 2：跨 29 个现代生成域评估
│  ├─ progan_cnn_stage3.md           # 表 3：ConvNeXt-Tiny 混合数据训练
│  └─ progan_cnn_stage5_unseen.md    # 表 5：留出 3 个未见生成域验证
│
├─ models/                           # 【模型代码、权重与结果】
│  ├─ cnn_training.py                # ResNet-50 与 ConvNeXt-Tiny 共用训练/评估逻辑
│  ├─ convnext_tiny/                 # 主力模型（报告阶段一～四）
│  │  ├─ model.py / train.py / evaluate.py
│  │  ├─ weights/                    # progan-stage1-train / progan-stage3-train 权重
│  │  └─ results/                    # 各阶段 training.json / metrics.json / predictions.csv
│  ├─ resnet50/                      # 对照模型（报告阶段一、二）
│  └─ clip_local/                    # [历史保留] 未写入定稿报告，代码保留不删
│
├─ scripts/                          # 【演示与通用工具】
│  ├─ demo_predict.py                # 现场演示入口（一键跑 4 张代表图或自定义单图）
│  ├─ detection_data.py              # 清单读取与防泄漏检查
│  ├─ detection_images.py            # 居中裁剪与缩放/JPEG 增强
│  └─ detection_metrics.py           # 阈值标定与指标计算
│
├─ manifests/                        # 【正式数据划分（30 域）】
│  └─ train.csv / validation.csv / test.csv  # 22,080 / 2,762 / 2,761
│
├─ runs/                             # 【新实验与报告生成产物】
│  ├─ unseen-domain/                 # 阶段四留出实验清单、权重、日志与测试结果
│  └─ report-charts/                 # 6 张报告高清图及生成/排版脚本
│
├─ train/                            # 【本地原始图像数据集（只读）】
├─ HANDOFF.md                        # 本交接与演示指南
└─ README.md                         # 项目简介
```

---

## 五、常用命令速查

```powershell
# 现场演示（4 张代表图三权重对照）
python -m scripts.demo_predict

# 现场演示（指定任意单图）
python -m scripts.demo_predict --image "path/to/image.jpg"

# 复现阶段三混合模型在完整测试集（2,761 张）的评估
python -m models.convnext_tiny.evaluate --domain all --checkpoint models/convnext_tiny/weights/progan-stage3-train/all_best.pt --device cuda

# 复现阶段四留出实验在完整测试集（2,761 张）的评估
python -m models.convnext_tiny.evaluate --domain all --manifests runs/unseen-domain/manifests --checkpoint runs/unseen-domain/weights/train-results/all_best.pt --device cuda
```
