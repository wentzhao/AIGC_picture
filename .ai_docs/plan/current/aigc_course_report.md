# AIGC伪造图像检测课设报告实施计划（第九轮历史版）

> 当前混合模型请使用[报告编写计划](aigc_report_writing.md)。下文仅记录第九轮的报告生成与排版流程，其中的权重、终测样本和对照结果不适用于当前报告。

## 概述

- **Feature Description**：基于「计算机视觉」课程 Word 模板与 `project-detection/delivery/` 现有交付产线，面向第九轮最终交付模型（`standalone` 独立分类头）构建独立的实验报告自动化生成与排版验证流程，产出《AIGC 图像真伪检测 实验报告（第九轮）.docx》及配套高清图表。
- **User Benefits**：
  - 以因果链条串起“任务定义与基线局限 → 双尺度与局部高通残差原理 → 第八轮难域补数 → 第九轮候选选型 → 330 张原图终测与 4 项开源基线配对对比 → 错例分析、输入限制与单图复现演示”，确保论证严谨可溯源。
  - 将第九轮报告脚本、图表目录与 QA 渲染目录完全独立，避免覆盖第一轮旧版 `AIGC 图像真伪检测 实验报告.docx`。
  - 所有指标、表格、插图、漏检样本与单图演示日志均由脚本直接从第九轮实验产物提取与复算，消除手工抄录误差。
- **Project Alignment**：对齐 [第九轮实验记录](../../experiments/aigc_detector_iteration_9.md)、[课程实施计划](aigc_detection_project.md) 及 [课程模板版式记录](../../../../AIGC_picture_experiments/project-detection/delivery/artifact.md)。
- **计划分支名称**：`docs/aigc_course_report`（仅作实施记录，不主动切换或提交分支）。

## 需求分析

### Functional Requirements

1. **模板兼容与六节完整排版**：以本机 `C:/Users/19642/Downloads/实验报告(模板).docx`（A4 纵向、3.175 cm 左右边距、7 页基础结构）为底本，保留封面校名图像与课程名、宋体正文（11 pt，1.35 倍行距）与 12 pt 加粗章节标题，完整填写「1. 实验介绍」「2. 方法原理」「3. 实验与结果」「4. 实验总结」「5. 小组分工」「6. 参考文献」六个一级章节。
2. **因果链条正文组织**：正文必须严密衔接以下逻辑：
   - 任务定义与第一轮基线（单尺度冻结 CLIP 线性头）在跨生成器与新模型上的泛化局限；
   - 方法原理（双尺度 `native-and-fit224` + `48×48` 局部高通残差分支 + 冻结 CLIP ViT-L/14）及第二轮同条件消融依据；
   - 第八轮原图终测难域暴露（仅检出 89/165 = 53.94%，其中 FLUX.2-Klein-9B 10/55、GPT-Image-1.5 33/55）与第九轮定向补数（新增 OpenFake 230 对，缩减 SD 1.4）；
   - 第九轮三候选开发选型（4,078 张开发图，说明为何弃用宏 AP 更高但 OpenFake 子集召回不达标的融合模型，选择唯一通过两级门限的独立分类头 `standalone`）；
   - 330 张 OpenFake 独立原图终测（项目总体/分域表现 + 与 Community Forensics 384、AIDE、CNNDetection、UniFD 4 项开源基线的配对对比与 95% 区间）；
   - 错例分析（3 个代表性漏检样本）、`224×224 JPEG Q90` 输入限制（召回降至 23.03%）与本地单图复现演示。
3. **数据与图表自动化生成**：在 `project-detection/delivery/` 新增第九轮专用脚本（`make_round9_report.py`（含 `--facts-only` 事实编译模式）、`make_round9_charts.py`、`render_round9_report.ps1`），自动生成 5 张高清 PNG 插图与 4 组结构化 Word 表格，输出至独立文件 `AIGC 图像真伪检测 实验报告（第九轮）.docx`、`figures_round9/` 与 `qa-round9/`。
4. **锚定样本与待填信息管理**：在报告与计划中明确锚定 `project-working.csv` 中筛选的 3 个漏检样本及 `single-image.log` 中的一真一假演示输出；显式列出封面与第五节小组分工的待填字段以及示例图展示许可核对项。

### Non-Functional Requirements

- **防覆盖隔离**：严禁修改或覆盖第一轮旧版 `AIGC 图像真伪检测 实验报告.docx`、`qa-final/`、`facts.json` 与 `检测对照结果.png`。
- **字体与排版质量**：所有插图使用 `matplotlib` `Agg` 后端、300 DPI、`Microsoft YaHei` 字体与 `layout="constrained"`，无中文乱码、坐标轴裁切或图例遮挡；Word 表格启用表头跨页重复（`w:tblHeader`）与行防拆分（`w:cantSplit`）。
- **可追溯与一致口径**：正文、图表与图注中的分母（如 165、55、330、4,078）、阈值（`0.863993` / `0.8639933466911316`）与舍入规则（百分比保留两位小数）保持一致，全部可由实验 JSON/CSV 复算。

### Edge Cases

- **Python 解释器环境差异**：实测当前环境 `D:\APP\Anaconda3\python.exe`（Python 3.11）已安装 `python-docx 1.2.0`，但 `delivery/plot-deps/` 内为 `cp312` 编译包且不兼容 3.11；而 `D:\APP\Anaconda3\envs\torch_env\python.exe` 已安装 `matplotlib 3.10.8`、`numpy 2.0.1`、`PIL 11.1.0`（无 `python-docx`）。因此**绘图脚本必须在 `torch_env` 中执行，Word 组装脚本在 base `python` 中执行**（或由 `render_round9_report.ps1` 顺序调度）。
- **示例图展示许可未确认**：若答辩/报告交付前尚未确认 DOCCI 真图或 OpenFake 生成图在公开报告中的直接配图许可，图 5（典型漏检与单图演示拼图）应采用“带样本 ID、分数与判定框的脱敏缩略图”或预留“仅限课程内部评审展示”图注，避免越权外发原图。
- **路径基准不统一**：`project-working.csv` 的 `path` 列相对 `E:\2027\project`，而 `single-image.log` 为绝对路径。脚本必须显式定义 `PROJECT_ROOT = Path(__file__).resolve().parents[3]`（即 `E:\2027\project`），相对路径统一拼接 `PROJECT_ROOT`，绝对路径先校验存在性并执行 `assert path.is_file()`，杜绝静默缺图。
- **方法名称与排序错位风险**：`paired-comparison.json` 中 `methods[i]` 无 `name`/`label` 字段且顺序非按宏 AP 降序。事实编译阶段须依据 `path`（或 `method`）显式映射标准名称，并按 `macro_ap` 降序重排后再输出给图 3 与表 3。
- **Word COM 自动化渲染锁定与旧页残留**：`render_round9_report.ps1` 渲染前须清理 `qa-round9/doc-*.png` 防止旧页残留，支持环境变量（`ROUND9_BASE_PYTHON`、`ROUND9_TORCH_PYTHON`）与默认 Conda 路径双探测，并在调用 Microsoft Word COM 前检测目标 `.docx` 文件锁、在 `finally` 中安全关闭文档与进程。

### Dependencies

- 依赖库：`python-docx 1.2.0`（base `python`）、`matplotlib 3.10.8` / `numpy 2.0.1` / `Pillow 11.1.0`（`torch_env`）、`pdftoppm 26.11.0`、Microsoft Word COM、`C:/Windows/Fonts/msyh.ttc`。
- 数据源：`detector-next/round-nine-trained/run.json`、`training.json`、`round-nine-candidates/development-comparison.json`、`round-nine-evaluation/selection.json`、`round-nine-evaluation/original/paired-comparison.json`、`project-working.csv`、`round-nine-holdout/terminal-provenance.csv`、`round-nine-delivery/single-image.log`。

## 技术设计

### Architecture Overview（因果链条与文档结构）

报告严格遵循课程模板的六节架构，正文设计按照以下因果闭环展开：

1. **1. 实验介绍（任务定义与第一轮基线局限）**：定义整图二分类任务（真实照片 `0`，完整 AI 生成图 `1`）。指出第一轮仅采用单尺度中心裁切 + 冻结 CLIP ViT-L/14 线性头，在面对高分辨率原图与新近生成器时容易丢失高频局部伪造纹理，引出结构升级动机。
2. **2. 方法原理（双尺度 + 局部高通残差 + 冻结 CLIP）**：
   - 双视图输入：保留原始分辨率视图（`native`）与按宽高比缩放裁切至 `224×224` 视图（`fit224`），分别经中心裁切与 CLIP 均值方差归一化后送入冻结的 `CLIP ViT-L/14`，提取并拼接为 **1,536 维**全局语义特征。
   - 局部高通残差分支：在每种视图的 `[0.25, 0.25]`、`[0.75, 0.25]`、`[0.25, 0.75]`、`[0.75, 0.75]` 四个相对中心各裁切 `48×48` 图块（共 8 块），计算 `4 × (RGB - AvgPool_3x3(RGB))` 高通残差，经两层轻量卷积（`3→8→16`, `k=3, s=2, p=1`）与全局平均池化及跨块均值得到 **16 维**局部伪造纹理特征。
   - 分类判定：拼接为 **1,552 维**特征送入 `Linear(1552, 1)`，经 Sigmoid 输出伪造概率，并与开发集确定的固定工作阈值 `0.863993` 比较得出 `0/1` 判定。
3. **3. 实验与结果（演化依据 → 补数 → 选型 → 原图终测与基线配对对比 → 错例与演示）**：
   - **训练与数据划分（表 1）**：交代训练 3,598 张（1,799 真 / 1,799 假，含新增 OpenFake 230 对并缩减 SD 1.4）、同源验证 320 张（ProGAN）、开发集 4,078 张、独立原图终测 330 张（DOCCI 真图与 FLUX.2-Klein-9B、GPT-Image-1.5、Midjourney-7 生成图各 55 张/域）。优化 630 步，`fpr_limit=0.06`，在 RTX 3060 Laptop GPU 上特征提取与分类头训练可高效完成。**明确界定终测独立性**：由于第九轮训练集已补入 FLUX.2-Klein-9B 与 GPT-Image-1.5 同域样本，此处的“独立原图终测”指样本、来源组与 Parquet 行组严格隔离下的**同域跨组泛化**，而非未知生成器零样本外推。
   - **模型改动与第八轮补数依据（表 2 上段）**：引用第二轮同清单（844 张开发图、7.5% FPR 预算）消融——双尺度使生成图召回从 67.54%（285/422）提升至 80.57%（340/422），召回差 +13.03 pp（95% CI: +9.60 至 +16.48 pp），误报同为 7.35%（31/422）；早期局部残差分支消融（230 组）使开发宏 AP +0.38 pp（95% CI: −0.20 至 +1.05 pp，区间含零）。随后交代第八轮原图终测暴露难域（仅检出 89/165 = 53.94%，FLUX.2-Klein-9B 10/55、GPT-Image-1.5 33/55，阈值扫描误报 ≤10% 时最高召回仅 62.42%），由此在第九轮定向补入 FLUX.2-Klein-9B（180 对）与 GPT-Image-1.5（50 对）。
   - **第九轮三候选开发选型（表 2 下半 + 图 2）**：在 4,078 张开发图上按 6% 真图组误报预算标定阈值，对比 `standalone`（独立分类头）、`new-fusion`（新分类头与 Community Forensics 384 等权融合）与 `previous-fusion`（第八轮融合重标定）。选型要求全开发集召回 ≥70% 且 OpenFake 开发子集误报 ≤10%、召回 ≥70%。虽然 `new-fusion` 全开发宏 AP 达 96.08%，但 OpenFake 子集召回仅 60.00%（99/165，FLUX.2-Klein-9B 仅 14/55 = 25.45%）；`standalone` 全开发宏 AP 92.04%、召回 71.60%，且 OpenFake 子集误报 0/165（0.00%）、召回 136/165（82.42%），成为唯一通过两级要求的候选，最终锁定权重与阈值 `0.863993`。
   - **独立原图终测与 4 项基线配对对比（表 3 + 图 3 + 图 4）**：在 330 张原图上，项目模型实现 **宏 AP 99.57%**（95% CI: 99.02%–99.94%）、**真图误报 0/165（0.00%）**、**生成图召回 141/165（85.45%）**、**准确率 92.73%**；分域检出为 FLUX.2-Klein-9B 44/55（80.00%，AP 99.64%）、GPT-Image-1.5 48/55（87.27%，AP 99.97%）、Midjourney-7 49/55（89.09%，AP 99.11%）。与 4 项开源基线配对比较，项目模型宏 AP 分别领先 Community Forensics 384（79.64%）**+19.93 pp**、AIDE（78.03%）**+21.54 pp**、CNNDetection（51.27%）**+48.30 pp**、UniFD（44.21%）**+55.36 pp**，召回分别领先 **+49.70 pp 至 +73.94 pp**。
   - **错例分析与单图复现演示（表 4 + 图 5）**：锚定 3 个代表性漏检样本与 `single-image.log` 的一真一假演示，说明排序分与固定工作阈值在本地推理中的判别机制。
4. **4. 实验总结**：总结第九轮模型的原图检测优势与适用边界：真图全部来自 DOCCI，部分生成器域存在标签与编码格式/分辨率关联，且三项终测生成器均有同域其他样本参与开发/补数；明确指出 **`224×224 JPEG Q90` 降质输入条件**下，模型宏 AP 仍达 **92.27%**（领先最强基线 Community Forensics 384 的 60.71% 达 +31.56 pp，95% CI: +23.53 至 +37.42 pp），误报仅 1/165（0.61%），但沿用原图高阈值 `0.863993` 时召回降至 **23.03%**（38/165）。这表明**排序分离度依然有效，退化主要源自裁切、缩放与重编码后整体 logit 下移导致的阈值漂移**，从而自然引出后续阈值重标定或降质增强方向。
5. **5. 小组分工**：按贡献列出数据准备、模型与训练、基线评估、图表生成、报告撰写与现场演示分工表（含待填占位符）。
6. **6. 参考文献**：统一按课程模板格式列出 CLIP (Radford et al., ICML 2021)、CNNDetection (Wang et al., CVPR 2020)、UniFD (Ojha et al., CVPR 2023)、AIDE (Yan et al., ICLR 2025)、Community Forensics (Park & Owens, CVPR 2025)、DOCCI (Onoe et al., ECCV 2024) 及 OpenFake 数据集等核实来源。

### Component Breakdown（产线脚本与图表表格清单）

#### 1. 第九轮专用脚本（位于 `E:\2027\project\AIGC_picture_experiments\project-detection\delivery\`）

- `make_round9_report.py`（在 base `python` 下运行）：整合事实编译与 Word 组装，支持 `--facts-only` 模式只读读取第九轮 JSON/CSV/LOG，完成 `path` 显式名称映射、`macro_ap` 降序重排与指标复算，输出 `facts_round9.json`；默认模式下拷贝模板副本，按 `artifact.md` 锚点（含 `anchors[13..19]` 多 run 样式保留与 `anchors[31]` 后参考文献左对齐/间距）注入封面、六节正文、4 张表格与 5 张插图，保存为 `AIGC 图像真伪检测 实验报告（第九轮）.docx`。
- `make_round9_charts.py`（在 `torch_env` 下运行）：读取 `facts_round9.json` 与原始 CSV/JSON（以 `PROJECT_ROOT = Path(__file__).resolve().parents[3]` 统一解析相对路径并校验文件存在性），程序化生成 `figures_round9/fig1_architecture.png` 至 `fig5_cases_and_demo.png`。
- `render_round9_report.ps1`：一键串联 `make_round9_report.py --facts-only` → `make_round9_charts.py` → `make_round9_report.py` → 清理 `qa-round9/doc-*.png` → Word COM 导出 `qa-round9/report.pdf` → `pdftoppm -r 160 -png` 生成逐页预览图 `qa-round9/doc-*.png`（含环境变量/默认路径双探测与 `.docx` 文件锁检测）。

#### 2. 五张高清插图精细生成方案

所有插图统一采用 `matplotlib` `Agg` 后端、字体 `Microsoft YaHei`（加载 `C:/Windows/Fonts/msyh.ttc`）、`dpi=300`、`facecolor="white"`、`layout="constrained"`，主色板沿用报告体系（项目主蓝 `#0060A7`、浅蓝 `#54A4D9`、深灰蓝 `#204B68`、暖棕 `#9A6634`、中性灰 `#6B7280`、警示红 `#C0392B`）。

- **图 1：`fig1_architecture.png` —— 双尺度与局部高通残差检测器架构图**
  - **所在章节**：2. 方法原理
  - **数据来源**：`scripts/detection_model.py`（结构超参）、`round-nine-trained/run.json`（`image_view=native-and-fit224`）、`round-nine-trained/training.json`（`threshold=0.863993`）
  - **绘图细节**：使用 `matplotlib.patches.FancyBboxPatch` 与 `FancyArrowPatch` 程序化绘制横向两路特征流向图（画布 `10.8 × 4.6 in`）。左侧输入原图分两路进入 `Native` 与 `Fit-224` 视图；上方支路经中心裁切/归一化进入冻结 `CLIP ViT-L/14`（标注 `768×2 = 1,536 维`）；下方支路标明 4 个 `48×48` 采样点与 `4×(RGB - 3×3 均值)` 高通残差、两层轻量 CNN（`3→8→16`）与跨块平均（标注 `16 维`）；右侧拼接节点（`1,552 维`）经 `Linear(1552,1) + Sigmoid` 输出概率并与阈值 `0.863993` 对比。图注写明冻结骨干不参与梯度更新及各分支维度。
- **图 2：`fig2_dev_selection.png` —— 第九轮三候选模型在开发集及 OpenFake 难域子集的召回对比**
  - **所在章节**：3. 实验与结果（第九轮开发选型）
  - **数据来源**：`detector-next/round-nine-candidates/development-comparison.json`
  - **绘图细节**：`1×2` 子图（`10.4 × 3.8 in`）。左图展示三候选（独立分类头 `standalone`、新融合 `new-fusion`、第八轮融合 `previous-fusion`）全开发集（4,078 张）宏 AP 与总召回，并加 `70%` 召回达标虚线；右图分组柱状图展示 OpenFake 三域（FLUX.2-Klein-9B、GPT-Image-1.5、Midjourney-7，各 55 张生成图）召回率，标出独立分类头总体 `82.42% (136/165)` 达标而 `new-fusion` 在 FLUX.2-Klein-9B 仅 `25.45% (14/55)` 的关键取舍依据。图注写明 6% 真图组误报预算及两级准入门限。
- **图 3：`fig3_original_baselines_ap.png` —— 原图终测（330 张）项目模型与 4 项开源基线宏 AP 及分域 AP 对比**
  - **所在章节**：3. 实验与结果（原图终测与基线对比）
  - **数据来源**：`detector-next/round-nine-evaluation/original/paired-comparison.json`
  - **绘图细节**：`1×2` 子图（`10.6 × 4.0 in`）。左图按项目模型（99.57%）、Community Forensics 384（79.64%）、AIDE（78.03%）、CNNDetection（51.27%）、UniFD（44.21%）降序绘制总体宏 AP 横向/纵向条形图，叠加 `bootstrap_replicates=2000` 的 95% 置信区间误差棒与数值标签；右图分组柱状图对比 5 种方法在 3 个生成域（各 110 张）的 AP 表现。图注写明分母（330 张原图，每域 55 真 + 55 假）与 2,000 次同源组自助抽样口径。
- **图 4：`fig4_original_cm_domain.png` —— 项目模型原图终测混淆矩阵与分域检出率**
  - **所在章节**：3. 实验与结果（原图终测结果）
  - **数据来源**：`detector-next/round-nine-evaluation/original/paired-comparison.json`（`methods[0]`）
  - **绘图细节**：`1×2` 子图（`9.8 × 3.8 in`）。左图用 `imshow` 绘制 2×2 混淆矩阵热力图（TN=165, FP=0, FN=24, TP=141），单元格内同时标注绝对张数与行占比（真图特异度 100.00%、生成图召回 85.45%）；右图绘制三域检出率条形图（FLUX.2-Klein-9B 44/55=80.00%、GPT-Image-1.5 48/55=87.27%、Midjourney-7 49/55=89.09%），标注 `TP/55` 与阈值 `0.863993`。
- **图 5：`fig5_cases_and_demo.png` —— 典型漏检样本与单图本地推理演示拼图**
  - **所在章节**：3. 实验与结果（错例分析与复现演示）
  - **数据来源**：`project-working.csv` 筛选的 3 个漏检样本 + `single-image.log` 的 3 个演示样本（终端真图、终端假图与自选作者真图对照）
  - **绘图细节**：固定采用 **`2×3` 六格网格拼图**（`10.6 × 5.2 in`，上排 3 个代表性漏检、下排 3 个单图演示）。**安全默认策略**：默认生成带样本角色、短 ID、分数进度条与阈值线标注的**脱敏示意卡片**，避免在 DOCCI/OpenFake 及作者实拍图展示许可未确认前越权嵌入原图；待许可全部确认后，可通过 `--embed-images` 参数切换为 `PIL ImageOps.exif_transpose` 等比缩略图嵌入模式。

#### 3. 四张结构化表格设计

- **表 1：第九轮训练与评估数据划分表**（第 3 节开头）：列明训练（3,598 张：1,799 真 / 1,799 假，标注 OpenFake 230 对补数与 SD 1.4 缩减）、验证（320 张：ProGAN）、开发（4,078 张：多源混合含 OpenFake 子集）、原图终测（330 张：DOCCI 真图与 3 个 OpenFake 生成域各 55 对）的来源、数量、标签比例与隔离说明。
- **表 2：跨轮次结构消融与第九轮三候选开发选型对比表**（第 3 节选型部分）：拆分为明确标明开发基数与 FPR 上限的上下两段——上段为历史同条件消融（第二轮 844 张开发图、7.5% FPR 预算下双尺度召回 67.54% → 80.57%，+13.03 pp；第一轮 230 组局部残差消融宏 AP +0.38 pp，CI 含零）；下段为第九轮 4,078 张开发图（含第八轮 330 张终测图、6% 真图组 FPR 预算）上 `standalone`（宏 AP 92.04%，全召回 71.60%，OpenFake 误报 0/165、召回 136/165 = 82.42%，阈值 0.863993）、`new-fusion`（96.08%，88.33%，0/165，99/165 = 60.00%）与 `previous-fusion`（94.26%，88.28%，5/165，90/165 = 54.55%）完整对照。
- **表 3：原图终测（330 张）项目模型与 4 项基线配对比较表**（第 3 节终测部分）：按 `macro_ap` 降序排列，含方法名、FLUX.2-Klein-9B AP、GPT-Image-1.5 AP、Midjourney-7 AP、宏 AP（及 95% CI）、对项目模型的配对宏 AP 差值（95% CI）、真图误报率、生成图召回率与总体准确率；为适配 A4 有效宽度（`14.65 cm`），“宏 AP（95% CI）”与“配对差值（95% CI）”列在单元格内采用 `\n` 分两行排版，防止长区间字符串折行溢出。
- **表 4：典型漏检样本与单图推理演示记录表**（第 3 节错例与演示部分）：精确记录 `sample_id`、生成域、真实标签、模型分数、固定阈值 `0.863993` 与输出判定（`prediction`）。

### 锚定样本与待填清单

#### 1. 已核实锚定样本（来自 `project-working.csv` 与 `single-image.log`）

- **3 个代表性原图漏检样本（阈值 `0.8639933466911316`，真值均 `label=1`，判定均 `prediction=0`）**：
  1. `nine-test-openfake-2031330f30c3d27ac9ad2d05d7b712d8`（`OpenFake-FLUX.2-Klein-9B`，score = `0.6902`，中位难度漏检）
  2. `nine-test-openfake-3dc400b7dff7ee19015c1f2797bfe393`（`OpenFake-GPT-Image-1.5`，score = `0.7664`，高置信度边界漏检）
  3. `nine-test-openfake-01bcc351d6be6fdc78b57c26bbb06d03`（`OpenFake-Midjourney-7`，score = `0.1045`，极低分漏检）
- **单图本地推理演示样本（`single-image.log` 实测记录）**：
  1. 真实照片（`label=0`）：`openfake-c1c2bb4364ae21509e1e19be36a8053f.jpg`，`score = 0.011556`（约 `0.0116`），`prediction = 0`，`threshold = 0.863993`
  2. 生成图像（`label=1`）：`openfake-f17ab8e1c98b2f849035baed3b3b1fa9.png`，`score = 0.921824`（约 `0.9218`），`prediction = 1`，`threshold = 0.863993`
  3. 补充自选真图对照（`label=0`）：`self selected author photograph.png`，`score = 0.020076`（约 `0.0201`），`prediction = 0`

#### 2. 交付前待填占位字段与许可核对清单

- **封面占位字段**（对应模板段落 `anchors[10..19]`）：中英文题名最终确认、组员姓名、学号、专业名称、指导教师姓名、实际提交日期。
- **第五节小组分工占位字段**：数据清洗与补数、方法设计与训练、开源基线与消融评估、图表脚本与报告排版、单图复现与答辩演示的具体组员姓名归属。
- **展示许可核对项**：确认 DOCCI 真图、OpenFake 生成图及 `self selected author photograph.png` 是否允许在提交版 Word 报告与答辩 PPT 中直接显示缩略图；默认采用脱敏卡片模式（保留样本 ID 与分数），仅在许可全部确认后传入 `--embed-images` 嵌入原图缩略图。

## 实施策略

1. **阶段一：事实汇总与校验（`make_round9_report.py --facts-only`）**
   - 在 `make_round9_report.py` 中实现 `--facts-only` 模式，读取第九轮 `run.json`、`training.json`、`development-comparison.json`、`paired-comparison.json`、`project-working.csv`、`single-image.log` 及第二轮/第八轮对照记录，显式映射方法名、按 `macro_ap` 降序重排并复算混淆矩阵与分域指标，生成 `facts_round9.json`。
2. **阶段二：高清插图程序化生成（`make_round9_charts.py`）**
   - 在 `torch_env` 下运行 `make_round9_charts.py`（默认脱敏卡片模式，待许可确认后可选 `--embed-images`），生成 `figures_round9/fig1_architecture.png` 至 `fig5_cases_and_demo.png`，并通过图像检查确认中文显示、图例位置与数值标签无遮挡。
3. **阶段三：Word 报告生成与防覆盖渲染（`make_round9_report.py` & `render_round9_report.ps1`）**
   - 复用 `make_report.py` 的模板锚点与样式工具（`text_style`、`table_after`、`paragraph`），保留 `anchors[13..19]` 多 run 格式与 `anchors[31]` 后文献间距，注入因果链条正文、4 张表格（表 3 含 `\n` 双行单元格）与 5 张插图，输出 `AIGC 图像真伪检测 实验报告（第九轮）.docx`；待填字段保留显式中文占位符（如 `【待填：姓名】`）。
   - 通过 `render_round9_report.ps1` 清理旧页图、检查文件锁后导出 `qa-round9/report.pdf` 并栅格化为 `qa-round9/doc-*.png`，逐页视觉核验排版。
4. **阶段四：占位信息补齐与演示演练**
   - 由小组成员补齐封面、小组分工与展示许可确认后重跑 `render_round9_report.ps1`；按 `README.md` 与 `single-image.log` 命令完成一真一假单图本地重载演示。

### File Structure Changes（均位于 `E:\2027\project\AIGC_picture_experiments\project-detection\delivery\`）

- **新增脚本**：`make_round9_report.py`（含 `--facts-only`）、`make_round9_charts.py`、`render_round9_report.ps1`
- **新增产物目录/文件**：`facts_round9.json`、`figures_round9/`（5 张 PNG）、`qa-round9/`（PDF 与逐页 PNG）、`AIGC 图像真伪检测 实验报告（第九轮）.docx`
- **只读复用（不修改）**：`make_report.py`（参考样式与锚点）、`artifact.md`、`AIGC 图像真伪检测 实验报告.docx`（旧版保留不动）

## 测试计划

1. **Test Scenarios**：
   - **场景 A（数据一致性校验）**：运行 `make_round9_report.py --facts-only`，断言 `project-working.csv` 330 行样本的 TN/FP/FN/TP（165/0/24/141）、分域召回（44/55、48/55、49/55）、宏 AP（99.57%）与 `paired-comparison.json` 完全一致；验证基线方法名显式映射与 `macro_ap` 降序排列正确；验证 3 个漏检样本 ID 与 `single-image.log` 样本存在且路径校验通过。
   - **场景 B（图表与防覆盖校验）**：在 `torch_env` 运行 `make_round9_charts.py`，检查 `figures_round9/` 下 5 张 PNG 均存在、分辨率为 300 DPI 且非空；对比旧版 `AIGC 图像真伪检测 实验报告.docx` 与 `检测对照结果.png` 的修改时间戳，确认未被覆盖。
   - **场景 C（DOCX 生成与逐页视觉 QA）**：运行 `render_round9_report.ps1`，验证生成 `AIGC 图像真伪检测 实验报告（第九轮）.docx`、`qa-round9/report.pdf` 及 `qa-round9/doc-*.png`；逐页检查六节标题顺序、表格无跨页断行、图注与正文数据一致、无乱码与溢出。
2. **Test Data and Expected Results**：
   - 输入数据集：`round-nine-evaluation/original/paired-comparison.json`、`project-working.csv`、`round-nine-candidates/development-comparison.json`、`round-nine-trained/training.json`、`round-nine-delivery/single-image.log`。
   - 预期结果：脚本零报错退出；`facts_round9.json` 校验通过；5 张 PNG 与 4 张表格全部正确嵌入第九轮 DOCX；`qa-round9/doc-*.png` 逐页版式符合模板规范。

## 验收标准

- [ ] 新增 `make_round9_report.py`、`make_round9_charts.py`、`render_round9_report.ps1` 并成功生成 `AIGC 图像真伪检测 实验报告（第九轮）.docx`，旧版 `AIGC 图像真伪检测 实验报告.docx` 保持未改动。
- [ ] 报告严格沿用课程模板六节结构，正文完整串联“任务定义与第一轮局限 → 双尺度与局部高通残差原理 → 第八轮补数 → 第九轮选型 → 原图终测与 4 项基线配对对比 → 错例分析、224×224 JPEG Q90 输入限制与复现演示”的因果链条。
- [ ] 5 张插图与 4 张表格全部由脚本从第九轮实验数据自动生成，图注清晰标注分母（330 / 165 / 55 / 4,078）与固定阈值 `0.863993`。
- [ ] 表 4 与图 5 准确锚定 3 个核实漏检样本及 `single-image.log` 一真一假演示样本，封面、小组分工待填项与示例图许可核对项明确列出。
- [ ] `qa-round9/doc-*.png` 完成逐页视觉 QA，无文字重叠、表格断行或图像裁切问题。
