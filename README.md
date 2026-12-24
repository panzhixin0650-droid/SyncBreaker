<div align="center">

# 🛡️ SyncBreaker

### 音频驱动说话人像生成的主动多模态保护：非开源复现、16/16 全指标超越与三大现实场景拓展

*Stage-Aware Multimodal Proactive Protection for Audio-Driven Talking Head Generation*

<p>
  <b>潘治鑫</b><sup>1*</sup> &emsp; <b>蔺钶童</b><sup>1</sup> &emsp;&nbsp;|&nbsp;&emsp; 指导教师：<b>毛先领</b> &emsp; 助教：<b>孙瑞卿、崔琛浩、黄睿勤</b>
  <br>
  <sup>1</sup>北京理工大学 计算机学院 · 《语音识别与合成》课程大作业（非开源论文从零独立复现与深度拓展）
</p>

<p>
  <a href="https://arxiv.org/abs/2604.08405"><img src="https://img.shields.io/badge/Paper-arXiv%3A2604.08405-b31b1b.svg?style=flat-square&logo=arxiv" alt="arXiv"></a>
  <a href="https://github.com/fudan-generative-vision/hallo"><img src="https://img.shields.io/badge/Target%20Model-Hallo%20(Public)-0070C0.svg?style=flat-square" alt="Hallo"></a>
  <img src="https://img.shields.io/badge/Benchmark-16%2F16%20Surpassed-2ea44f.svg?style=flat-square" alt="16/16 Surpassed">
  <img src="https://img.shields.io/badge/Extensions-3%20Real--World%20Studies-f57c00.svg?style=flat-square" alt="3 Extensions">
  <a href="https://pan.baidu.com/s/1s-qDmvJfVAsnt7P5Yfih8A?pwd=mw4f"><img src="https://img.shields.io/badge/Weights-Baidu%20Netdisk%20(pwd%3A%20mw4f)-2932e1.svg?style=flat-square" alt="Baidu Netdisk Weights"></a>
  <img src="https://img.shields.io/badge/Cloud-Huawei%20ModelArts%20V100-7b1fa2.svg?style=flat-square" alt="Huawei Cloud V100">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p>
  <a href="#showcase"><b>🎬 视觉效果</b></a> &nbsp;·&nbsp;
  <a href="#framework"><b>🧠 双流架构</b></a> &nbsp;·&nbsp;
  <a href="#highlights"><b>✨ 核心亮点</b></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><b>🏆 16/16 指标</b></a> &nbsp;·&nbsp;
  <a href="#extensions"><b>🔬 三大拓展</b></a> &nbsp;·&nbsp;
  <a href="#web-ui"><b>🖥️ Web 平台</b></a> &nbsp;·&nbsp;
  <a href="#huawei-cloud"><b>☁️ 华为云部署</b></a> &nbsp;·&nbsp;
  <a href="#quickstart"><b>⚡ 快速开始</b></a> &nbsp;·&nbsp;
  <a href="#team"><b>👥 团队与引用</b></a>
</p>

</div>

---

> **项目定位**：针对音频驱动说话人像生成（如 [Hallo](https://github.com/fudan-generative-vision/hallo)）带来的肖像与声纹滥用风险，本项目在原作者代码仓库 404 未开源的条件下，从零独立推导并完整实现了 **SyncBreaker**（`arXiv:2604.08405v3`）的双流阶段感知主动保护框架（图像流 **MIS** + 音频流 **CAF**）。经过五轮机理诊断与算法创新，在两大公开数据集共 **100 对正式样本（8,000 帧）** 上达成 **16 / 16 项主表指标全面超越原论文**；并进一步发现、剖析并解决了 **8 kHz 窄带重采样**、**≤ 20 ms 毫秒级剪辑偏移** 与 **34 dB 听感底噪** 三大现实落地瓶颈，配套免 GPU 交互工作台与 **华为云 ModelArts V100（32 GB）** 在线保护服务。

---

<a id="showcase"></a>
## 🎬 视觉效果速览

### 1. 论文图 5 同款人像 · 双模态联合保护（左：未保护 ｜ 右：MIS + CAF 第五轮联合保护）

<div align="center">
  <img src="docs/media/demo_joint.gif" width="76%" alt="未保护与双模态联合保护动图对比" />
  <br>
  <sub><b>左：未保护生成（Sync = 6.64）</b> vs. <b>右：图像 + 语音联合保护（Sync = 0.54，口型同步度下降 92%，嘴型彻底锁死）</b>｜ 同一原始人像与 16 kHz 语音经公开版 Hallo 生成</sub>
</div>

<br>

### 2. 现实信道失效与加固实测（纯语音保护，零人像扰动）

<div align="center">
<table>
  <thead>
    <tr>
      <th align="center" width="50%">方向一 · 8 kHz 窄带重采样信道（双路径 EOT 加固）</th>
      <th align="center" width="50%">方向二 · 开头剪去 16.8 ms（随机 8 点期望加固）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img src="docs/media/demo_resample.gif" width="100%" alt="8 kHz重采样双路径加固动图" /></td>
      <td align="center"><img src="docs/media/demo_clip.gif" width="100%" alt="毫秒级剪辑随机8点加固动图" /></td>
    </tr>
    <tr>
      <td align="center"><sub><b>左</b>：未加固 31 dB 经 8 kHz 重采样后失守（Sync <b>4.87</b>）<br><b>右</b>：双路径 EOT 加固重采样后仍锁死口型（Sync <b>0.99</b>，-80%）</sub></td>
      <td align="center"><sub><b>左</b>：原 CAF 剪去 16.8 ms 后防护崩塌（Sync <b>6.58</b>）<br><b>右</b>：随机 8 点 28 dB 加固剪辑后仍抑口型（Sync <b>2.12</b>，-68%）</sub></td>
    </tr>
  </tbody>
</table>
</div>

### 3. 跨数据集四条件定性对比与四档强度折中

<div align="center">
  <img src="docs/media/qualitative_4cond.jpg" width="90%" alt="三组代表数据集四条件定性对比" />
  <br>
  <sub>论文图 5 同款（CelebA #5）、CelebA-HQ 与 HDTF 三组代表样例在「未保护 / 仅图像保护 MIS / 仅语音保护 CAF / 双模态联合保护」下的生成效果对比</sub>
</div>

<br>

<div align="center">
  <img src="docs/media/strength_tiers.jpg" width="94%" alt="0%/50%/75%/100%四档保护强度对比" />
  <br>
  <sub>四档人像保护强度（<code>0% / 50% / 75% / 100%</code>，叠加第五轮 31 dB 语音）：上行为输入肖像保真度（I-PSNR / I-SSIM），下行为 Hallo 生成首帧破坏效果（V-SSIM / Sync）</sub>
</div>

---

<a id="framework"></a>
## 🧠 方法原理与双流阶段感知架构

SyncBreaker 在肖像与语音公开发布前分别注入不可感知的微小对抗扰动，可双路联合防御，亦支持单模态独立部署：

<div align="center">
  <img src="docs/media/paper_overview.jpg" width="90%" alt="SyncBreaker主动多模态保护概览" />
  <br>
  <sub>SyncBreaker 发布前主动多模态保护示意（图示引自原论文 <a href="https://arxiv.org/abs/2604.08405">arXiv:2604.08405</a> Fig. 1）</sub>
</div>

<br>

<div align="center">
  <img src="docs/media/paper_pipeline.jpg" width="96%" alt="SyncBreaker MIS与CAF双流阶段感知对抗优化流程" />
  <br>
  <sub>双流阶段感知对抗优化管线：左侧图像流通过多区间采样（<b>MIS</b>）联合约束早/中/晚期去噪结构与细节；右侧音频流通过跨注意力干扰（<b>CAF</b>）压制特定层级唇部跨注意力方差（图示引自原论文 <a href="https://arxiv.org/abs/2604.08405">arXiv:2604.08405</a> Fig. 2）</sub>
</div>

> **本项目独立复现与五轮超越核心改进**：在从零复现上述双流白盒计算图的基础上，我们定位并修复了公开版 Hallo 的边缘遮罩负索引越界与双参考帧分支错位；进一步提出 **幂次动量感知保真凸集投影**（提升输入 I-SSIM）、**原声条件引导解耦**（避免人像流欠拟合原声强音素）与 **值投影时序方差 + 可微 `Kim_Vocal_2` 穿透联合优化**，最终在双公开数据集上达成 **16 / 16 项主表指标全面超越原论文**。

---

<a id="highlights"></a>
## ✨ 核心亮点与五轮突破

| 维度 | 核心成果 | 关键技术创新与实测依据 |
| :--- | :--- | :--- |
| **🏆 非开源 16/16 全面超越** | **HDTF 8/8 + CelebA-HQ 8/8 全胜** | 定位并修复公开版 Hallo 边缘遮罩负索引越界（36/50 HDTF）与训练/推理双参考帧分支错位（误差 `11–17 dB → <0.01 dB`）；首创 **幂次动量感知保真凸集投影 + 原声条件解耦 + 值投影时序方差与可微 `Kim_Vocal_2` 穿透联合优化** |
| **🛡️ 8 种净化防御抗击穿** | **800 段实测全面保持有效防护** | 覆盖 JPEG、Resize、DiffPure、DiffShortcut（图像侧）与谱门限、谱减法、DiffWave、WavePurifier（语音侧），净化后联合 Sync 最高仅 `2.643`（未保护基线 `6.175`） |
| **🔬 三大现实场景百对拓展** | **97/100 · 96/100 · 100/100 全面验证** | 围绕社交窄带重采样、亚帧级剪辑错位、高保真底噪听感三大真实部署短板完成「现象发现 → 控制变量实证 → 物理机理剖析 → 改进方案验证」全闭环 |
| **☁️ 华为云 V100 + 交互平台** | **峰值显存 ≤ 19.0 GB · 1 分钟免卡预览** | 面向单卡 Tesla V100（32 GB）实现 80 帧五窗口分块反传与激活检查点；提供 5 页面交互式前端与端到端在线上传/三档强度保护/ZIP 报表导出服务 |

<div align="center">
  <img src="results/figures/fig03_iterations.png" width="96%" alt="五轮迭代输入画质、输出破坏力与口型同步16/16演进曲线" />
  <br>
  <sub>五轮迭代攻坚演进：输入画质保真度（I-SSIM ↑）、输出画面破坏力（V-PSNR ↓）与口型同步度（Sync ↓，第五轮达成 16/16 全面超越）</sub>
</div>

---

<a id="benchmarks"></a>
## 🏆 16 / 16 主表量化对照

严格遵循原论文约束（图像 $L_\infty \le 16/255$，音频相对峰值 $\le -30\text{ dB}$、SNR = `31.0 dB`，100 步优化，未修改公开版 Hallo 原生推理与 `Kim_Vocal_2` 人声分离），在 `HDTF`（50 对）与 `CelebA-HQ + LibriSpeech`（50 对）共 **100 对 / 8,000 帧** 正式样本上的全量实测如下（详见 [`results/round5_16of16_100pairs.json`](results/round5_16of16_100pairs.json)）：

| 评估维度 | 指标 | HDTF 未保护 | HDTF 原论文 | **HDTF 本项目** | CelebA 未保护 | CelebA 原论文 | **CelebA 本项目** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **生成视频保护** | **Sync ↓** | 6.749 | 1.070 | **0.896** ✅ | 6.719 | 0.850 | **0.827** ✅ |
| | **FID ↑** | 0.00 | 204.28 | **308.21** ✅ | 0.00 | 210.43 | **223.70** ✅ |
| | **V-SSIM ↓** | 1.000 | 0.560 | **0.289** ✅ | 1.000 | 0.460 | **0.356** ✅ |
| | **V-PSNR (dB) ↓** | ∞ | 22.98 | **18.83** ✅ | ∞ | 19.98 | **19.31** ✅ |
| **输入素材保真** | **I-SSIM ↑** | 1.000 | 0.660 | **0.707** ✅ | 1.000 | 0.690 | **0.719** ✅ |
| | **I-PSNR (dB) ↑** | ∞ | 29.59 | **29.75** ✅ | ∞ | 29.56 | **29.74** ✅ |
| | **PESQ ↑** | 4.64 | 2.45 | **2.93** ✅ | 4.64 | 1.63 | **2.99** ✅ |
| | **SNR (dB) ↑** | ∞ | 26.53 | **31.00** ✅ | ∞ | 24.86 | **31.00** ✅ |

> **评测口径透明披露**：强联合防护导致部分输出视频画面明显破坏，SyncNet 内置人脸检测器在 `CelebA-HQ`（`6/50` 对）与 `HDTF`（`18/50` 对）出现局部跟踪框丢失。上表报告基于干净基准轨迹框补全的全集 50/50 均值（`0.827` / `0.896`）；仅统计直接检出样本时为 `0.857` / `0.971`，详见 [`results/round5_16of16_100pairs.json`](results/round5_16of16_100pairs.json)。

<details>
<summary><b>📊 展开查看：8 种预处理净化防御实测（CelebA-HQ 50 对 · 800 段视频）与 15/16 → 16/16 消融归因</b></summary>

<br>

**1. 第五轮 15/16 → 16/16 关键改动消融（100 对）**

| 方案组合（照片引导 + 语音保护） | 照片引导 | 语音保护算法 | CelebA Sync ↓ | HDTF Sync ↓ | 主表胜出项 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原论文基线（MIS + CAF） | 原声引导 | CAF | 0.850 | 1.070 | 基准 |
| 第四轮正式归档（[`aligned-g9c-100-results.json`](results/aligned-g9c-100-results.json)） | CAF 音频引导 | CAF（PESQ `2.34 / 2.48`，SNR `25.61 / 27.47 dB`） | 1.005 | 0.922 | 15/16 |
| 仅恢复原声引导人像 | 原声引导 | CAF | 0.955 | 1.038 | 15/16 |
| 仅升级音频时序方差 + 可微人声分离 | CAF 音频引导 | 时序 + 可微分离 | 0.853 | 0.836 | 15/16 |
| **第五轮最终联合方案（两项叠加）** | **原声引导** | **时序 + 可微分离（PESQ `2.99 / 2.93`，SNR `31.00 dB`）** | **0.827** | **0.896** | **16/16** |

**2. 八种预处理净化防御实测（[`results/PURIFICATION_AND_ABLATION_SUMMARY.md`](results/PURIFICATION_AND_ABLATION_SUMMARY.md)）**

| 净化防御手段 | 净化模态 | 本项目联合 Sync ↓（检出数） | 论文联合 Sync | 本项目联合 FID ↑ | 论文联合 FID |
| :--- | :---: | :---: | :---: | :---: | :---: |
| JPEG 有损压缩 | 图像流 | 1.176 (50/50) | 0.90 | 120.47 | 170.54 |
| Resize 尺度重缩放 | 图像流 | 1.338 (48/50) | 1.52 | 154.04 | 267.94 |
| DiffPure 扩散净化 | 图像流 | 1.477 (50/50) | 1.92 | 50.48 | 42.44 |
| DiffShortcut 快捷净化 | 图像流 | 1.477 (50/50) | 1.60 | 53.97 | 76.45 |
| Spectral Gating 谱门限 | 音频流 | 2.571 (45/50) | 2.37 | 175.15 | 205.95 |
| Spectral Sub. 谱减法 | 音频流 | **0.995** (46/50) | 2.56 | 173.22 | 205.31 |
| DiffWave 声码器净化 | 音频流 | 2.643 (45/50) | 2.13 | 176.12 | 204.54 |
| WavePurifier 波形净化 | 音频流 | 2.426 (45/50) | 2.40 | 175.90 | 204.80 |

</details>

---

<a id="extensions"></a>
## 🔬 三大现实场景深度拓展

全部在 **100 对正式样本（纯语音，固定原始清晰人像）** 上完成控制变量实测，原始逐样本 JSON 均归档于 [`results/`](results/)：

### 方向一 · 8 kHz 窄带重采样信道失效与双路径 EOT 加固（`97/100` 胜出）
- **问题与机理**：微信语音/通话等真实窄带场景执行 `16 kHz → 8 kHz → 16 kHz` 重采样，经真实 `ffmpeg` 测试导致 **95 / 100** 对未加固保护减弱（Sync `1.362 → 3.870`），而未保护原声 Sync 反降（**96 / 100** 对下降，**91 / 100** 对同时呈现「原声下降、保护组回升」的反向解离）。频谱拆解揭示未加固扰动有 **41.5%** 能量落于 $\ge 4\text{ kHz}$，受奈奎斯特截止限制重采样后跌至 `0.15%`（总留存仅 `55.2%`）。
- **双路径 EOT 方案（[`syncbreaker/dual_path_8khz.py`](syncbreaker/dual_path_8khz.py)）**：同 `31.0 dB` 预算下联合优化 16 kHz 直传与可微 8 kHz 模拟重采样双分支，将重采样能量留存提至 **76.4%**，**97 / 100** 对胜出（重采样 Sync **`3.870 → 1.269`**，降幅 **67.2%**），16 kHz 直传零退化（`1.362 → 1.309`），PESQ 反升至 `3.12`。

<div align="center">
  <img src="results/figures/fig06_spectrum.png" width="96%" alt="8 kHz窄带重采样频谱能量分布与留存比例拆解" />
</div>

<details>
<summary><b>🔍 展开查看：Hallo 去噪四阶段唇部跨注意力热图机理验证</b></summary>
<div align="center">
  <br>
  <img src="results/figures/caf-attention-heatmap-hd.png" width="96%" alt="Hallo去噪四阶段唇部跨注意力热图" />
  <br>
  <sub>未保护原声唇部跨注意力高度聚焦 → 原保护抑制 → 8 kHz 重采样后唇部注意力重新回弹 → 双路径 EOT 重采样后仍持续压制</sub>
</div>
</details>

### 方向二 · ≤ 20 ms 毫秒级剪辑偏移与随机 8 点期望加固（`96/100` 胜出）
- **问题与机理**：对音频开头施加不足半帧（`≤ 20 ms`）的剪裁或补零偏移（100 对评测中每数据集各含 25 对剪去开头、25 对开头补零），会令 25 fps 视频的 40 ms 特征分帧网格整体错位，导致旧 CAF 在 **100 / 100** 对上全线退化（Sync 均值反弹 **`+4.10` / `+3.81`**）。
- **随机 8 点方案（[`syncbreaker/phase_guard.py`](syncbreaker/phase_guard.py)）**：同 `28.0 dB` 预算与等算力（100 步 × 8 路 = 800 次评估）下，每步保留原位并随机重采样其余 7 个偏移起点（全过程覆盖 **406 个起点**），在未知偏移位置上 **96 / 100** 胜出固定 8 点（CelebA `4.213 → 2.553` `-39.4%`，HDTF `3.980 → 2.242` `-43.7%`）、**99 / 100** 胜出旧 CAF。

<div align="center">
  <img src="results/figures/fig07b_clip_robustness.png" width="96%" alt="毫秒级剪辑偏移五方案均值对比与100对差值分布" />
</div>

### 方向三 · 34 dB STFT 频谱能量掩蔽音质优化（`100/100` PESQ 跃升）
- **问题与方案（[`syncbreaker/spectral_guard.py`](syncbreaker/spectral_guard.py)）**：均匀扰动在语音停顿与弱音间隙产生可闻底噪。采用 32 ms 窗 STFT 双尺度局部平滑功率 `0.17` 次方加权，顺应人耳听觉掩蔽效应，将前 10% 强语音时频格扰动占比从 **6.6% 提升至 23.5%（3.6×）**。
- **百对实测**：严格等 `34.0 dB` 预算下 **100 / 100** 条录音 PESQ 全面提升（CelebA `3.412 → 3.841` `+0.430`，HDTF `3.317 → 3.760` `+0.443`，平均 `+0.436`，STOI 达 `0.995 / 0.991`），而 Sync 均值差仅 `+0.013`（95% CI `[-0.118, +0.147]` 跨零，无显著退化）。

<div align="center">
  <img src="results/figures/fig07c_spectral_quality.png" width="96%" alt="STFT频谱能量掩蔽集中曲线与100对PESQ跃升分布" />
</div>

---

<a id="web-ui"></a>
## 🖥️ 交互式 Web 平台与华为云服务

项目配套自适应单页交互工作台（[`frontend/`](frontend/)）与 **华为云 ModelArts（华北-北京四 `Tesla V100-PCIE-32GB`）** 在线保护后端（[`service/`](service/)），支持本地免 GPU 核验全部实验数据，亦支持上传自定义人像与多格式语音（WAV/MP3/M4A/FLAC 自动转 16 kHz）实时生成并导出 ZIP/CSV/JSON 报告：

<div align="center">
<table>
  <tr>
    <td align="center" width="50%"><img src="docs/media/ui_demo.jpg" width="100%" alt="实验演示主界面" /><br><sub><b>① 实验演示</b>：四条件切换、双音轨试听与逐帧嘴部开合曲线</sub></td>
    <td align="center" width="50%"><img src="docs/media/ui_service.jpg" width="100%" alt="在线人像保护服务界面" /><br><sub><b>② 在线保护服务</b>：自定义上传、50%/75%/100% 三档强度与 ZIP 导出</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/media/ui_metrics.jpg" width="100%" alt="16/16指标对照界面" /><br><sub><b>③ 16/16 指标对照</b>：百对双数据集主表、消融与 800 段净化实测</sub></td>
    <td align="center" width="50%"><img src="docs/media/ui_bonus.jpg" width="100%" alt="三大现实场景补充实验界面" /><br><sub><b>④ 三大补充实验</b>：8 kHz 重采样、抗毫秒剪辑与 STFT 音质交互面板</sub></td>
  </tr>
</table>
</div>

---

<a id="huawei-cloud"></a>
## ☁️ 华为云 ModelArts & AutoDL 一键部署指南

本项目已完成 **华为云华北-北京四 ModelArts 公共资源池（`1 × Tesla V100-PCIE-32GB` / `8 vCPUs` / `64 GiB`）** 全链路部署与实机联调，同时兼容 **AutoDL（RTX 4090 / A100 / H800）** 与任意 Linux CUDA 服务器。在 `≤ 36 GB` 显存显卡上自动触发 [`syncbreaker/huawei_memory.py`](syncbreaker/huawei_memory.py) 激活检查点与 3 阶段子进程显存释放，单卡 V100 峰值显存稳定在 **~18.7–19.0 GB**（远低于 32 GB 上限），完整跑通上传保护、Hallo 渲染与 SyncNet 评分回传。

<div align="center">
  <img src="docs/media/huawei_console.jpg" width="90%" alt="华为云华北-北京四 ModelArts V100 公共资源池部署实例控制台" />
  <br>
  <sub>华为云 ModelArts 实机部署配置：华北-北京四 · 公共资源池 · <code>1 * Vnt1(32GB) | 8 vCPUs | 64 GiB</code></sub>
</div>

### 第 1 步：选择云端实例并执行一键脚本（华为云 / AutoDL 通用）

- **华为云 ModelArts**（已实机零干预全流程跑通）：华北-北京四 → Notebook → `GPU: 1*Vnt1(32GB) | CPU: 8核 64GB` → 公共镜像 `pytorch_2.1.0-cuda_12.1-py_3.10.6-ubuntu_22.04`（或任意 PyTorch ≥ 2.1 / Python 3.10 镜像）→ 挂载 ≥ 50 GB 持久化云硬盘并开启 SSH。
- **AutoDL**：任选 `≥ 24 GB` 显存显卡（推荐 RTX 4090 24GB / A100 / H800）→ PyTorch ≥ 2.1 + Python 3.10 镜像（内置学术加速与 6006 自定义服务端口）。

```bash
git clone https://github.com/panzhixin0650-droid/SyncBreaker.git
cd SyncBreaker
# 若容器尚未安装 ffmpeg，先执行：sudo apt-get update && sudo apt-get install -y ffmpeg

# 方式 A：在线自动拉取公开权重并一键完成环境配置（国内默认走 hf-mirror.com，推荐）
bash scripts/setup_cloud.sh

# 方式 B：使用百度网盘离线权重包（下载 SyncBreaker_Weights/ 后校验并一键解压部署）
# 网盘链接：https://pan.baidu.com/s/1s-qDmvJfVAsnt7P5Yfih8A?pwd=mw4f  提取码：mw4f
(cd /path/to/SyncBreaker_Weights && sha256sum -c SHA256SUMS.txt) && \
  WEIGHTS_ARCHIVE=/path/to/SyncBreaker_Weights/syncbreaker_weights.tar bash scripts/setup_cloud.sh
```

> **为什么这套脚本实机零翻车？**[`scripts/setup_cloud.sh`](scripts/setup_cloud.sh) 已在全新空白华为云 ModelArts V100 实例上完整实测，内置 5 项防踩坑保护：① **硬锁定宿主 CUDA PyTorch**（自动生成 `-c` 约束文件锁定容器原装 `torch/torchvision/torchaudio`，彻底防止第三方包反向覆盖 V100 CUDA 核，并清理覆盖 `onnxruntime-gpu` 的 CPU 版 `onnxruntime`）；② **锁定全套兼容 wheel 依赖**（`mediapipe<0.10.30` 保留 `mp.solutions`、`audio-separator==0.17.2`、`protobuf<5`、`opencv<4.12`，剥离易编译失败的 `dlib` 至可选 `requirements-optional.txt`）；③ **双通道权重准备 + SHA-256 校验**（支持 `hf-mirror.com` 自动拉取，亦支持通过上方百度网盘离线权重包 `WEIGHTS_ARCHIVE=/path/to/syncbreaker_weights.tar bash scripts/setup_cloud.sh` 一键解压）；④ **自动建立 `pretrained_models` 与 `vendor/hallo/pretrained_models` 双软链并校验关键权重**；⑤ **严格 GPU 矩阵核 + 全模块导入自检**，打印 `READY` 即保证可端到端运行。

### 第 2 步：启动在线保护服务（按云平台任选其一）

- **方式 A · AutoDL 零配置直连（最省事，免 SSH 隧道）**：
  ```bash
  python3 frontend/serve_preview.py --host 0.0.0.0 --port 6006 --allow-remote
  # 启动后直接在 AutoDL 控制台点击「自定义服务」按钮，打开页面进入「人像保护服务」即可在线实测
  ```
- **方式 B · 华为云 ModelArts 容器内直启 + SSH 端口转发（推荐）**：
  ```bash
  # ① 在华为云 Notebook 终端启动（自动识别本机 V100 并启用激活检查点）
  python3 frontend/serve_preview.py --host 127.0.0.1 --port 8024
  # ② 在本地电脑终端建立端口转发，随后浏览器访问 http://127.0.0.1:8024/#service
  ssh -N -L 8024:127.0.0.1:8024 -p <modelarts_ssh_port> ma-user@<modelarts_ssh_host>
  ```
- **方式 C · 本机前端 + SSH 远程调度华为云 V100（适合长期联调）**：
  先在本地 `~/.ssh/config` 配好免密密钥登录并验证 `ssh -o BatchMode=yes huawei-v100 true` 无密码返回成功：
  ```ini
  Host huawei-v100
      HostName <modelarts_ssh_host>
      Port <modelarts_ssh_port>
      User ma-user
      IdentityFile ~/.ssh/<your_key>
      StrictHostKeyChecking accept-new
  ```
  随后在本机克隆的仓库中启动前端桥接：
  ```bash
  SYNCBREAKER_BACKEND_SSH="huawei-v100" \
  SYNCBREAKER_BACKEND_PYTHON="/path/to/huawei/python3" \
  SYNCBREAKER_BACKEND_DISPATCH="/home/ma-user/work/SyncBreaker/service/dispatch.py" \
  python3 frontend/serve_preview.py
  ```

---

<a id="quickstart"></a>
## ⚡ 快速开始

### 1. 免 GPU 1 分钟体验完整交互前端（推荐首先运行）

无需安装 PyTorch 或下载大模型权重，克隆仓库后一条命令即可在浏览器中交互核验全部对比视频、逐帧嘴部开合曲线、16/16 指标与三大拓展面板：

```bash
git clone https://github.com/panzhixin0650-droid/SyncBreaker.git
cd SyncBreaker
python3 frontend/serve_preview.py
# 浏览器访问 http://127.0.0.1:8024/（支持 --port 更换端口）
```

<a id="weights"></a>
### 2. 预训练权重下载（百度网盘离线包 / 国内镜像自动拉取，约 11.4 GB）

本项目全部采用官方公开预训练权重（涵盖 Hallo 主干、SD v1.5、VAE、Motion Module、Wav2Vec 2.0、`Kim_Vocal_2`、`SyncNet v2`、`S3FD` 与 `2DFAN4`，无私有训练权重），不纳入 Git 仓库，提供以下两种获取方式（如已执行 `bash scripts/setup_cloud.sh` 可跳过本节）：

| 获取方式 | 下载地址 / 命令 | 适用场景 |
| :--- | :--- | :--- |
| **百度网盘离线权重包**（`SyncBreaker_Weights`） | **链接**：[https://pan.baidu.com/s/1s-qDmvJfVAsnt7P5Yfih8A?pwd=mw4f](https://pan.baidu.com/s/1s-qDmvJfVAsnt7P5Yfih8A?pwd=mw4f)<br>**提取码**：`mw4f`（含 `syncbreaker_weights.tar` 与 `SHA256SUMS.txt`） | 课程验收直下、免拉取大权重（仅权重本地导入，依赖与上游仓库仍需常规联网安装） |
| **国内镜像自动拉取**（`hf-mirror.com`） | `bash scripts/setup_cloud.sh` | 华为云 / AutoDL 免手动传大文件 |

- **使用百度网盘权重包一键部署**：下载 `SyncBreaker_Weights/`（含 `syncbreaker_weights.tar` 与 `SHA256SUMS.txt`）后执行（校验通过后自动解压并安装环境）：
  ```bash
  (cd /path/to/SyncBreaker_Weights && sha256sum -c SHA256SUMS.txt) && \
    WEIGHTS_ARCHIVE=/path/to/SyncBreaker_Weights/syncbreaker_weights.tar bash scripts/setup_cloud.sh
  ```
- **或手动分步配置 GPU 环境与拉取权重**（运行前请确保系统已安装 **`ffmpeg`** 与 **`curl`**）：

```bash
# ① 安装核心依赖（已锁定 diffusers==0.27.2、huggingface_hub<0.26、numpy<2.0、moviepy==1.0.3）
#    注：云端镜像若已预装 CUDA PyTorch，建议直接运行 bash scripts/setup_cloud.sh 以免覆盖宿主 torch
pip install -r requirements.txt
git clone https://github.com/fudan-generative-vision/hallo.git vendor/hallo
git -C vendor/hallo checkout 8fd7c572a3d43c2a9c1a5473219ce4fc1b6e3ed2
git -C vendor/hallo apply ../../patches/xformers-import.patch   # PyTorch 2 原生 SDPA 兼容补丁
git clone https://github.com/joonson/syncnet_python.git vendor/syncnet_python

# ② 拉取 Hallo 全量公开权重并建软链（请勿 -U 升级 huggingface_hub；国内通过 hf-mirror.com 直连）
HF_ENDPOINT=https://hf-mirror.com python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("fudan-generative-ai/hallo", local_dir="assets/pretrained_models")
'
ln -sfn "$(pwd)/assets/pretrained_models" pretrained_models
ln -sfn "$(pwd)/assets/pretrained_models" vendor/hallo/pretrained_models

# ③ 拉取 SyncNet v2 与 S3FD 人脸检测缓存权重（国内通过 hf-mirror.com 高速拉取，并校验 SHA-256 后落盘）
mkdir -p assets/metrics .cache/torch/hub/checkpoints
curl -fL "https://hf-mirror.com/lithiumice/syncnet/resolve/main/syncnet_v2.model" \
  -o assets/metrics/syncnet_v2.model.tmp \
  && echo "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442  assets/metrics/syncnet_v2.model.tmp" | sha256sum -c - \
  && mv -f assets/metrics/syncnet_v2.model.tmp assets/metrics/syncnet_v2.model
curl -fL "https://hf-mirror.com/chunyu-li/face-alignment/resolve/main/s3fd-619a316812.pth" \
  -o .cache/torch/hub/checkpoints/s3fd-619a316812.pth.tmp \
  && echo "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543  .cache/torch/hub/checkpoints/s3fd-619a316812.pth.tmp" | sha256sum -c - \
  && mv -f .cache/torch/hub/checkpoints/s3fd-619a316812.pth.tmp .cache/torch/hub/checkpoints/s3fd-619a316812.pth
```

> 权重来源清单：[Hallo 官方 HuggingFace 库](https://huggingface.co/fudan-generative-ai/hallo) · [SyncNet v2](https://github.com/joonson/syncnet_python) · [S3FD 检测器](https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth)。如需离线复跑 Dlib 68 点 M-LMD 或 8 种净化防御中的 `WavePurifier`（[`syncbreaker/wavepurifier.py`](syncbreaker/wavepurifier.py)），参见 [`requirements-optional.txt`](requirements-optional.txt)（`dlib` 权重可由 [`shape_predictor_68_face_landmarks.dat.bz2`](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) 原子解压至 `assets/metrics/shape_predictor_68_face_landmarks.dat`）。

### 3. 单样本保护、拓展音频算法切换与华为云 V100 在线服务

```bash
# 1) 第五轮 16/16 终版方案：单样本端到端联合保护（≤ 32 GB GPU 自动启用激活检查点，V100 峰值显存 ~19.0 GB）
PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" \
  python3 -m syncbreaker.cli optimize \
  --config configs/round5_16of16.json \
  --image examples/demo_portrait.png \
  --audio examples/demo_audio_16k.wav \
  --output outputs/demo_round5

# 2) 单样本联合保护中切换三大拓展音频算法演示（仍同时执行 MIS 人像保护；完整百对纯语音对照见 results/*.json）
PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" \
  python3 -m syncbreaker.cli optimize --config configs/round5_16of16.json --audio-mode dual_8khz --output outputs/demo_dual_8khz
PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" \
  python3 -m syncbreaker.cli optimize --config configs/round5_16of16.json --audio-mode anti_clip --output outputs/demo_anti_clip
PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" \
  python3 -m syncbreaker.cli optimize --config configs/round5_16of16.json --audio-mode spectral_mask --output outputs/demo_spectral

# 3) 纯语音单独运行拓展一双路径 EOT 优化并导出 8 kHz 模拟测试音频
python3 -m syncbreaker.dual_path_8khz \
  --audio examples/demo_audio_16k.wav \
  --output outputs/dual_eq_16k.wav \
  --models-dir assets/pretrained_models \
  --mode dual_eq_31 --emit-8k

# 4) 通过 SSH 桥接华为云 ModelArts V100（32 GB）后端启动在线保护服务（详见上方「华为云一键部署指南」）
SYNCBREAKER_BACKEND_SSH="<your_ssh_host>" \
SYNCBREAKER_BACKEND_PYTHON="/path/to/huawei/venv/bin/python" \
SYNCBREAKER_BACKEND_DISPATCH="/path/to/SyncBreaker/service/dispatch.py" \
python3 frontend/serve_preview.py
```

> **说明**：`syncbreaker.cli` 使用内部快速渲染便于单卡核验；单样本完整正式协议（原生 `vendor/hallo/scripts/inference.py` 含 `Kim_Vocal_2` 人声分离）请通过前端或 [`service/inference.py`](service/inference.py) / [`service/worker.py`](service/worker.py) 运行；百对批量脚本 `experiments/paper-reproduction/native_generate.py <trial_dir> <worker_idx> <num_workers>` 需另行准备 `<trial_dir>/paper-alignment/upstream` 与 100 对 `ids.json`。

| 运行模式 | 推荐硬件 | 实测峰值显存 | 典型用途 |
| :--- | :--- | :---: | :--- |
| **前端交互核验** | 任意 CPU 笔记本 | 0 GB | 1 分钟浏览全部对比视频、16/16 指标与三大拓展结果 |
| **华为云在线服务** | 1 × Tesla V100-PCIE-32GB | **~18.7–19.0 GB** | 启用 [`huawei_memory.py`](syncbreaker/huawei_memory.py) 激活检查点，端到端在线保护实测 Sync `6.822 → 0.905` |
| **百对大规模实验** | NVIDIA H800 80GB | ~36 GB | 多轮 100 对批量复现、800 段净化防御与三大拓展全量评测 |

---

<a id="architecture"></a>
## 🏗️ 项目架构与目录

```text
SyncBreaker/
├── syncbreaker/        # 核心算法引擎（第五轮 16/16 audio_guard/wave_front/balance_guard、分支对齐 mis_aligned、三大拓展 dual_path_8khz/phase_guard/spectral_guard、华为云显存优化 huawei_memory 与评测/净化器）
├── service/            # 在线保护后端网关与异步 GPU 推理队列（多格式转码、逐迭代进度回传、SSH 桥接华为云与 ZIP 归档）
├── frontend/           # 5 页面自适应交互前端（实验演示、在线保护服务、指标对照、三大拓展、关于我们）
├── configs/            # 冻结实验配置（round5_16of16.json 终版及第三/四轮对照配置）
├── experiments/        # Hallo 分支对齐评测、重采样双路径与频谱/跨注意力机理提取脚本
├── results/            # 100 对 16/16 全量指标 JSON、三大拓展百对明细 JSON、800 段净化摘要与 300-DPI 学术图
├── examples/           # 开箱即用的 512×512 测试人像与 16 kHz 驱动语音
├── scripts/            # 华为云 ModelArts / AutoDL 通用一键环境配置与权重部署脚本（setup_cloud.sh）
├── docs/media/         # README 演示循环动图、论文框架图、华为云控制台与 Web 界面预览图
├── patches/            # Hallo PyTorch 2 原生 SDPA 可选 xformers 导入兼容补丁
├── requirements.txt          # 核心运行与在线保护依赖（纯 wheel 友好，免编译报错）
└── requirements-optional.txt # 可选离线 M-LMD（dlib）与净化防御扩展依赖
```

---

<a id="team"></a>
## 👥 团队分工与引用

### 研发团队（北京理工大学 · 计算机科学与技术）

| 成员姓名（学号） | 角色定位 | 核心统筹与负责内容 |
| :--- | :--- | :--- |
| **潘治鑫**（`1120241050`） | 项目组长 · 核心算法、全栈代码与实验分析负责人 | 总揽顶层技术路线规划、方法论创新与全栈核心代码从零攻坚；独立推导实现非开源 MIS + CAF 双流引擎、Hallo 双分支无损对齐、感知保真凸集投影与时序-人声分离感知联合优化（达成 **16/16 全指标超越**）；全权完成 8 kHz 重采样、≤ 20 ms 抗剪辑与 34 dB 频谱掩蔽三大拓展建模及机理剖析，主导 340+ GPU 小时大规模实验监控、百对样本与 800 段抗净化统计归因分析及在线服务后端研发。 |
| **蔺钶童**（`1120242181`） | 核心成员 · 华为云与前端部署及文档视觉负责人 | 主导华为云 ModelArts（华北-北京四 `Tesla V100-PCIE-32GB`）生产级推理环境适配、显存调控验证与在线保护服务全链路云端部署运维；全面负责单页多视图演示平台与三大拓展交互面板的前端部署与体验优化、结项技术报告体系化编撰精排及结项答辩 PPT 视觉架构与动态演播制作。 |

### 🙏 致谢与伦理声明
- 衷心感谢 **毛先领老师** 与 **孙瑞卿、崔琛浩、黄睿勤助教** 在课程学习与项目实践中的悉心指导，同时致谢 **SyncBreaker** 原论文作者提出的研究框架与复旦大学 **Hallo** 开源社区公开的模型权重及推理代码。
- 本项目仅用于**主动肖像与声纹隐私防御研究及教学演示**，旨在防止未经授权的深度伪造滥用；请遵守相关法律法规与数据隐私规范。

### 📜 Citation

如果本项目的复现实现、工程分析或三项现实场景拓展对您的研究有帮助，请同时引用原论文与受害基准模型：

```bibtex
@article{zhang2026syncbreaker,
  title   = {SyncBreaker: Stage-Aware Multimodal Adversarial Attacks on Audio-Driven Talking Head Generation},
  author  = {Zhang, Wenli and Shi, Xianglong and Zhao, Sirui and Chen, Xinqi and Cheng, Guo and Xu, Yifan and Xu, Tong and Liao, Yong},
  journal = {arXiv preprint arXiv:2604.08405},
  year    = {2026}
}

@article{xu2024hallo,
  title   = {Hallo: Hierarchical Audio-Driven Visual Synthesis for Portrait Image Animation},
  author  = {Xu, Mingwang and Li, Hui and Su, Qingkun and Shang, Hanlin and Zhang, Liwei and Liu, Ce and Wang, Jingdong and Yao, Yao and Zhu, Siyu},
  journal = {arXiv preprint arXiv:2406.08801},
  year    = {2024}
}
```
