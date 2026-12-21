<div align="center">

# Glance2Probe（有界物理辨识）

**Glance2Probe：面向受限物理交互的机器人坐标系三维几何与解耦视觉融合**

*机制几何决定了有限物理交互在何处最具信息量。*<br/>
*几何的视觉表征方式决定了该优势在分布偏移下能多稳定地保持。*<br/>
*机器人执行动力学决定了源域风险校准在何处失效。*

[![License: MIT](https://img.shields.io/badge/License-MIT-2B5B84.svg)](LICENSE)
[![Preprint PDF](https://img.shields.io/badge/论文全文-PDF-1E293B.svg)](paper/Glance2Probe_Preprint.pdf)
[![1080p 演示视频](https://img.shields.io/badge/演示视频-1080p%20现代隐形厨房-10B981.svg)](https://github.com/olicy666/Glance2Probe/raw/main/docs/assets/Glance2Probe_HiddenKitchen_Demo_1080p.mp4)
[![English README](https://img.shields.io/badge/Docs-English-2A8C7D.svg)](README.md)

</div>

---

<div align="center">
  <img src="docs/assets/fig1_teaser.png" width="98%" alt="Glance2Probe Teaser" />
</div>

---

## 实拍演示 — 现代隐形厨房挑战（6-DoF ARX X5 零样本闭环）

以下全部画面均在 **Isaac Sim 5.1 / PhysX 5** 中实时仿真渲染，直接部署**完全冻结、零厨房微调的 `0.66M Glance2Probe-3D`** 与真实 6-DoF ARX X5 动力学控制：

<div align="center">
  <a href="https://github.com/olicy666/Glance2Probe/raw/main/docs/assets/Glance2Probe_HiddenKitchen_Demo_1080p.mp4">
    <img src="docs/assets/hidden_kitchen_preview.gif" width="92%" alt="Glance2Probe 现代隐形厨房挑战 1080p 演示预览" />
  </a>
  <br/>
  <strong><a href="https://github.com/olicy666/Glance2Probe/raw/main/docs/assets/Glance2Probe_HiddenKitchen_Demo_1080p.mp4">▶ 点击观看 / 下载 1080p 全高清完整视频（33.5 秒，7.1 MB MP4）</a></strong>
</div>

| 幕次 | 隐形厨房挑战 | 对照组表现 | **Glance2Probe-3D（0.66M 冻结零样本）** | 核心亮点 |
| :--- | :--- | :--- | :--- | :--- |
| **Act 1** | 按压反弹橡木抽屉（`-Y`） | 盲探 Blind：**失败**（`650 ms` 超时） | **通过 ✓**（`200 ms`，`8.5 N`） | 3D 先验预排除 22/24 错误轴向 |
| **Act 2** | 隐藏合页胡桃木门（`52°` 倾斜相机） | DINOv2-L（305.1M）：**失败**（先验 `0.0%`） | **通过 ✓**（`317 ms`，`23.3 N`） | 参数小 `460×` · TCP 3D 天然旋转不变 |
| **Act 3** | 按压/旋转两用咖啡机旋钮（`+Ry`） | — *（首探 `-Y` 遇刚性止挡）* | **通过 ✓**（`567 ms`，`24.0 N`） | 2 步 VoI 闭环自适应切 `+Ry` 拧开 |
| **Act 4** | 儿童安全暗钩弹性假锁（`Locked`） | 刚性锁：**通过 ✓**（`0 mm`，`24.0 N`） | **通过 ✓**（`367 ms`，`28.2 → 4.2 mm`） | Load–Unload 回弹识破 `28.2 mm` 假位移 |

---

## 核心贡献与三层机理

我们将“先一眼观察、再进行亚秒级力/冲量受限接触试探”的耦合辨识问题形式化为**有界物理辨识（Budgeted Physical Identification）**，提出 **`Glance2Probe`** 框架的两个部署形态：
- **`Glance2Probe-3D`（0.66M 轻量纯 3D 版）**：将深度提升至机器人 TCP 坐标系并做先验工作空间裁剪，从零训练 0.66M 轻量点云编码器（零 RGB、零预训练），参数量仅为 `305.1M DINOv2-L` 的 **1/460**；
- **`Glance2Probe-Fuse`（解耦后期融合版）**：独立训练 3D 与 RGB 分支并在推理期校准融合，彻底规避早期融合梯度共适应。

所有视觉方法与基线均接入**同一个冻结的贝叶斯接触辨识器**，在三大锁定实验体系下得出三层清晰结论：

### Pillar 1 — 机制几何主导受限交互（24 模态 Balanced SE(3)，`650 ms / 10.5 N·s`，`N = 1,440`）

| 方法 | 安全辨识 SafeID (%) ↑ | 解锁召回 UR (%) ↑ | 耗时 (ms) ↓ | 冲量 (N·s) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| 连续 6D 盲探 | 53.82 | 0.00 | 486.7 | 9.37 |
| 置乱几何先验 | 62.85 | 24.04 | 591.5 | 9.26 |
| 盲探两步规划 | 64.93 | 29.16 | 581.7 | 9.45 |
| 几何先验 + 开环探测 | 91.74 | 83.50 | 489.6 | 7.30 |
| **几何先验 + 自适应两步规划** | **92.71** (**+27.8 pp**) | **87.91** (**3.0×**) | **475.6** | **7.32** |

### Pillar 2 — 五向分布偏移对照（`43,200` 视图 / `10,800` 互斥资产，`650 ms`，3 种子均值）

> 注：由于一半样本为锁定机构且 650 ms 物理探测存在不可约误差，**Oracle Geometry（零视觉误差理论天花板）为 `94.37%`**；**Gap to Oracle** 直接反映各视觉方法剩余的真实视觉误差。

| 方法 | 参数量 | ID SafeID | OOD SafeID | **距 Oracle 误差 ↓** | **视角偏移 ↑** | **四重复合偏移 ↑** | **OOD 解锁召回 ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 经验盲探 | — | 65.03 | 65.01 | 29.36 | 64.87 | 65.31 | 30.41 |
| RGB ResNet-18（从零训练） | 11.5M | 94.21 | 80.76 | 13.61 | 86.69 | 63.79 | 62.15 |
| 2D Depth ResNet-18 | 11.5M | 94.17 | 88.55 | 5.82 | 83.44 | 81.39 | 77.64 |
| DINOv2-L（305M 公平调优） | 305.1M | 94.20 | 90.26 | 4.11 | 87.43 | 82.38 | 81.47 |
| 早期联合融合 Early RGB-D | 305.7M | 94.38 | 90.15 | 4.22 | 88.52 | 81.87 | 81.35 |
| **Glance2Probe-3D（本文纯 3D）** | **0.66M** | 94.41 | 92.46 | 1.91 (**-54%**) | **93.47** (**+6.04**) | 86.77 | 85.95 |
| **Glance2Probe-Fuse（本文解耦融合）** | 305.7M | **94.42** | **92.79** | **1.58 (-62%)** | 92.35 | **88.55** (**+6.17**) | **86.58** (**+5.11**) |
| *Oracle Geometry（零视觉误差天花板）* | — | *94.27* | *94.37* | *0.00* | *93.91* | *94.79* | *89.92* |

> 关键诊断（Seed 2026）：去掉 TCP 工作空间裁剪的原生全视锥 PointNet++ OOD 掉至 `87.92%`（`-5.03 pp`，反而落后于 DINOv2-L）；给 DINOv2-L 同样前景掩码后为 `89.57%`（仍落后 `Glance2Probe-3D` `-3.39 pp`）——证实优势来自我们的 TCP 坐标系几何构造与解耦融合，而非裸点云骨干本身。

### Pillar 3 — 6-DoF ARX X5 机械臂全动力学零样本迁移（`480` 次 Isaac Lab 仿真）

| 策略 | 参数量 | 端到端 SafeID (%) ↑ | 解锁召回 UR (%) ↑ | 刚性锁误解锁 | 弹性锁误解锁 | 耗时 (ms) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 盲探 Blind | — | 58.3 (70/120) | 25.0 | **0/30** | 4/30 | 557.2 |
| DINOv2-L | 305.1M | 87.5 (105/120) | 86.7 | **0/30** | 5/30 | 444.4 |
| **Glance2Probe-3D（本文）** | **0.66M** | **91.7 (110/120)** | **93.3** | **0/30** | 4/30 | **437.8** |
| *Oracle Geometry（上限参照）* | — | *90.0 (108/120)* | *90.0* | *0/30* | *4/30* | *446.8* |

实测 5 种子偏置铰链门卸载轨迹证实：轻量源模型在 `117 ms` 卸载窗内回弹 **`93.4%`**（`16.7 → 1.1 mm`），而在 6-DoF ARX X5 机械臂反射惯量与关节阻尼下仅回弹 **`30.7%`**（`14.3 → 9.9 mm`），精确定位了源域风险校准跨动力学失效的物理机理。

<div align="center">
  <img src="docs/assets/fig4_arx_fullarm.png" width="96%" alt="6-DoF ARX X5 全臂零样本迁移与弹性锁实测卸载曲线" />
</div>
