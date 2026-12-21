<div align="center">

# Budgeted Physical Identification（有界物理辨识）

**面向受限物理交互的机器人坐标系三维几何与解耦视觉融合**

*机制几何决定了有限物理交互在何处最具信息量。*<br/>
*几何的视觉表征方式决定了该优势在分布偏移下能多稳定地保持。*<br/>
*机器人执行动力学决定了源域风险校准在何处失效。*

[![License: MIT](https://img.shields.io/badge/License-MIT-2B5B84.svg)](LICENSE)
[![Preprint PDF](https://img.shields.io/badge/论文全文-PDF-1E293B.svg)](paper/Budgeted_Physical_Identification_Preprint.pdf)
[![English README](https://img.shields.io/badge/Docs-English-2A8C7D.svg)](README.md)

</div>

---

<div align="center">
  <img src="docs/assets/fig1_teaser.png" width="98%" alt="Budgeted Physical Identification Teaser" />
</div>

---

## 核心研究问题与三层机理

当机器人操作未知的抽屉、滑栓、偏置铰链门、旋钮或按压锁扣时，静态视觉几何虽能约束**如何运动**，却无法穿透内部机械锁与摩擦力；而盲目物理试探又会在亚秒级时间与机械冲量预算内浪费在不可行运动轴上。我们将该耦合问题形式化为**有界物理辨识（Budgeted Physical Identification）**，在严格冻结同一贝叶斯接触辨识器（5 成员异方差动力学集成、37 个力矩受限动作、独立分裂校准的标称 1% 误解锁阈值）的前提下，跨越三大锁定实验体系建立了三层机理：

1. **机制几何主导受限交互效率（Pillar 1，24 模态 SE(3) 基准，1,440 局/预算）**
   - 在 `650 ms / 10.5 N·s` 主预算下，几何先验将安全辨识率从盲探的 **64.93% 提升至 92.71%（`+27.78 pp`）**，同时节省 `106.1 ms` 与 `2.13 N·s`；而多步自适应规划相对开环几何探测仅增加 `+0.97 pp`（`91.74% → 92.71%`）。
   - 随着空间朝向从单一固定朝向扩展至 6 立方体均匀 SE(3) 朝向，配对覆盖双重差分（DiD）扩大 **`+12.01 pp`**，在偏置铰链门上更是扩大 **`+25.00 pp`**。

2. **机器人坐标系 3D 与解耦后期融合决定分布偏移鲁棒性（Pillar 2，10,800 资产 / 43,200 视图，3 随机种子）**
   - 在统一非线性位姿融合头与对称验证集超参调优下，304M **DINOv2-L** 与纯 3D **PointNet++ (TCP-3D)** 在分布内打平（`94.20% vs. 94.41%`），但在 OOD 显著分化：PointNet++ 总体领先 **`+2.20 pp`**、视角偏移领先 **`+6.04 pp`**。
   - 端到端早期 RGB-D 融合因梯度共适应反而劣于纯 3D（`-2.32 pp` OOD）；**解耦后期融合**则无损结合了 3D 视角稳定性与 RGB 在深度噪声下的优势（DINOv2-L 领先 `+1.42 pp`），取得最高总体 OOD 安全辨识率（**`92.79%`**）与四重复合偏移性能（**`88.55%`**，领先 DINOv2-L **`+6.17 pp`**）。

3. **全臂执行动力学揭示弹性锁校准漂移边界（Pillar 3，480 次 Isaac Lab 6-DoF ARX X5 零样本仿真）**
   - 将全部视觉权重、动力学集成与源域阈值完全冻结后零样本迁移至真实重力（`-9.81 m/s²`）、自碰撞、因果腕部六维力重力惯量补偿（空载误差 `0.045 N RMS`）与 1-tick 延迟 Khatib 操作空间力控的 **6-DoF ARX X5** 机械臂，**PointNet++ 保持 `91.7%`（110/120）**，显著优于 DINOv2-L（`87.5%`，`+4.17 pp`）和盲探（`58.3%`）。
   - 所有 4 种策略在刚性锁上均实现 **`0/30`（总计 `0/120`）误解锁**，而全部 `17` 例误解锁均集中于**弹性锁**（PointNet++ `4/30`，其中 `3/6` 位于偏置铰链门）。实测 5 种子卸载轨迹表明：轻量源模型在 `117 ms` 卸载窗内回弹 **`93.4%`**（`16.7 → 1.1 mm`），而完整机械臂动力学下仅回弹 **`30.7%`**（`14.3 → 9.9 mm`），从物理机制上定位了源域风险校准跨动力学失效的根本边界。

<div align="center">
  <img src="docs/assets/fig4_arx_fullarm.png" width="96%" alt="6-DoF ARX X5 全臂零样本迁移与弹性锁实测卸载曲线" />
</div>

---

## 目录说明

- `paper/`：完整 12 页论文 PDF 及 4 张矢量 PDF 图表。
- `src/core_benchmark/`：Pillar 1 受控 SE(3) 交互基准与配对 DiD 评测脚本。
- `src/vision_shift/`：Pillar 2 43,200 视图数据生成、公平多模态训练、闭环评测与资产聚类分层 Bootstrap 分析。
- `src/fullarm_transfer/`：Pillar 3 6-DoF ARX X5 全臂 Isaac Lab 零样本验证及实测卸载曲线采集脚本。
- `results/`：三大实验体系的全部锁定 JSON 汇总与 480 局完整记录。
