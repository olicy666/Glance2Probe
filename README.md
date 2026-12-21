<div align="center">

# Glance2Probe

**Glance2Probe: Budgeted Physical Identification with Robot-Frame Geometry and Decoupled Visual Fusion**

*Mechanism geometry determines where limited physical interaction is most informative.*<br/>
*How that geometry is represented determines how reliably that advantage survives distribution shift.*<br/>
*Execution dynamics determine where calibration breaks.*

[![License: MIT](https://img.shields.io/badge/License-MIT-2B5B84.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-2A8C7D.svg)](requirements.txt)
[![Isaac Lab / PhysX](https://img.shields.io/badge/Simulator-Isaac%20Lab%20%2F%20PhysX-C88A2E.svg)](src/fullarm_transfer/run_arx_x5_fullarm.py)
[![Preprint PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-1E293B.svg)](paper/Glance2Probe_Preprint.pdf)
[![1080p Demo Video](https://img.shields.io/badge/Demo-1080p%20Hidden%20Kitchen-10B981.svg)](https://github.com/olicy666/Glance2Probe/raw/main/docs/assets/Glance2Probe_HiddenKitchen_Demo_1080p.mp4)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-C45A3B.svg)](README_CN.md)

</div>

---

<div align="center">
  <img src="docs/assets/fig1_teaser.png" width="98%" alt="Glance2Probe Teaser" />
  <br/>
  <em><strong>Glance2Probe Overview:</strong> (a) Five articulated mechanism families spanning 24 SE(3) TCP motion modes under four visually indistinguishable latent regimes. (b) Real 2,048-point robot-frame TCP point cloud concentrating <code>Glance2Probe-3D</code> prior mass (97.8% on 3 plausible modes) to guide a frozen wrench-bounded contact identifier (Load + 117 ms Unload within 650 ms / 10.5 N·s). (c) Headline safe identification gains across all three experimental suites.</em>
</div>

---

## Live Demo — The Modern Hidden Kitchen Challenge (0.66M TCP-3D vs. 305.1M 2D DINOv2-L)

All footage below is rendered live in **Isaac Sim 5.1 / PhysX 5** with our **100% frozen zero-shot `0.66M Glance2Probe-3D`** policy head-to-head against **`305.1M DINOv2-L` (2D RGB, `460×` larger)** on a real 6-DoF **ARX X5** arm (zero kitchen fine-tuning).

<div align="center">
  <a href="https://github.com/olicy666/Glance2Probe/raw/main/docs/assets/Glance2Probe_HiddenKitchen_Demo_1080p.mp4">
    <img src="docs/assets/hidden_kitchen_preview.gif" width="92%" alt="Glance2Probe Modern Hidden Kitchen Challenge 1080p Preview" />
  </a>
  <br/>
  <strong><a href="https://github.com/olicy666/Glance2Probe/raw/main/docs/assets/Glance2Probe_HiddenKitchen_Demo_1080p.mp4">▶ Watch / Download Full 1080p HD Video (MP4)</a></strong>
</div>

| Act | Hidden Kitchen Challenge | **2D Baseline: DINOv2-L (305.1M)** | **Glance2Probe-3D (0.66M, 460× Smaller)** | Why 3D + Probing Wins |
| :--- | :--- | :--- | :--- | :--- |
| **Act 1** | Push-to-Open Oak Drawer (`-Y`, `52°` cam) | **FAIL ×** (`0.3%` prior, `650 ms` timeout) | **PASS ✓** (`317 ms`, `21.7 N`) | Roll-invariant TCP 3D locks `-Y` |
| **Act 2** | Hidden-Hinge Walnut Door (`Door0_L`, `52°` cam) | **FAIL ×** (`0.0%` prior, `633 ms`) | **PASS ✓** (`317 ms`, `23.3 N`) | `93.9%` prior on 3 door modes under roll |
| **Act 3** | Espresso Rotary Dial (`+Ry`, `52°` cam) | **FAIL ×** (`0.0%` prior, `600 ms`) | **PASS ✓** (`650 ms`, `1.3 N` twist) | `99.8%` knob prior at robot-head distance |
| **Act 4** | Child-Safety Elastic Lock (`Locked`, identical RGB) | **FAIL ×** *(2D-Only: False Unlock, `43.8 N` jam!)* | **PASS ✓** (`367 ms`, `29.0 N`, `28→4 mm`) | Load–Unload recoil exposes concealed latch |

---

## Core Scientific Findings

We couple every visual baseline and both **Glance2Probe** variants (`Glance2Probe-3D`: lightweight **0.66M** robot-frame pure-3D encoder trained from scratch; `Glance2Probe-Fuse`: decoupled late RGB–geometry fusion) to the **exact same frozen Bayesian contact identifier** (5-member heteroscedastic MLP dynamics ensemble, 37 wrench-bounded actions, split-calibrated nominal 1% false-unlock threshold):

1. **Mechanism geometry dominates budgeted interaction (`+27.8 pp` SafeID, `3.0×` Unlocked Recall)**
   - On the 24-mode Balanced SE(3) benchmark (`650 ms / 10.5 N·s`, `N = 1,440`), geometric conditioning lifts SafeID from **64.93% → 92.71%** (`+27.78 pp`) and Unlocked Recall from **29.16% → 87.91%** (`+58.75 pp`) while cutting `106.1 ms` and `2.13 N·s`, dwarfing adaptive lookahead (`+0.97 pp`).
   - Expanding orientation diversity (Balanced 6-orientation minus Shared 1-orientation) widens the paired geometry DiD by **`+12.01 pp`** overall and **`+25.00 pp`** on hinged offset doors.

2. **Robot-frame 3D (`0.66M`, `460×` smaller than DINOv2-L) & decoupled fusion cut `61.6%` of OOD visual error**
   - Relative to the `94.37%` Oracle Geometry ceiling (`0` visual error; remaining `5.63%` is irreducible 650 ms physical probing error), **`Glance2Probe-3D` (0.66M)** cuts aggregate OOD visual error by **`53.5%`** (`4.11 → 1.91 pp`) and closes **`93.2%`** of the viewpoint-shift gap (`93.47% vs. 87.43%`, **`+6.04 pp`** over 305.1M DINOv2-L). Crucially, removing our robot-frame TCP workspace crop (`Full-Frustum PointNet++`) drops OOD SafeID by **`-5.03 pp`** to `87.92%` (trailing DINOv2-L), confirming our TCP-frame geometric formulation—not a raw 3D backbone—drives the win.
   - Early joint RGB-D fusion degrades below pure 3D (`90.15%`, `-2.32 pp`) via gradient co-adaptation, whereas **`Glance2Probe-Fuse`** cuts aggregate OOD visual error by **`61.6%`** (`4.11 → 1.58 pp`; `92.79%` SafeID, **`+5.11 pp`** OOD UR) and halves four-way compound-shift visual error (**`88.55%`**, **`+6.17 pp`** over DINOv2-L).

3. **Zero-shot 6-DoF ARX X5 transfer (`91.7%`) exposes elastic-lock calibration drift (`93.4% → 30.7%` recoil)**
   - Freezing all checkpoints, dynamics ensemble, and thresholds on a simulated **6-DoF ARX X5** arm with gravity (`-9.81 m/s²`), self-collisions, causal wrist F/T compensation (`0.045 N` RMS), and delayed Khatib operational-space torque control (`480` rollouts), **`0.66M Glance2Probe-3D`** retains **`91.7%` E2E (`93.3%` UR)** vs. **`87.5%` (`86.7%` UR)** for 305.1M DINOv2-L (`+4.17 pp`) and **`58.3%`** for blind probing.
   - Rigid-lock FUR is **`0/30` across all 4 policies (`0/120` total)**, while all `17` false unlocks occur on compliant **elastic locks** (`4/30` Glance2Probe-3D, `3/6` on offset doors). Direct unloading trajectory measurements (`n = 5` seeds) confirm elastic locks recover **`93.4%`** (`16.7 → 1.1 mm`) in the lightweight source model versus only **`30.7%`** (`14.3 → 9.9 mm`) under articulated full-arm dynamics inside the fixed `117 ms` unload window.

---

## Complete Headline Results Across All Three Pillars

### Pillar 1 — Mechanism Geometry vs. Multi-Step Planning (Balanced SE(3), `650 ms / 10.5 N·s`, `N = 1,440`)

| Method | SafeID (%) ↑ | Unlocked Recall (%) ↑ | Time (ms) ↓ | Impulse (N·s) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Continuous 6D Blind | 53.82 | 0.00 | 486.7 | 9.37 |
| Shuffled Geometry | 62.85 | 24.04 | 591.5 | 9.26 |
| Blind Planning (2-Step) | 64.93 | 29.16 | 581.7 | 9.45 |
| Geometry, Open-Loop | 91.74 | 83.50 | 489.6 | 7.30 |
| **Geometry, Adaptive (2-Step)** | **92.71** (**+27.8 pp**) | **87.91** (**3.0×**) | **475.6** | **7.32** |

### Pillar 2 — Five-Way Distribution Shift (`43,200` Views, `10,800` Disjoint Assets, `650 ms`, 3-Seed Mean)

| Method | Params | ID SafeID | OOD SafeID | **Gap to Oracle ↓** | **Viewpt. ↑** | **Comb. (All 4) ↑** | **OOD UR ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Empirical Blind | — | 65.03 | 65.01 | 29.36 | 64.87 | 65.31 | 30.41 |
| Camera-Pose Bayes | — | 66.97 | 66.55 | 27.82 | 65.57 | 66.43 | 33.12 |
| RGB ResNet-18 (scratch) | 11.5M | 94.21 | 80.76 | 13.61 | 86.69 | 63.79 | 62.15 |
| XYZ-Image ResNet-18 | 11.5M | 93.31 | 86.40 | 7.97 | 88.60 | 77.07 | 73.29 |
| 2D Depth ResNet-18 | 11.5M | 94.17 | 88.55 | 5.82 | 83.44 | 81.39 | 77.64 |
| DINOv2-L (RGB + NL Pose) | 305.1M | 94.20 | 90.26 | 4.11 | 87.43 | 82.38 | 81.47 |
| Early RGB-D (DINOv2 + PN2) | 305.7M | 94.38 | 90.15 | 4.22 | 88.52 | 81.87 | 81.35 |
| Early RGB-D + XYZ | 316.5M | 94.23 | 90.76 | 3.61 | 90.24 | 82.34 | 82.39 |
| **Glance2Probe-3D** *(TCP-3D, pure 3D)* | **0.66M** | 94.41 | 92.46 | 1.91 (**-54%**) | **93.47** (**+6.04**) | 86.77 | 85.95 |
| **Glance2Probe-Fuse** *(Decoupled 3D+RGB)* | 305.7M | **94.42** | **92.79** | **1.58 (-62%)** | 92.35 | **88.55** (**+6.17**) | **86.58** (**+5.11**) |
| *Oracle Geometry (zero visual error ceiling)* | — | *94.27* | *94.37* | *0.00* | *93.91* | *94.79* | *89.92* |

*(Diagnostic ablation, seed 2026: Full-Frustum PointNet++ without our 0.65 m TCP crop drops `-5.03 pp` to `87.92%` OOD; foreground-masked DINOv2-L gets `89.57%` OOD, `-3.39 pp` below `Glance2Probe-3D`.)*

<div align="center">
  <img src="docs/assets/fig3_vision_ood_fusion.png" width="96%" alt="5-Way OOD Shift and Glance2Probe Decoupled Fusion" />
</div>

### Pillar 3 — Zero-Shot 6-DoF ARX X5 Full-Arm Transfer (`480` Rollouts, `120` Scenes/Policy)

| Policy | Params | E2E SafeID (%) ↑ | UR (%) ↑ | Rigid Lock FUR | Elastic Lock FUR | Time (ms) ↓ | Imp. (N·s) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Blind | — | 58.3 (70/120) | 25.0 | **0/30** | 4/30 | 557.2 | 9.54 |
| DINOv2-L | 305.1M | 87.5 (105/120) | 86.7 | **0/30** | 5/30 | 444.4 | 7.20 |
| **Glance2Probe-3D (Ours)** | **0.66M** | **91.7 (110/120)** | **93.3** | **0/30** | 4/30 | **437.8** | 7.22 |
| *Oracle Geometry (ceiling)* | — | *90.0 (108/120)* | *90.0* | *0/30* | *4/30* | *446.8* | *7.29* |

<div align="center">
  <img src="docs/assets/fig4_arx_fullarm.png" width="96%" alt="Zero-Shot ARX X5 Full-Arm Transfer and Measured Elastic Unload" />
</div>

---

## Repository Structure

```text
Glance2Probe/
├── paper/
│   ├── Glance2Probe_Preprint.pdf                       # Full 12-page paper (8p main + Appendix A–K)
│   └── figures/                                        # Vector PDF figures (Fig 1–4)
├── docs/assets/                                        # High-DPI PNG previews of Fig 1–4
├── src/
│   ├── core_benchmark/
│   │   └── run_core_se3_benchmark.py                   # Pillar 1: 24-mode SE(3) Core & paired DiD
│   ├── vision_shift/
│   │   ├── gen_5family_vision_dataset.py               # Pillar 2: 10,800-asset / 43,200-view generator
│   │   ├── train_vision_priors.py                      # Pillar 2: DINOv2-L, ResNet-18, Glance2Probe-3D/Fuse
│   │   ├── eval_vision_closed_loop.py                  # Pillar 2: Closed-loop budgeted rollout eval
│   │   └── analyze_vision_results.py                   # Pillar 2: Stratified asset-clustered bootstrap CIs
│   ├── fullarm_transfer/
│   │   ├── run_arx_x5_fullarm.py                       # Pillar 3: 6-DoF ARX X5 Khatib OSC + causal F/T
│   │   └── capture_elastic_unload.py                   # Real elastic-lock vs. free unload trajectory logger
│   └── figures/
│       └── generate_oral_figures.py                    # Regenerates all 4 publication figures from JSONs
└── results/
    ├── pillar1_matched_core/                           # Locked Core summaries & paired DiD CIs
    ├── pillar2_vision_shift/                           # Locked 3-seed analysis & HPO config
    └── pillar3_arx_fullarm/                            # Locked 480-rollout records & unload traces
```

---

## Scope & Honest Boundaries

- **Sim-to-sim transfer with procedural geometry**: Both simulators share five-family procedural geometry; generalization to independently sourced CAD mechanisms and physical hardware remains open.
- **Standardized grasp interface**: Full-arm trials employ a shared `52 mm` invisible high-friction grasp fixture (excluded from vision) to isolate post-grasp physical identification rather than grasp acquisition.
- **Compute vs. physical probing timer**: Cumulative planning compute (`≈176 ms`) is accounted separately from the `650 ms` simulated physical probing window.

## License

Released under the [MIT License](LICENSE).
