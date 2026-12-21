<div align="center">

# Budgeted Physical Identification

**Budgeted Physical Identification with Robot-Frame Geometry and Decoupled Visual Fusion**

*Mechanism geometry determines where limited physical interaction is most informative.*<br/>
*How that geometry is represented determines how reliably that advantage survives distribution shift.*<br/>
*Execution dynamics determine where calibration breaks.*

[![License: MIT](https://img.shields.io/badge/License-MIT-2B5B84.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-2A8C7D.svg)](requirements.txt)
[![Isaac Lab / PhysX](https://img.shields.io/badge/Simulator-Isaac%20Lab%20%2F%20PhysX-C88A2E.svg)](src/fullarm_transfer/run_arx_x5_fullarm.py)
[![Preprint PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-1E293B.svg)](paper/Budgeted_Physical_Identification_Preprint.pdf)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-C45A3B.svg)](README_CN.md)

</div>

---

<div align="center">
  <img src="docs/assets/fig1_teaser.png" width="98%" alt="Budgeted Physical Identification Teaser" />
  <br/>
  <em><strong>Overview:</strong> (a) Five articulated mechanism families spanning 24 SE(3) TCP motion modes under four visually indistinguishable latent regimes. (b) Real 2,048-point TCP-frame 3D point cloud concentrating frozen PointNet++ prior mass (97.8% on 3 plausible modes) to guide a frozen wrench-bounded contact identifier (Load + 117 ms Unload within 650 ms / 10.5 N·s). (c) Headline safe identification gains across all three experimental suites.</em>
</div>

---

## Core Scientific Findings

We isolate perception, visual representation, and articulated execution dynamics by coupling all visual priors to the **exact same frozen Bayesian belief-space contact identifier** (5-member heteroscedastic MLP dynamics ensemble, 37 wrench-bounded actions, split-calibrated nominal 1% false-unlock threshold):

1. **Mechanism geometry dominates interaction efficiency under tight budgets (`+27.8 pp` vs. `+1.0 pp`)**
   - On the 24-mode Balanced SE(3) benchmark (`650 ms / 10.5 N·s`, `N = 1,440` episodes/budget), geometric conditioning raises Safe Identification from **64.93% → 92.71%** (`+27.78 pp [+25.35, +30.56]`) while saving `106.1 ms` and `2.13 N·s`, whereas two-step adaptive lookahead adds only `+0.97 pp` over open-loop geometric probing (`91.74%`).
   - Expanding from Shared single-orientation to Balanced 6-orientation coverage widens the paired same-planner geometry DiD by **`+12.01 pp [+8.68, +15.62]`** overall and **`+25.00 pp [+19.27, +30.73]`** on hinged offset doors.

2. **Robot-frame 3D geometry & decoupled late fusion govern OOD robustness (`43,200` views, `10,800` disjoint assets, `3` seeds)**
   - Under unified nonlinear pose-conditioned heads and symmetric validation HPO, 304M **DINOv2-L** and **PointNet++ (TCP-3D)** achieve parity in distribution (`94.20%` vs. `94.41%`), yet diverge sharply out of distribution (`+2.20 pp [+1.70, +2.70]` overall; **`+6.04 pp`** under viewpoint shift).
   - Joint early RGB-D fusion degrades below pure 3D (`-2.32 pp` OOD) via gradient co-adaptation, whereas **decoupled late RGB–geometry fusion** exploits DINOv2-L's depth-noise resilience (`+1.42 pp` over PointNet++) to achieve the top aggregate OOD SafeID (**`92.79%`**) and four-way compound shift (**`88.55%`**, `+6.17 pp` over DINOv2-L).

3. **Articulated full-arm dynamics expose elastic-lock calibration drift (`480` zero-shot ARX X5 rollouts)**
   - Freezing all checkpoints, ensemble weights, and thresholds in a simulated **6-DoF ARX X5** arm with gravity (`-9.81 m/s²`), self-collisions, causal wrist F/T compensation (`0.045 N` RMS), and delayed Khatib operational-space torque control, **PointNet++** retains **`91.7%` (110/120)** vs. **`87.5%` (105/120)** for DINOv2-L (`+4.17 pp [+0.83, +7.50]`) and **`58.3%`** for blind probing.
   - Rigid-lock false-unlock rate is **`0/30` across all 4 policies (`0/120` total)**, while all `17` locked false unlocks concentrate on compliant **elastic locks** (`4/30` PointNet++, `3/6` on offset doors). Direct unloading trajectory measurements (`n = 5` seeds) confirm elastic locks recover **`93.4%`** (`16.7 → 1.1 mm`) in the lightweight source simulator versus only **`30.7%`** (`14.3 → 9.9 mm`) under full-arm dynamics inside the fixed `117 ms` unload window.

---

## Headline Results

### Pillar 2 — Five-Way Distribution Shift (`650 ms / 10.5 N·s`, 3-Seed Mean ± SD)

| Method | ID SafeID (%) | OOD SafeID (%) | Viewpoint (%) | Depth Noise (%) | Combined (All 4) (%) | OOD UR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Empirical Blind | 65.03 ± 0.00 | 65.01 ± 0.00 | — | — | — | 30.41 |
| Camera-Pose Bayes | 66.97 ± 0.00 | 66.55 ± 0.00 | — | — | — | 33.12 |
| RGB ResNet-34 (scratch) | 94.21 ± 0.41 | 80.76 ± 0.46 | 86.69 | 94.28 | 63.79 | 62.15 |
| 2D Depth ResNet-34 | 94.17 ± 0.23 | 88.55 ± 0.55 | 83.44 | 91.24 | 81.39 | 77.64 |
| DINOv2-L (304M + NL Pose) | 94.20 ± 0.17 | 90.26 ± 0.08 | 87.43 | **94.47** | 82.38 | 81.47 |
| Early RGB-D Fusion | 94.38 ± 0.22 | 90.15 ± 0.44 | 88.52 | 93.57 | 81.87 | 81.35 |
| PointNet++ (TCP-3D) | 94.41 ± 0.15 | 92.46 ± 0.51 | **93.47** | 93.05 | 86.77 | 85.95 |
| **Decoupled Late Fusion** | **94.42 ± 0.19** | **92.79 ± 0.30** | 92.35 | 94.19 | **88.55** | **86.58** |
| *Oracle Geometry (ref.)* | *94.27 ± 0.00* | *94.37 ± 0.00* | *93.91* | *94.27* | *94.79* | *89.92* |

<div align="center">
  <img src="docs/assets/fig3_vision_ood_fusion.png" width="96%" alt="5-Way OOD Shift and Decoupled Late Fusion" />
</div>

### Pillar 3 — Zero-Shot 6-DoF ARX X5 Full-Arm Transfer (`480` Rollouts)

<div align="center">
  <img src="docs/assets/fig4_arx_fullarm.png" width="96%" alt="Zero-Shot ARX X5 Full-Arm Transfer and Measured Elastic Unload" />
</div>

---

## Repository Structure

```text
Budgeted-Physical-Identification/
├── paper/
│   ├── Budgeted_Physical_Identification_Preprint.pdf   # Full 12-page paper (8p main + Appendix A–K)
│   └── figures/                                        # Vector PDF figures (Fig 1–4)
├── docs/assets/                                        # High-DPI PNG previews of Fig 1–4
├── src/
│   ├── core_benchmark/
│   │   └── run_core_se3_benchmark.py                   # Pillar 1: 24-mode SE(3) Core & paired DiD
│   ├── vision_shift/
│   │   ├── gen_5family_vision_dataset.py               # Pillar 2: 10,800-asset / 43,200-view generator
│   │   ├── train_vision_priors.py                      # Pillar 2: DINOv2-L, PointNet++, Early/Late Fusion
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
