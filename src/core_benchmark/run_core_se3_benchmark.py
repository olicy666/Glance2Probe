"""Phase 2 — Gate B1.1 Matched Core-v4.2: Isotropic Zero-Coupling Arena, Shared Frozen B3, & Conformal Risk Control.

Addresses EVERY SINGLE P0 & P1 audit finding from GPT-6.3 Astra (high) SAC Audit of Core-v4:
  1. ZERO Rotation x Mode Coupling + Exact Isotropic SO(3) Symmetry:
       - Uses a 6-element proper octahedral rotation set CUBIC_ROTS (det=+1) where EVERY local axis
         (+X, +Y, +Z) maps to all 6 signed TCP axes {+X,-X,+Y,-Y,+Z,-Z} EXACTLY ONCE!
       - n_envs = 360 = 5 families x 6 rotations x 12 slots: EVERY (family, rot_id) cell uniformly covers
         ALL legal local modes AND all 4 hinge radii {0.05, 0.10, 0.20, 0.35} m!
       - Balanced empirical mode frequencies are 100.0% isotropic: every prismatic axis = 11.11%,
         every centric revolute axis = 3.33%, every offset door mode = 1.11% (ZERO +X bias, ZERO 0% modes!).
       - Prints full 5x6 conditional frequency table & per-action calibration excitation coverage!
  2. Truly Matched Coverage DiD (Shared vs Balanced):
       - BOTH modes share IDENTICAL num_modes=24, num_hyp=73, active_action_ids=37, identical calibration
         scale (8 batches), AND ONE shared frozen B3 ensemble checkpoint (--save_b3_ckpt / --load_b3_ckpt)!
       - Episode-level train/val split for B3 calibration (ZERO transition leakage across train/val!).
       - Identical local episode physics & paired per-tick sensor noise streams across Shared vs Balanced!
  3. Rigorous Finite-Sample Risk Control & Full Posterior Logging:
       - Strictly separates Model-Selection Val (2 batches = 720 eps) from Risk-Calibration Split
         (6 batches = 2,160 eps -> ~1,080 locked samples, >= 1,000 locked requirement!).
       - Exact order-statistic conformal risk threshold restricted to tau >= 0.50 & p_unlk_max > p_locked,
         including the guaranteed-feasible abstain endpoint (tau = 1.000001).
       - Explicitly reports threshold_feasible, n_cal_locked, cal_FUR, test_FUR, unlock_coverage,
         unlocked_recall, target NLL, 15-bin ECE, and saves all-budget tp_final arrays (.npz) + JSONL!
  4. Planner & Baseline Fixes:
       - Blind_Cont_Adm6D freezes measured displacement immediately on imp_exhausted/done (explicit has_frozen).
       - BestBlind is frozen on Model-Selection Val (never selected on test!).
       - Twin Unload-vs-EqualHold shares bitwise-identical Stage-1 loading noise between Hold and Unload.
       - 2-Step Lookahead expanded to K2 = 12 with GPU-vectorized tick command generation & bf16 planner eval.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--coverage_mode", default="balanced", choices=["shared", "balanced"])
ap.add_argument("--mu_rail", type=float, default=0.35)
ap.add_argument("--num_calib_batches", type=int, default=8)
ap.add_argument("--num_val_batches", type=int, default=2, help="Model-selection val split (2 x 360 = 720 eps)")
ap.add_argument("--num_risk_calib_batches", type=int, default=6, help="Risk-calibration split (6 x 360 = 2,160 eps -> ~1,080 locked)")
ap.add_argument("--num_test_batches", type=int, default=4, help="Held-out test split (4 x 360 = 1,440 paired eps)")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--save_b3_ckpt", default="", help="Optional path to save frozen B3 ensemble checkpoint")
ap.add_argument("--load_b3_ckpt", default="", help="Optional path to load frozen B3 ensemble checkpoint (Matched DiD)")
ap.add_argument("--out_dir", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = False
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import isaaclab.sim as sim_utils
from isaacsim.core.prims import RigidPrim
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

CTRL_DT = 1.0 / 60.0
SUBSTEPS = 4
PHYS_DT = CTRL_DT / SUBSTEPS
L_CHAR = 0.14
F_CAP = 24.0
T_CAP = F_CAP * L_CHAR
F_SAFE = 32.0
T_SAFE = 4.48
W_SAFE_NORM = 32.0 / 24.0

# Exact 6-element isotropic proper octahedral rotation set (det = +1):
#   Columns = (R @ e_x, R @ e_y, R @ e_z)
#   Every single local axis (+X, +Y, +Z) maps to ALL 6 signed TCP axes {+X,-X,+Y,-Y,+Z,-Z} EXACTLY ONCE!
CUBIC_ROTS = [
    np.array([[+1.0,  0.0,  0.0], [ 0.0, +1.0,  0.0], [ 0.0,  0.0, +1.0]], dtype=np.float64),  # 0: (+X, +Y, +Z)
    np.array([[ 0.0,  0.0, -1.0], [ 0.0, -1.0,  0.0], [-1.0,  0.0,  0.0]], dtype=np.float64),  # 1: (-Z, -Y, -X)
    np.array([[ 0.0, +1.0,  0.0], [+1.0,  0.0,  0.0], [ 0.0,  0.0, -1.0]], dtype=np.float64),  # 2: (+Y, +X, -Z)
    np.array([[ 0.0, -1.0,  0.0], [ 0.0,  0.0, -1.0], [+1.0,  0.0,  0.0]], dtype=np.float64),  # 3: (+Z, -X, -Y)
    np.array([[-1.0,  0.0,  0.0], [ 0.0,  0.0, +1.0], [ 0.0, +1.0,  0.0]], dtype=np.float64),  # 4: (-X, +Z, +Y)
    np.array([[ 0.0,  0.0, +1.0], [-1.0,  0.0,  0.0], [ 0.0, -1.0,  0.0]], dtype=np.float64),  # 5: (-Y, -Z, +X)
]


def _verify_cubic_rots() -> None:
    for c_idx in range(3):
        seen = set()
        for r_idx, R in enumerate(CUBIC_ROTS):
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9), f"CUBIC_ROTS[{r_idx}] not orthogonal!"
            assert abs(np.linalg.det(R) - 1.0) < 1e-9, f"CUBIC_ROTS[{r_idx}] det != +1!"
            col = tuple(int(round(x)) for x in R[:, c_idx])
            seen.add(col)
        assert len(seen) == 6, f"Axis {c_idx} did not span all 6 signed axes: {seen}"


_verify_cubic_rots()


def _mat_rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg); c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


DIRS_12 = np.zeros((12, 6), dtype=np.float64)
for _i in range(6):
    DIRS_12[2 * _i, _i] = +1.0
    DIRS_12[2 * _i + 1, _i] = -1.0

TCP_MODE_NAMES = [
    "+X", "-X", "+Y", "-Y", "+Z", "-Z",
    "+Rx", "-Rx", "+Ry", "-Ry", "+Rz", "-Rz",
    "Door0_L", "Door0_R", "Door1_L", "Door1_R", "Door2_L", "Door2_R",
    "Door3_L", "Door3_R", "Door4_L", "Door4_R", "Door5_L", "Door5_R",
]


def map_local_mode_to_tcp_mode(local_mode: int, rot_id: int) -> int:
    R = CUBIC_ROTS[rot_id]
    if local_mode < 6:
        v = R @ DIRS_12[local_mode, :3]
        return int(np.argmax(DIRS_12[:6, :3] @ v))
    if local_mode < 12:
        v = R @ DIRS_12[local_mode, 3:6]
        return 6 + int(np.argmax(DIRS_12[6:12, 3:6] @ v))
    side = 0 if local_mode == 12 else 1
    return 12 + rot_id * 2 + side


def get_tcp_mode_descriptor(tcp_mode: int) -> tuple[np.ndarray, float]:
    if tcp_mode < 12:
        return DIRS_12[tcp_mode].copy(), 0.0
    rot_id = (tcp_mode - 12) // 2
    side = (tcp_mode - 12) % 2
    R = CUBIC_ROTS[rot_id]
    pull_tcp = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rot_sgn = +1.0 if side == 0 else -1.0
    rot_tcp = R @ np.array([0.0, 0.0, rot_sgn], dtype=np.float64)
    d6 = np.concatenate([0.7071 * pull_tcp, 0.7071 * rot_tcp])
    return d6, (+1.0 if side == 0 else -1.0)


FAMILY_NAMES = ["Drawer", "Slider", "OffsetDoor", "RotaryKnob", "PushLatch"]
LOCAL_FAMILY_CANDIDATES = {
    0: [2, 3],        # Drawer: Pull +Y, Push -Y
    1: [0, 1],        # Slider: Slide +X, Slide -X
    2: [2, 12, 13],   # OffsetDoor: Pull +Y, Left-Hinge, Right-Hinge
    3: [8, 9, 3],     # RotaryKnob: Turn +Ry, Turn -Ry, Push -Y
    4: [3, 4, 6],     # PushLatch: Push -Y, Lift +Z, Tilt +Rx
}

# Unified 37-action catalog for BOTH shared and balanced (ZERO action-space confound!)
ACTIONS = []
for _d in range(12):
    ACTIONS.append({"name": f"GENTLE_{_d}", "g_des6": 12.0 * DIRS_12[_d], "ticks": 8, "kind": "gentle", "rot_id": -1})
for _d in range(12):
    ACTIONS.append({"name": f"FIRM_{_d}", "g_des6": 24.0 * DIRS_12[_d], "ticks": 12, "kind": "firm", "rot_id": -1})
for _rid in range(6):
    _R = CUBIC_ROTS[_rid]
    _fy = _R @ np.array([0.0, 11.0, 0.0])
    _tz_l = _R @ np.array([0.0, 0.0, +2.1 / L_CHAR])
    _tz_r = _R @ np.array([0.0, 0.0, -2.1 / L_CHAR])
    ACTIONS.append({"name": f"TD_{_rid}_L", "g_des6": np.concatenate([_fy, _tz_l]), "ticks": 10, "kind": "torque_disc", "rot_id": _rid})
    ACTIONS.append({"name": f"TD_{_rid}_R", "g_des6": np.concatenate([_fy, _tz_r]), "ticks": 10, "kind": "torque_disc", "rot_id": _rid})
ACT_UNLOAD = len(ACTIONS)  # 36
ACTIONS.append({"name": "UNLOAD", "g_des6": np.zeros(6, dtype=np.float64), "ticks": 7, "kind": "unload", "rot_id": -1})
NUM_ACTIONS = len(ACTIONS)  # 37
ACTIONS_G_DES_NP = np.array([a["g_des6"] for a in ACTIONS], dtype=np.float32)  # (37, 6)
ACTIONS_TICKS_NP = np.array([a["ticks"] for a in ACTIONS], dtype=np.int64)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[:, 0], -q[:, 1], -q[:, 2], -q[:, 3]], dim=1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[:, 1:4]
    t = 2.0 * torch.cross(qv, v, dim=1)
    return v + q[:, 0:1] * t + torch.cross(qv, t, dim=1)


def quat_wxyz_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    sign = torch.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    q = q * sign
    v = q[:, 1:4]
    vn = torch.linalg.norm(v, dim=1, keepdim=True)
    w = torch.clamp(q[:, 0:1], -1.0, 1.0)
    ang = 2.0 * torch.atan2(vn, w)
    sc = torch.where(vn > 1e-7, ang / torch.clamp(vn, min=1e-7), 2.0 * torch.ones_like(vn))
    return v * sc


class AsyncStatefulPhysXArena:
    """360 parallel real 240 Hz GPU PhysX 5 mechanisms: 5 families x 6 rotations x 12 balanced local slots."""

    def __init__(self, coverage_mode: str, device: torch.device, seed: int = 2026):
        self.coverage_mode = coverage_mode
        self.device = device
        self.n_envs = 360  # 5 families x 6 rotations x 12 slots/cell -> ZERO rot x mode coupling!
        # UNIFIED 24 modes / 73 hypotheses / 37 actions for BOTH shared and balanced!
        self.num_modes = 24
        self.num_hyp = 73
        self.hyp_rigid = 72
        self.target_locked = 24
        self.active_action_ids = list(range(NUM_ACTIONS))
        self.actions_g_des_t = torch.tensor(ACTIONS_G_DES_NP, device=device, dtype=torch.float32)

        rng_init = np.random.default_rng(seed + 777)
        sim_cfg = sim_utils.SimulationCfg(
            dt=PHYS_DT,
            render_interval=SUBSTEPS,
            gravity=(0.0, 0.0, 0.0),
            device=str(device),
            physx=sim_utils.PhysxCfg(
                solver_type=1,
                min_position_iteration_count=10,
                min_velocity_iteration_count=2,
            ),
        )
        self.sim = sim_utils.SimulationContext(sim_cfg)
        self.stage = self.sim.stage

        self.base_pos = np.zeros((self.n_envs, 3), dtype=np.float64)
        self.env_world_yaw = rng_init.uniform(0.0, 2.0 * math.pi, size=self.n_envs)
        self.env_rot_id = np.zeros(self.n_envs, dtype=np.int64)
        self.env_family = np.zeros(self.n_envs, dtype=np.int64)
        self.env_local_mode = np.zeros(self.n_envs, dtype=np.int64)
        self.env_tcp_mode = np.zeros(self.n_envs, dtype=np.int64)
        self.env_tcp_cands: list[list[int]] = []
        self.env_r_hinge = np.zeros(self.n_envs, dtype=np.float64)
        self.env_joint_kind = np.zeros(self.n_envs, dtype=np.int64)
        self.env_axis_obj = np.zeros((self.n_envs, 3), dtype=np.float64)
        self.env_hinge_obj = np.zeros((self.n_envs, 3), dtype=np.float64)

        self.base_quat_tcp_world = np.zeros((self.n_envs, 4), dtype=np.float64)
        self.base_quat_obj_world = np.zeros((self.n_envs, 4), dtype=np.float64)
        self.quat_obj_in_tcp = np.zeros((self.n_envs, 4), dtype=np.float64)

        # EXACT CROSS-PRODUCT: every (fam, rot_slot) has 12 slots uniformly spanning ALL legal local modes & radii!
        radii = [0.05, 0.10, 0.20, 0.35]
        env_idx = 0
        for fam in range(5):
            cands_loc = LOCAL_FAMILY_CANDIDATES[fam]
            for rot_slot in range(6):
                rot_id = 0 if coverage_mode == "shared" else rot_slot
                for s in range(12):
                    self.env_family[env_idx] = fam
                    self.env_rot_id[env_idx] = rot_id
                    if fam == 2:
                        # 4 x Pull +Y (r=0), 4 x Left-Hinge (all 4 radii), 4 x Right-Hinge (all 4 radii)
                        if s < 4:
                            loc_m, r_h = 2, 0.0
                        elif s < 8:
                            loc_m, r_h = 12, radii[s - 4]
                        else:
                            loc_m, r_h = 13, radii[s - 8]
                    else:
                        # 12 is divisible by both 2 and 3 -> exact uniform coverage inside EVERY (fam, rot_id)!
                        loc_m, r_h = cands_loc[s % len(cands_loc)], 0.0
                    self.env_local_mode[env_idx] = loc_m
                    self.env_tcp_mode[env_idx] = map_local_mode_to_tcp_mode(loc_m, rot_id)
                    self.env_tcp_cands.append([map_local_mode_to_tcp_mode(cm, rot_id) for cm in cands_loc])
                    self.env_r_hinge[env_idx] = r_h
                    env_idx += 1
        assert env_idx == self.n_envs

        # Automated P0 verification: zero (family, rot_id) deterministic mode collapse!
        self.cond_freq_table = self._audit_conditional_frequencies()

        axis_letters = ["X", "Y", "Z"]
        axis_vecs = np.eye(3, dtype=np.float64)
        for i in range(self.n_envs):
            loc_m = int(self.env_local_mode[i])
            r_h = float(self.env_r_hinge[i])
            R_w_tcp = _mat_rot_z(math.degrees(float(self.env_world_yaw[i])))
            R_tcp_obj = CUBIC_ROTS[int(self.env_rot_id[i])]
            R_w_obj = R_w_tcp @ R_tcp_obj
            q_w_tcp = rotmat_to_quat_wxyz(R_w_tcp)
            q_w_obj = rotmat_to_quat_wxyz(R_w_obj)
            q_tcp_obj = rotmat_to_quat_wxyz(R_tcp_obj)
            self.base_quat_tcp_world[i] = q_w_tcp
            self.base_quat_obj_world[i] = q_w_obj
            self.quat_obj_in_tcp[i] = q_tcp_obj
            q_usd = Gf.Quatf(float(q_w_obj[0]), float(q_w_obj[1]), float(q_w_obj[2]), float(q_w_obj[3]))

            gx = (i % 20) * 1.20
            gy = (i // 20) * 1.20
            gz = 0.50
            self.base_pos[i] = [gx, gy, gz]

            root_p = f"/World/Env_{i:03d}"
            UsdGeom.Xform.Define(self.stage, root_p)

            h_path = f"{root_p}/Housing"
            h_xf = UsdGeom.Xform.Define(self.stage, h_path)
            UsdGeom.Xformable(h_xf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(gx, gy, gz))
            UsdGeom.Xformable(h_xf.GetPrim()).AddOrientOp().Set(q_usd)
            rb_h = UsdPhysics.RigidBodyAPI.Apply(h_xf.GetPrim())
            rb_h.CreateRigidBodyEnabledAttr(True)
            rb_h.CreateKinematicEnabledAttr(True)

            c_path = f"{root_p}/Carriage"
            c_xf = UsdGeom.Xform.Define(self.stage, c_path)
            UsdGeom.Xformable(c_xf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(gx, gy, gz))
            UsdGeom.Xformable(c_xf.GetPrim()).AddOrientOp().Set(q_usd)
            box = UsdGeom.Cube.Define(self.stage, f"{c_path}/Geo")
            box.CreateSizeAttr(L_CHAR)
            rb = UsdPhysics.RigidBodyAPI.Apply(c_xf.GetPrim())
            rb.CreateRigidBodyEnabledAttr(True)
            ma = UsdPhysics.MassAPI.Apply(c_xf.GetPrim())
            ma.CreateMassAttr(1.5)
            I_nom = float(1.5 * L_CHAR * L_CHAR)
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(I_nom, I_nom, I_nom))
            prb = PhysxSchema.PhysxRigidBodyAPI.Apply(c_xf.GetPrim())
            prb.CreateLinearDampingAttr(0.15)
            prb.CreateAngularDampingAttr(0.15)

            if loc_m < 6:
                self.env_joint_kind[i] = 0
                ax_id = loc_m // 2
                sgn = +1.0 if (loc_m % 2 == 0) else -1.0
                self.env_axis_obj[i] = sgn * axis_vecs[ax_id]
                pj = UsdPhysics.PrismaticJoint.Define(self.stage, f"{root_p}/Joint")
                pj.CreateAxisAttr(axis_letters[ax_id])
                lo, hi = (0.0, 0.08) if sgn > 0 else (-0.08, 0.0)
                pj.CreateLowerLimitAttr(lo); pj.CreateUpperLimitAttr(hi)
                pj.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0)); pj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
                pj.CreateBody0Rel().SetTargets([Sdf.Path(h_path)]); pj.CreateBody1Rel().SetTargets([Sdf.Path(c_path)])
            elif loc_m < 12:
                self.env_joint_kind[i] = 1
                ax_id = (loc_m - 6) // 2
                sgn = +1.0 if ((loc_m - 6) % 2 == 0) else -1.0
                self.env_axis_obj[i] = sgn * axis_vecs[ax_id]
                rj = UsdPhysics.RevoluteJoint.Define(self.stage, f"{root_p}/Joint")
                rj.CreateAxisAttr(axis_letters[ax_id])
                lo, hi = (0.0, 32.0) if sgn > 0 else (-32.0, 0.0)
                rj.CreateLowerLimitAttr(lo); rj.CreateUpperLimitAttr(hi)
                rj.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0)); rj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
                rj.CreateBody0Rel().SetTargets([Sdf.Path(h_path)]); rj.CreateBody1Rel().SetTargets([Sdf.Path(c_path)])
            else:
                self.env_joint_kind[i] = 2
                sgn = +1.0 if loc_m == 12 else -1.0
                hx_loc = -r_h if loc_m == 12 else +r_h
                self.env_axis_obj[i] = np.array([0.0, 0.0, sgn], dtype=np.float64)
                self.env_hinge_obj[i] = np.array([hx_loc, 0.0, 0.0], dtype=np.float64)
                rj = UsdPhysics.RevoluteJoint.Define(self.stage, f"{root_p}/Joint")
                rj.CreateAxisAttr("Z")
                lo, hi = (0.0, 35.0) if sgn > 0 else (-35.0, 0.0)
                rj.CreateLowerLimitAttr(lo); rj.CreateUpperLimitAttr(hi)
                rj.CreateLocalPos0Attr(Gf.Vec3f(hx_loc, 0.0, 0.0)); rj.CreateLocalPos1Attr(Gf.Vec3f(hx_loc, 0.0, 0.0))
                rj.CreateBody0Rel().SetTargets([Sdf.Path(h_path)]); rj.CreateBody1Rel().SetTargets([Sdf.Path(c_path)])

        self.sim.reset()
        self.carr_view = RigidPrim("/World/Env_.*/Carriage", name="carriages")
        self.carr_view.initialize()
        self.all_indices = torch.arange(self.n_envs, device=self.device, dtype=torch.int32)
        self.all_indices_cpu = torch.arange(self.n_envs, dtype=torch.int32)

        self.base_pos_t = torch.tensor(self.base_pos, device=self.device, dtype=torch.float32)
        self.q_w_tcp_t = torch.tensor(self.base_quat_tcp_world, device=self.device, dtype=torch.float32)
        self.q_tcp_w_t = quat_conj(self.q_w_tcp_t)
        self.q_w_obj_t = torch.tensor(self.base_quat_obj_world, device=self.device, dtype=torch.float32)
        self.q_obj_w_t = quat_conj(self.q_w_obj_t)
        self.q_tcp_obj_t = torch.tensor(self.quat_obj_in_tcp, device=self.device, dtype=torch.float32)
        self.q_obj_tcp_t = quat_conj(self.q_tcp_obj_t)

        self.joint_kind_t = torch.tensor(self.env_joint_kind, device=self.device, dtype=torch.int64)
        self.axis_obj_t = torch.tensor(self.env_axis_obj, device=self.device, dtype=torch.float32)
        self.hinge_obj_t = torch.tensor(self.env_hinge_obj, device=self.device, dtype=torch.float32)
        self.r_hinge_t = torch.tensor(self.env_r_hinge, device=self.device, dtype=torch.float32)

        self.q_cmd6 = torch.zeros((self.n_envs, 6), device=self.device, dtype=torch.float32)
        self.g_prev_meas = torch.zeros((self.n_envs, 6), device=self.device, dtype=torch.float32)
        self.g_last_true = torch.zeros((self.n_envs, 6), device=self.device, dtype=torch.float32)
        self.tare_g = torch.zeros((self.n_envs, 6), device=self.device, dtype=torch.float32)

    def _audit_conditional_frequencies(self) -> dict:
        table = {}
        rots = [0] if self.coverage_mode == "shared" else list(range(6))
        for fam in range(5):
            fn = FAMILY_NAMES[fam]
            table[fn] = {}
            exp_k = len(LOCAL_FAMILY_CANDIDATES[fam])
            for rid in rots:
                m = (self.env_family == fam) & (self.env_rot_id == rid)
                vals, cnts = np.unique(self.env_tcp_mode[m], return_counts=True)
                assert len(vals) == exp_k, f"Coupling bug in ({fn}, rot{rid}): got {vals}"
                assert len(set(cnts.tolist())) == 1, f"Non-uniform counts in ({fn}, rot{rid}): {cnts}"
                table[fn][f"rot{rid}"] = {TCP_MODE_NAMES[int(v)]: int(c) for v, c in zip(vals, cnts)}
        marg = np.bincount(self.env_tcp_mode, minlength=24)
        if self.coverage_mode == "balanced":
            assert np.all(marg[:6] == 40), f"Prismatic imbalance: {marg[:6]}"
            assert np.all(marg[6:12] == 12), f"Revolute imbalance: {marg[6:12]}"
            assert np.all(marg[12:24] == 4), f"Door imbalance: {marg[12:24]}"
        print(f"[P0 COUPLING & ISOTROPY AUDIT PASS | {self.coverage_mode}] mode_counts={marg.tolist()}", flush=True)
        return {"by_family_rot": table, "marginal_counts": {TCP_MODE_NAMES[m]: int(marg[m]) for m in range(24)}}

    def reset_episode(self, params: dict[str, np.ndarray], tare_np: np.ndarray) -> None:
        masses = params["masses"]
        m_t = torch.tensor(masses, device=self.device, dtype=torch.float32)
        self.carr_view.set_masses(m_t)
        diag9 = torch.zeros((self.n_envs, 9), dtype=torch.float32)
        inert_cpu = torch.tensor(masses * (L_CHAR * L_CHAR), dtype=torch.float32)
        diag9[:, 0] = inert_cpu; diag9[:, 4] = inert_cpu; diag9[:, 8] = inert_cpu
        self.carr_view._physics_view.set_inertias(diag9, indices=self.all_indices_cpu)

        self.carr_view.set_world_poses(positions=self.base_pos_t, orientations=self.q_w_obj_t)
        self.carr_view.set_velocities(torch.zeros((self.n_envs, 6), device=self.device, dtype=torch.float32))
        self.sim.step(render=False)

        self.q_cmd6.zero_()
        self.g_last_true.zero_()
        self.tare_g = torch.tensor(tare_np, device=self.device, dtype=torch.float32)
        self.g_prev_meas = self.tare_g.clone()

        self.ep_regime = torch.tensor(params["regime"], device=self.device, dtype=torch.int64)
        self.ep_fs = torch.tensor(params["f_stiction"], device=self.device, dtype=torch.float32)
        self.ep_fc = 0.75 * self.ep_fs
        self.ep_bv = torch.tensor(params["b_visc"], device=self.device, dtype=torch.float32)
        self.ep_klatch = torch.tensor(params["k_latch"], device=self.device, dtype=torch.float32)
        self.ep_kw = torch.tensor(params["k_wrist"], device=self.device, dtype=torch.float32)
        self.ep_bw = 2.0 * 0.80 * torch.sqrt(self.ep_kw * 1.5)
        self.ep_kh = torch.tensor(params["k_handle"], device=self.device, dtype=torch.float32)
        self.ep_m = m_t
        self.ep_mu_rail = float(params["mu_rail"])

    def get_tcp_delta6_vel6(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_cur, q_cur = self.carr_view.get_world_poses()
        dp_tcp = quat_rotate(self.q_tcp_w_t, p_cur - self.base_pos_t)
        q_rel_w = quat_mul(q_cur, self.q_obj_w_t)
        dth_w = quat_wxyz_to_rotvec(q_rel_w)
        dth_tcp = quat_rotate(self.q_tcp_w_t, dth_w)
        q_rel_obj = quat_mul(self.q_obj_w_t, q_cur)

        v6_w = self.carr_view.get_velocities()
        v_tcp = quat_rotate(self.q_tcp_w_t, v6_w[:, :3])
        w_tcp = quat_rotate(self.q_tcp_w_t, v6_w[:, 3:6])
        return torch.cat([dp_tcp, L_CHAR * dth_tcp], dim=1), torch.cat([v_tcp, L_CHAR * w_tcp], dim=1), q_rel_obj

    def measure_noisy_state(self, noise_lin: np.ndarray, noise_rot: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        delta6, vel6, _ = self.get_tcp_delta6_vel6()
        d_el = self.g_last_true / self.ep_kh[:, None]
        noise_d = torch.tensor(np.concatenate([noise_lin, noise_rot], axis=1), device=self.device, dtype=torch.float32)
        return delta6 + d_el + noise_d, vel6

    def step_control_tick_strict(
        self,
        g_des6_tcp: torch.Tensor,
        active: torch.Tensor,
        rem_imp_t: torch.Tensor,
        ft_noise_t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        N = self.n_envs
        K_GAIN = 3400.0
        STEP_MAX = 0.0032

        delta6_pre, _, _ = self.get_tcp_delta6_vel6()
        df_vec = g_des6_tcp - self.g_prev_meas
        dq_step = df_vec / K_GAIN
        step_norm = torch.linalg.norm(dq_step, dim=1, keepdim=True)
        dq_step = dq_step * torch.clamp(STEP_MAX / torch.clamp(step_norm, min=1e-9), max=1.0)
        self.q_cmd6 = torch.where(active[:, None], self.q_cmd6 + dq_step, delta6_pre)

        peak_f = torch.zeros(N, device=self.device, dtype=torch.float32)
        peak_t = torch.zeros(N, device=self.device, dtype=torch.float32)
        peak_w = torch.zeros(N, device=self.device, dtype=torch.float32)
        imp_lin = torch.zeros(N, device=self.device, dtype=torch.float32)
        imp_ang = torch.zeros(N, device=self.device, dtype=torch.float32)
        imp_gen = torch.zeros(N, device=self.device, dtype=torch.float32)
        mech_work = torch.zeros(N, device=self.device, dtype=torch.float32)
        imp_exhausted = torch.zeros(N, device=self.device, dtype=torch.bool)
        g_arm_last = torch.zeros((N, 6), device=self.device, dtype=torch.float32)

        is_pris = self.joint_kind_t == 0
        is_crev = self.joint_kind_t == 1
        is_door = self.joint_kind_t == 2
        is_rigid_lk = self.ep_regime == 3
        is_elast_lk = self.ep_regime == 2

        for _ in range(SUBSTEPS):
            delta6_tcp, vel6_tcp, q_rel_obj = self.get_tcp_delta6_vel6()
            g_arm_raw = self.ep_kw[:, None] * (self.q_cmd6 - delta6_tcp) - self.ep_bw[:, None] * vel6_tcp
            g_norm_raw = torch.linalg.norm(g_arm_raw, dim=1)
            sub_imp_need = g_norm_raw * PHYS_DT
            can_apply = active & ((imp_gen + sub_imp_need) <= rem_imp_t)
            imp_exhausted = imp_exhausted | (active & (~can_apply))

            rem_left = torch.clamp(rem_imp_t - imp_gen, min=0.0)
            scale_cap = torch.where(
                active & (~can_apply) & (sub_imp_need > 1e-9),
                torch.clamp(rem_left / torch.clamp(sub_imp_need, min=1e-9), 0.0, 1.0),
                torch.where(can_apply, torch.ones_like(rem_left), torch.zeros_like(rem_left)),
            )
            g_arm_tcp = g_arm_raw * scale_cap[:, None]
            g_arm_last = g_arm_tcp

            f_obj = quat_rotate(self.q_obj_tcp_t, g_arm_tcp[:, :3])
            t_obj = L_CHAR * quat_rotate(self.q_obj_tcp_t, g_arm_tcp[:, 3:6])
            dp_obj = quat_rotate(self.q_obj_tcp_t, delta6_tcp[:, :3])
            dth_obj = quat_rotate(self.q_obj_tcp_t, delta6_tcp[:, 3:6] / L_CHAR)
            v_obj = quat_rotate(self.q_obj_tcp_t, vel6_tcp[:, :3])
            w_obj = quat_rotate(self.q_obj_tcp_t, vel6_tcp[:, 3:6] / L_CHAR)

            q_p = torch.sum(dp_obj * self.axis_obj_t, dim=1)
            v_p = torch.sum(v_obj * self.axis_obj_t, dim=1)
            d_p = torch.sum(f_obj * self.axis_obj_t, dim=1)
            g_obj6 = torch.cat([f_obj, t_obj / L_CHAR], dim=1)
            g_perp_p = torch.linalg.norm(g_obj6 - d_p[:, None] * torch.cat([self.axis_obj_t, torch.zeros_like(self.axis_obj_t)], dim=1), dim=1)

            q_c = L_CHAR * torch.sum(dth_obj * self.axis_obj_t, dim=1)
            v_c = L_CHAR * torch.sum(w_obj * self.axis_obj_t, dim=1)
            d_c = torch.sum((t_obj / L_CHAR) * self.axis_obj_t, dim=1)
            g_perp_c = torch.linalg.norm(g_obj6 - d_c[:, None] * torch.cat([torch.zeros_like(self.axis_obj_t), self.axis_obj_t], dim=1), dim=1)

            r_arm_cur = quat_rotate(q_rel_obj, -self.hinge_obj_t)
            r_eff = torch.clamp(self.r_hinge_t, min=L_CHAR)
            dth_z_s = torch.sum(dth_obj * self.axis_obj_t, dim=1)
            w_z_s = torch.sum(w_obj * self.axis_obj_t, dim=1)
            q_d = r_eff * dth_z_s
            v_d = r_eff * w_z_s
            tau_hinge = torch.sum((torch.cross(r_arm_cur, f_obj, dim=1) + t_obj) * self.axis_obj_t, dim=1)
            d_d = tau_hinge / r_eff
            r_unit = r_arm_cur / torch.clamp(torch.linalg.norm(r_arm_cur, dim=1, keepdim=True), min=1e-6)
            f_rad_mag = torch.sum(f_obj * r_unit, dim=1)
            f_ax_z = f_obj[:, 2]
            t_oop_sq = (t_obj[:, 0] ** 2 + t_obj[:, 1] ** 2) / (L_CHAR * L_CHAR)
            g_perp_d = torch.sqrt(f_rad_mag * f_rad_mag + f_ax_z * f_ax_z + t_oop_sq + 1e-12)

            q_j = torch.where(is_pris, q_p, torch.where(is_crev, q_c, q_d))
            v_j = torch.where(is_pris, v_p, torch.where(is_crev, v_c, v_d))
            d_j = torch.where(is_pris, d_p, torch.where(is_crev, d_c, d_d))
            g_perp = torch.where(is_pris, g_perp_p, torch.where(is_crev, g_perp_c, g_perp_d))

            fs_eff = self.ep_fs + self.ep_mu_rail * g_perp
            fc_eff = self.ep_fc + self.ep_mu_rail * g_perp
            moving = torch.abs(v_j) > 0.0025
            stiction_hold = (~moving) & (torch.abs(d_j) <= fs_eff)
            f_kin = (fc_eff + (fs_eff - fc_eff) * torch.exp(-((v_j / 0.015) ** 2))) * torch.tanh(v_j / 0.003)
            f_visc = torch.minimum(self.ep_bv * torch.abs(v_j), 0.45 * self.ep_m * torch.abs(v_j) / PHYS_DT) * torch.sign(v_j)
            f_res_unlk = torch.where(stiction_hold, d_j + 0.45 * self.ep_m * v_j / PHYS_DT, f_kin + f_visc)
            f_spring = self.ep_klatch * q_j + 24.0 * v_j + torch.where(q_j > 0.016, 6000.0 * (q_j - 0.016), torch.zeros_like(q_j))
            f_res_rigid = d_j + 0.55 * self.ep_m * v_j / PHYS_DT
            f_res = torch.where(is_rigid_lk, f_res_rigid, torch.where(is_elast_lk, f_spring, f_res_unlk))

            f_net_obj = f_obj - torch.where(is_pris[:, None], f_res[:, None] * self.axis_obj_t, torch.zeros_like(f_obj))
            t_net_obj = t_obj - torch.where(is_crev[:, None], (L_CHAR * f_res)[:, None] * self.axis_obj_t, torch.zeros_like(t_obj)) \
                              - torch.where(is_door[:, None], (r_eff * f_res)[:, None] * self.axis_obj_t, torch.zeros_like(t_obj))

            f_w = quat_rotate(self.q_w_obj_t, f_net_obj).contiguous()
            t_w = quat_rotate(self.q_w_obj_t, t_net_obj).contiguous()
            f_w = torch.where(active[:, None], f_w, torch.zeros_like(f_w))
            t_w = torch.where(active[:, None], t_w, torch.zeros_like(t_w))
            p_cur_now = self.carr_view.get_world_poses()[0].contiguous()
            self.carr_view._physics_view.apply_forces_and_torques_at_position(
                force_data=f_w, torque_data=t_w, position_data=p_cur_now, indices=self.all_indices, is_global=True
            )
            self.sim.step(render=False)

            f_norm = torch.linalg.norm(g_arm_tcp[:, :3], dim=1)
            t_norm = L_CHAR * torch.linalg.norm(g_arm_tcp[:, 3:6], dim=1)
            g_norm = torch.linalg.norm(g_arm_tcp, dim=1)
            peak_f = torch.maximum(peak_f, f_norm)
            peak_t = torch.maximum(peak_t, t_norm)
            peak_w = torch.maximum(peak_w, g_norm / F_CAP)
            imp_lin = imp_lin + f_norm * PHYS_DT
            imp_ang = imp_ang + t_norm * PHYS_DT
            imp_gen = imp_gen + g_norm * PHYS_DT
            mech_work = mech_work + torch.abs(torch.sum(g_arm_tcp * vel6_tcp, dim=1)) * PHYS_DT

        self.g_last_true = torch.where(active[:, None], g_arm_last, self.g_last_true)
        self.g_prev_meas = torch.where(active[:, None], g_arm_last + self.tare_g + ft_noise_t, self.g_prev_meas)

        return {
            "peak_f": peak_f, "peak_t": peak_t, "peak_w": peak_w,
            "imp_lin": imp_lin, "imp_ang": imp_ang, "imp_gen": imp_gen,
            "mech_work": mech_work, "imp_exhausted": imp_exhausted,
        }


def sample_episode_params(arena: AsyncStatefulPhysXArena, mu_rail: float, rng: np.random.Generator) -> dict[str, np.ndarray]:
    N = arena.n_envs
    regime = rng.integers(0, 4, size=N)
    f_stiction = np.zeros(N, dtype=np.float64)
    b_visc = np.zeros(N, dtype=np.float64)
    k_latch = np.zeros(N, dtype=np.float64)
    for i in range(N):
        r = int(regime[i])
        if r == 0:
            f_stiction[i] = rng.uniform(3.5, 9.0); b_visc[i] = rng.uniform(12.0, 45.0)
        elif r == 1:
            if rng.random() < 0.5:
                f_stiction[i] = rng.uniform(16.5, 22.0); b_visc[i] = rng.uniform(45.0, 95.0)
            else:
                f_stiction[i] = rng.uniform(5.0, 10.5); b_visc[i] = rng.uniform(240.0, 420.0)
        elif r == 2:
            f_stiction[i] = 1.0; b_visc[i] = 18.0; k_latch[i] = rng.uniform(1500.0, 3200.0)
        else:
            f_stiction[i] = 100.0; b_visc[i] = 100.0
    h_gt = np.where(regime == 3, arena.hyp_rigid, arena.env_tcp_mode * 3 + regime)
    target_gt = np.where(regime >= 2, arena.target_locked, arena.env_tcp_mode)
    tare_np = rng.normal(0.0, 0.20, size=(N, 6))
    return {
        "regime": regime, "f_stiction": f_stiction, "b_visc": b_visc, "k_latch": k_latch,
        "k_wrist": rng.uniform(1600.0, 3200.0, size=N), "k_handle": rng.uniform(18000.0, 35000.0, size=N),
        "masses": rng.uniform(0.8, 3.5, size=N), "mu_rail": mu_rail,
        "h_gt": h_gt, "target_gt": target_gt, "tare_np": tare_np,
    }


def run_batch_independence_regression_test(arena: AsyncStatefulPhysXArena, mu_rail: float, seed: int) -> float:
    rng = np.random.default_rng(seed + 4242)
    params = sample_episode_params(arena, mu_rail, rng)
    N = arena.n_envs
    T = 27
    ft_n = rng.normal(0.0, 0.30, size=(T, N, 6)).astype(np.float32)
    d_nl = rng.normal(0.0, 0.00035, size=(T, N, 3)).astype(np.float32)
    d_nr = rng.normal(0.0, math.radians(0.45) * L_CHAR, size=(T, N, 3)).astype(np.float32)
    seq0 = [2] * 8 + [ACT_UNLOAD] * 7 + [14] * 12

    def _run(mix_others: bool) -> tuple[np.ndarray, float]:
        arena.reset_episode(params, params["tare_np"])
        rem_imp = torch.full((N,), 50.0, device=arena.device, dtype=torch.float32)
        imp0 = 0.0
        traj0 = []
        r_oth = np.random.default_rng(seed + 9999)
        for t in range(T):
            g_des = np.zeros((N, 6), dtype=np.float32)
            act = np.zeros(N, dtype=bool)
            act[0] = True
            g_des[0] = ACTIONS[seq0[t]]["g_des6"]
            if mix_others:
                act[1:] = True
                g_des[1:] = ACTIONS_G_DES_NP[r_oth.choice(arena.active_action_ids, size=N - 1)]
            st = arena.step_control_tick_strict(
                torch.tensor(g_des, device=arena.device),
                torch.tensor(act, device=arena.device),
                rem_imp,
                torch.tensor(ft_n[t], device=arena.device),
            )
            rem_imp = rem_imp - st["imp_gen"]
            imp0 += float(st["imp_gen"][0].item())
            d_obs, _ = arena.measure_noisy_state(d_nl[t], d_nr[t])
            traj0.append(d_obs[0].detach().cpu().numpy())
        return np.array(traj0), imp0

    tr_iso, imp_iso = _run(mix_others=False)
    tr_mix, imp_mix = _run(mix_others=True)
    max_diff = float(max(np.max(np.abs(tr_iso - tr_mix)), abs(imp_iso - imp_mix)))
    assert max_diff < 1e-4, f"BATCH INDEPENDENCE REGRESSION FAILED: max_diff={max_diff}"
    print(f"[P0 REGRESSION TEST PASS] Single-env vs {N-1}-mixed-batch max diff = {max_diff:.2e} (< 1e-4)!", flush=True)
    return max_diff


def build_hyp_act_descriptors() -> tuple[np.ndarray, np.ndarray]:
    hf = np.zeros((73, 11), dtype=np.float32)
    for m in range(24):
        d6, is_door = get_tcp_mode_descriptor(m)
        for r in range(3):
            hf[m * 3 + r, :6] = d6
            hf[m * 3 + r, 6] = is_door
            hf[m * 3 + r, 7 + r] = 1.0
    hf[72, 10] = 1.0

    af = np.zeros((NUM_ACTIONS, 8), dtype=np.float32)
    for ai, a in enumerate(ACTIONS):
        af[ai, :6] = a["g_des6"] / 24.0
        af[ai, 6] = a["ticks"] / 12.0
        af[ai, 7] = 1.0 if a["kind"] == "unload" else 0.0
    return hf, af


class _SingleObsMLP(nn.Module):
    def __init__(self, in_dim: int, y_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 176),
            nn.SiLU(),
            nn.Linear(176, 176),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(176, y_dim)
        self.logvar_head = nn.Linear(176, y_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x)
        return self.mu_head(z), torch.clamp(self.logvar_head(z), min=-5.0, max=2.5)


class HistoryConditionedEnsembleObsModel(nn.Module):
    """5-Member Physics-Structured History-Conditioned Observation Model p_theta(y | h, a, d, v, g, q_cmd, dt)."""

    def __init__(self, hyp_feat_np: np.ndarray, act_feat_np: np.ndarray, n_ens: int = 5, y_dim: int = 12):
        super().__init__()
        self.register_buffer("hyp_feat", torch.tensor(hyp_feat_np, dtype=torch.float32))
        self.register_buffer("act_feat", torch.tensor(act_feat_np, dtype=torch.float32))
        self.members = nn.ModuleList([_SingleObsMLP(46, y_dim) for _ in range(n_ens)])
        self.beta_temp = 0.25

    def _build_x(self, h_idx: torch.Tensor, a_idx: torch.Tensor, state_ctx: torch.Tensor) -> torch.Tensor:
        hf = self.hyp_feat[h_idx]
        af = self.act_feat[a_idx]
        align = torch.sum(hf[:, :6] * af[:, :6], dim=-1, keepdim=True)
        d_proj = torch.sum(hf[:, :6] * state_ctx[:, :6], dim=-1, keepdim=True)
        return torch.cat([hf, af, state_ctx, align, d_proj], dim=-1)

    def forward(self, h_idx: torch.Tensor, a_idx: torch.Tensor, state_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._build_x(h_idx, a_idx, state_ctx)
        mus, vars_ = [], []
        for m in self.members:
            mu_i, lv_i = m(x)
            mus.append(mu_i); vars_.append(torch.exp(lv_i))
        mu_st = torch.stack(mus, dim=0)
        var_st = torch.stack(vars_, dim=0)
        mu_ens = mu_st.mean(dim=0)
        var_tot = var_st.mean(dim=0) + ((mu_st - mu_ens.unsqueeze(0)) ** 2).mean(dim=0) + 1e-4
        return mu_ens, torch.log(var_tot)


def run_async_calibration_collect(
    arena: AsyncStatefulPhysXArena,
    mu_rail: float,
    num_calib_batches: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict, np.ndarray, dict]:
    """Collect episode-tagged async stateful transitions + paired-noise 4-classifier Twin Audit."""
    rng = np.random.default_rng(seed + 55555)
    N = arena.n_envs
    xs_h, xs_a, xs_ctx, ys, xs_ep = [], [], [], [], []
    mode_counts = np.zeros(arena.num_modes, dtype=np.float64)
    act_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
    twin_y, twin_load_disp, twin_load_ft, twin_hold_ft, twin_unload_ft = [], [], [], [], []

    for cb in range(num_calib_batches):
        params = sample_episode_params(arena, mu_rail, rng)
        ep_ids_batch = cb * N + np.arange(N, dtype=np.int64)
        for i in range(N):
            mode_counts[int(arena.env_tcp_mode[i])] += 1.0

        # Pre-sample SHARED Stage-1 loading noise so Hold and Unload are bitwise paired on Stage 1 (Astra P1 fix!)
        dl0 = rng.normal(0, 0.00035, (N, 3)); dr0 = rng.normal(0, math.radians(0.45)*L_CHAR, (N, 3))
        ft_stage1 = rng.normal(0, 0.30, (12, N, 6)).astype(np.float32)
        dl1 = rng.normal(0, 0.00035, (N, 3)); dr1 = rng.normal(0, math.radians(0.45)*L_CHAR, (N, 3))
        ft_stage2 = rng.normal(0, 0.30, (7, N, 6)).astype(np.float32)
        dl2 = rng.normal(0, 0.00035, (N, 3)); dr2 = rng.normal(0, math.radians(0.45)*L_CHAR, (N, 3))

        def _run_fixed_two_stage(second_is_unload: bool):
            arena.reset_episode(params, params["tare_np"])
            rem_imp = torch.full((N,), 100.0, device=arena.device, dtype=torch.float32)
            acts1 = np.zeros(N, dtype=np.int64)
            for i in range(N):
                tm = int(arena.env_tcp_mode[i])
                acts1[i] = (12 + tm) if tm < 12 else (12 + map_local_mode_to_tcp_mode(2, (tm - 12) // 2))
            d0, v0 = arena.measure_noisy_state(dl0, dr0)
            g0 = arena.g_prev_meas.clone(); q0 = arena.q_cmd6.clone()
            g_tgt1 = arena.actions_g_des_t[torch.tensor(acts1, device=arena.device, dtype=torch.long)]
            act_all = torch.ones(N, device=arena.device, dtype=torch.bool)
            for k in range(12):
                ramp = min(1.0, (k + 1) / 3.0)
                st = arena.step_control_tick_strict((1.0 - ramp) * g0 + ramp * g_tgt1, act_all, rem_imp, torch.tensor(ft_stage1[k], device=arena.device))
                rem_imp = rem_imp - st["imp_gen"]
            d1, v1 = arena.measure_noisy_state(dl1, dr1)
            g1 = arena.g_prev_meas.clone(); q1 = arena.q_cmd6.clone()

            if second_is_unload:
                ctx1 = torch.cat([d0*100.0, v0*10.0, g0/24.0, q0*100.0, torch.full((N, 1), 1.0, device=arena.device)], dim=1)
                y1 = torch.cat([(d1 - d0)*100.0, g1/24.0], dim=1)
                xs_h.append(params["h_gt"].copy()); xs_a.append(acts1.copy()); xs_ctx.append(ctx1.cpu().numpy())
                ys.append(y1.cpu().numpy()); xs_ep.append(ep_ids_batch.copy())
                for a_val in acts1: act_counts[int(a_val)] += 1

            g_tgt2 = torch.zeros_like(g_tgt1) if second_is_unload else g_tgt1
            for k in range(7):
                ramp = min(1.0, (k + 1) / 3.0)
                st = arena.step_control_tick_strict((1.0 - ramp) * g1 + ramp * g_tgt2, act_all, rem_imp, torch.tensor(ft_stage2[k], device=arena.device))
                rem_imp = rem_imp - st["imp_gen"]
            d2, _ = arena.measure_noisy_state(dl2, dr2)
            g2 = arena.g_prev_meas.clone()
            if second_is_unload:
                ctx2 = torch.cat([d1*100.0, v1*10.0, g1/24.0, q1*100.0, torch.full((N, 1), 7.0/12.0, device=arena.device)], dim=1)
                y2 = torch.cat([(d2 - d1)*100.0, g2/24.0], dim=1)
                xs_h.append(params["h_gt"].copy()); xs_a.append(np.full(N, ACT_UNLOAD, dtype=np.int64))
                xs_ctx.append(ctx2.cpu().numpy()); ys.append(y2.cpu().numpy()); xs_ep.append(ep_ids_batch.copy())
                act_counts[ACT_UNLOAD] += N
            return d1.cpu().numpy(), g1.cpu().numpy(), d2.cpu().numpy(), g2.cpu().numpy()

        d1_u, g1_u, d2_u, g2_u = _run_fixed_two_stage(second_is_unload=True)
        d1_h, g1_h, d2_h, g2_h = _run_fixed_two_stage(second_is_unload=False)
        assert float(np.max(np.abs(d1_u - d1_h))) < 1e-5, "Twin Stage-1 pairing violated!"
        for i in range(N):
            if params["regime"][i] in (1, 2):
                twin_y.append(1 if params["regime"][i] == 2 else 0)
                twin_load_disp.append([np.linalg.norm(d1_u[i]) * 1000.0])
                twin_load_ft.append([np.linalg.norm(d1_u[i]) * 1000.0, np.linalg.norm(g1_u[i]), float(np.dot(d1_u[i], g1_u[i]))])
                twin_hold_ft.append([np.linalg.norm(d1_h[i])*1000, np.linalg.norm(g1_h[i]), np.linalg.norm(d2_h[i])*1000, np.linalg.norm(d2_h[i]-d1_h[i])*1000, np.linalg.norm(g2_h[i])])
                twin_unload_ft.append([np.linalg.norm(d1_u[i])*1000, np.linalg.norm(g1_u[i]), np.linalg.norm(d2_u[i])*1000, np.linalg.norm(d2_u[i]-d1_u[i])*1000, np.linalg.norm(g2_u[i])])

        # Strictly ASYNCHRONOUS 60 Hz stateful transitions (3 sequences x 60 ticks per calib batch, GPU-vectorized!)
        for _ in range(3):
            arena.reset_episode(params, params["tare_np"])
            rem_imp = torch.full((N,), 100.0, device=arena.device, dtype=torch.float32)
            act_id = np.zeros(N, dtype=np.int64)
            ticks_left = np.zeros(N, dtype=np.int64)
            ticks_done = np.zeros(N, dtype=np.int64)
            d_st = torch.zeros((N, 6), device=arena.device)
            v_st = torch.zeros((N, 6), device=arena.device)
            g_st = torch.zeros((N, 6), device=arena.device)
            q_st = torch.zeros((N, 6), device=arena.device)
            has_started = np.zeros(N, dtype=bool)
            act_all = torch.ones(N, device=arena.device, dtype=torch.bool)

            for tick in range(60):
                d_cur, v_cur = arena.measure_noisy_state(rng.normal(0, 0.00035, (N, 3)), rng.normal(0, math.radians(0.45)*L_CHAR, (N, 3)))
                g_cur = arena.g_prev_meas.clone(); q_cur = arena.q_cmd6.clone()
                ready = np.where(ticks_left == 0)[0]
                if len(ready) > 0:
                    fin_m = [i for i in ready if has_started[i]]
                    if fin_m:
                        fm_t = torch.tensor(fin_m, device=arena.device, dtype=torch.long)
                        dt_t = torch.tensor(ticks_done[fin_m].astype(np.float32) / 12.0, device=arena.device).unsqueeze(1)
                        ctx_m = torch.cat([d_st[fm_t]*100.0, v_st[fm_t]*10.0, g_st[fm_t]/24.0, q_st[fm_t]*100.0, dt_t], dim=1)
                        y_m = torch.cat([(d_cur[fm_t] - d_st[fm_t])*100.0, g_cur[fm_t]/24.0], dim=1)
                        xs_h.append(params["h_gt"][fin_m].copy()); xs_a.append(act_id[fin_m].copy())
                        xs_ctx.append(ctx_m.cpu().numpy()); ys.append(y_m.cpu().numpy()); xs_ep.append(ep_ids_batch[fin_m].copy())
                        for a_val in act_id[fin_m]: act_counts[int(a_val)] += 1

                    for i in ready:
                        r_u = rng.random()
                        cands_i = arena.env_tcp_cands[i]
                        rot_i = int(arena.env_rot_id[i])
                        if has_started[i] and r_u < 0.22:
                            na = ACT_UNLOAD
                        elif r_u < 0.40 and arena.env_family[i] == 2:
                            na = 24 + rot_i * 2 + (0 if rng.random() < 0.5 else 1)
                        elif r_u < 0.72:
                            mc = int(rng.choice(cands_i))
                            d12 = map_local_mode_to_tcp_mode(2, rot_i) if mc >= 12 else mc
                            na = d12 if rng.random() < 0.35 else (12 + d12)
                        else:
                            na = int(rng.choice(arena.active_action_ids))
                        act_id[i] = na
                        ticks_left[i] = ACTIONS[na]["ticks"]
                        ticks_done[i] = 0
                        has_started[i] = True
                    r_t = torch.tensor(ready, device=arena.device, dtype=torch.long)
                    d_st[r_t] = d_cur[r_t]; v_st[r_t] = v_cur[r_t]; g_st[r_t] = g_cur[r_t]; q_st[r_t] = q_cur[r_t]

                # 100% GPU-vectorized tick target command (ZERO per-env .cpu() syncs!)
                ramp_t = torch.clamp(torch.tensor((ticks_done + 1).astype(np.float32) / 3.0, device=arena.device), max=1.0).unsqueeze(1)
                g_tgt_t = arena.actions_g_des_t[torch.tensor(act_id, device=arena.device, dtype=torch.long)]
                g_des_tick_t = (1.0 - ramp_t) * g_st + ramp_t * g_tgt_t
                ft_n = torch.tensor(rng.normal(0, 0.30, (N, 6)), device=arena.device, dtype=torch.float32)
                st = arena.step_control_tick_strict(g_des_tick_t, act_all, rem_imp, ft_n)
                rem_imp = rem_imp - st["imp_gen"]
                ticks_left -= 1
                ticks_done += 1

    ty = np.array(twin_y)
    half = len(ty) // 2
    twin_audit = {"n_twins_eval": int(len(ty) - half), "stage1_paired_noise": True}
    for cname, X_raw in [
        ("Load_Disp_Only", np.array(twin_load_disp)),
        ("Load_Full_FT", np.array(twin_load_ft)),
        ("Load_Plus_EqualHold", np.array(twin_hold_ft)),
        ("Load_Plus_Unload", np.array(twin_unload_ft)),
    ]:
        sc = StandardScaler().fit(X_raw[:half])
        clf = LogisticRegression(C=1.0).fit(sc.transform(X_raw[:half]), ty[:half])
        probs = clf.predict_proba(sc.transform(X_raw[half:]))[:, 1]
        auc = float(roc_auc_score(ty[half:], probs))
        acc = float(np.mean((probs >= 0.5) == ty[half:]))
        fur = float(np.mean((probs < 0.5)[ty[half:] == 1]))
        twin_audit[cname] = {"auroc": round(auc, 4), "acc": round(acc, 4), "false_unlock_rate": round(fur, 4)}
    print("[Twin Unload-vs-EqualHold Audit (Paired Stage-1 Noise)] " + " | ".join(
        f"{k}: AUC={v['auroc']:.3f} Acc={100*v['acc']:.1f}% FUR={100*v['false_unlock_rate']:.1f}%"
        for k, v in twin_audit.items() if isinstance(v, dict)
    ), flush=True)

    emp_mode_freq = mode_counts / max(float(np.sum(mode_counts)), 1.0)
    act_cov = {ACTIONS[a]["name"]: int(act_counts[a]) for a in range(NUM_ACTIONS)}
    min_act_c = int(np.min(act_counts))
    print(f"[Calibration Action Excitation] total_transitions={int(np.sum(act_counts))} | min_per_action={min_act_c} | max_per_action={int(np.max(act_counts))}", flush=True)
    data = {
        "h": np.concatenate(xs_h), "a": np.concatenate(xs_a),
        "ctx": np.concatenate(xs_ctx), "y": np.concatenate(ys),
        "ep_uid": np.concatenate(xs_ep),
    }
    return data, twin_audit, emp_mode_freq, act_cov


def train_and_calibrate_b3_ensemble(
    data: dict[str, np.ndarray],
    seed: int,
    device: torch.device,
) -> tuple[HistoryConditionedEnsembleObsModel, dict]:
    """Train 5-member B3 ensemble with STRICT EPISODE-LEVEL train/val split (Astra P1-2 fix!)."""
    t0 = time.monotonic()
    hf, af = build_hyp_act_descriptors()
    model = HistoryConditionedEnsembleObsModel(hf, af, n_ens=5, y_dim=12).to(device)

    ep_uids = data["ep_uid"]
    uniq_eps = np.unique(ep_uids)
    rng_s = np.random.default_rng(seed + 31415)
    perm_eps = rng_s.permutation(uniq_eps)
    n_ho_eps = max(1, int(round(0.15 * len(uniq_eps))))
    ho_ep_set = set(perm_eps[:n_ho_eps].tolist())
    is_ho = np.array([int(e) in ho_ep_set for e in ep_uids], dtype=bool)
    ho_idx = np.where(is_ho)[0]
    tr_idx = np.where(~is_ho)[0]
    assert len(set(ep_uids[tr_idx].tolist()) & set(ep_uids[ho_idx].tolist())) == 0, "Episode leakage in B3 split!"

    H_tr = torch.tensor(data["h"][tr_idx], device=device, dtype=torch.long)
    A_tr = torch.tensor(data["a"][tr_idx], device=device, dtype=torch.long)
    C_tr = torch.tensor(data["ctx"][tr_idx], device=device, dtype=torch.float32)
    Y_tr = torch.tensor(data["y"][tr_idx], device=device, dtype=torch.float32)

    H_ho = torch.tensor(data["h"][ho_idx], device=device, dtype=torch.long)
    A_ho = torch.tensor(data["a"][ho_idx], device=device, dtype=torch.long)
    C_ho = torch.tensor(data["ctx"][ho_idx], device=device, dtype=torch.float32)
    Y_ho = torch.tensor(data["y"][ho_idx], device=device, dtype=torch.float32)

    X_tr_all = model._build_x(H_tr, A_tr, C_tr)
    bs = 1024
    n_tr = len(H_tr)
    for m_idx, member in enumerate(model.members):
        opt = torch.optim.AdamW(member.parameters(), lr=3.0e-3, weight_decay=2e-4)
        g_m = torch.Generator(device=device).manual_seed(seed + 1000 + m_idx)
        sub_idx = torch.randint(0, n_tr, (n_tr,), generator=g_m, device=device)
        for _ in range(36):
            p = sub_idx[torch.randperm(n_tr, generator=g_m, device=device)]
            for st in range(0, n_tr, bs):
                idx = p[st:st + bs]
                mu, lv = member(X_tr_all[idx])
                loss = (0.5 * (lv + ((Y_tr[idx] - mu) ** 2) * torch.exp(-lv))).mean()
                opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        mu_ho, lv_ho = model(H_ho, A_ho, C_ho)
        ho_nll = float((0.5 * (lv_ho + ((Y_ho - mu_ho) ** 2) * torch.exp(-lv_ho))).mean().item())
        z_abs = torch.abs(Y_ho - mu_ho) * torch.exp(-0.5 * lv_ho)
        cov1 = float((z_abs <= 1.0).float().mean().item())
        cov2 = float((z_abs <= 2.0).float().mean().item())

        n_cal = min(2000, len(H_ho))
        h_grid = torch.arange(73, device=device, dtype=torch.long).unsqueeze(0).expand(n_cal, 73)
        a_grid = A_ho[:n_cal].unsqueeze(1).expand(n_cal, 73)
        c_grid = C_ho[:n_cal].unsqueeze(1).expand(n_cal, 73, 25)
        mu_g, lv_g = model(h_grid.reshape(-1), a_grid.reshape(-1), c_grid.reshape(-1, 25))
        mu_g = mu_g.view(n_cal, 73, 12); lv_g = lv_g.view(n_cal, 73, 12)
        raw_ll = -0.5 * torch.sum(lv_g + ((Y_ho[:n_cal].unsqueeze(1) - mu_g) ** 2) * torch.exp(-lv_g), dim=-1)
        best_beta, best_cnll = 0.25, 1e9
        for b_try in [0.15, 0.20, 0.25, 0.30, 0.35, 0.45]:
            lp = b_try * raw_ll
            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
            cnll = float(-lp[torch.arange(n_cal, device=device), H_ho[:n_cal]].mean().item())
            if cnll < best_cnll:
                best_cnll = cnll; best_beta = b_try
        model.beta_temp = best_beta

    stats = {
        "split_unit": "episode",
        "n_episodes_train": int(len(uniq_eps) - n_ho_eps),
        "n_episodes_heldout": int(n_ho_eps),
        "n_transitions_total": int(len(ep_uids)), "n_train": int(n_tr), "n_heldout": int(len(ho_idx)),
        "heldout_nll": round(ho_nll, 4), "z_cov_1sigma": round(cov1, 4), "z_cov_2sigma": round(cov2, 4),
        "calibrated_beta": best_beta, "train_time_s": round(time.monotonic() - t0, 1),
    }
    print(f"[B3 Ensemble Calibrated (Episode Split)] n={len(ep_uids)} ({len(uniq_eps)-n_ho_eps}/{n_ho_eps} eps) | ho_NLL={ho_nll:.3f} | 1sig/2sig={100*cov1:.1f}%/{100*cov2:.1f}% | beta={best_beta} ({stats['train_time_s']}s)", flush=True)
    return model, stats


def visual_prior_to_b3(q_vis: torch.Tensor, q_emp: torch.Tensor) -> torch.Tensor:
    """Astra Sec. 4.1 canonical interface mapping calibrated 24-D mode prior -> 73-D B3 initial belief."""
    if q_vis.ndim != 2 or q_vis.shape[1] != 24:
        raise ValueError(f"Expected [N, 24] TCP-mode priors, got {tuple(q_vis.shape)}")
    if not torch.isfinite(q_vis).all() or (q_vis < 0).any():
        raise ValueError("Invalid visual probabilities (NaN/Inf/negative)")
    if not torch.allclose(q_vis.sum(1), torch.ones_like(q_vis[:, 0]), atol=1e-4):
        raise ValueError("Unnormalized visual probabilities")
    q = 0.95 * q_vis + 0.05 * q_emp.unsqueeze(0)
    b = q.new_zeros((len(q), 73))
    b[:, :72] = 0.25 * q.repeat_interleave(3, dim=1)
    b[:, 72] = 0.25
    return b


def build_prior_batch(arena: AsyncStatefulPhysXArena, prior_mode: str, emp_mode_freq: np.ndarray, rng: np.random.Generator) -> torch.Tensor:
    N = arena.n_envs
    q_emp_t = torch.tensor(emp_mode_freq, device=arena.device, dtype=torch.float32)
    if prior_mode == "blind_emp":
        q_vis = q_emp_t.unsqueeze(0).expand(N, 24).clone()
        return visual_prior_to_b3(q_vis, q_emp_t)
    q_np = np.zeros((N, 24), dtype=np.float32)
    for i in range(N):
        if prior_mode == "geo":
            cands = arena.env_tcp_cands[i]
        else:
            oth_f = int(rng.choice([f for f in range(5) if f != int(arena.env_family[i])]))
            oth_r = 0 if arena.coverage_mode == "shared" else int(rng.integers(0, 6))
            cands = [map_local_mode_to_tcp_mode(cm, oth_r) for cm in LOCAL_FAMILY_CANDIDATES[oth_f]]
        for m in cands:
            q_np[i, m] = 1.0 / len(cands)
    return visual_prior_to_b3(torch.tensor(q_np, device=arena.device, dtype=torch.float32), q_emp_t)


def posterior_to_target_probs(post: torch.Tensor) -> torch.Tensor:
    N = post.shape[0]
    tp = torch.zeros((N, 25), device=post.device, dtype=torch.float32)
    p_modes = post[:, :72].view(N, 24, 3)
    tp[:, :24] = p_modes[:, :, 0] + p_modes[:, :, 1]
    tp[:, 24] = post[:, 72] + torch.sum(p_modes[:, :, 2], dim=1)
    return tp


@torch.no_grad()
def bayesian_update_subset(
    model: HistoryConditionedEnsembleObsModel,
    post: torch.Tensor,
    env_ids: np.ndarray,
    act_ids: np.ndarray,
    ctx_mat: torch.Tensor,
    y_mat: torch.Tensor,
) -> None:
    if len(env_ids) == 0:
        return
    device = post.device
    B = len(env_ids)
    H = 73
    a_t = torch.tensor(act_ids, device=device, dtype=torch.long)
    h_grid = torch.arange(H, device=device, dtype=torch.long).unsqueeze(0).expand(B, H)
    a_grid = a_t.unsqueeze(1).expand(B, H)
    c_grid = ctx_mat.unsqueeze(1).expand(B, H, 25)
    mu, lv = model(h_grid.reshape(-1), a_grid.reshape(-1), c_grid.reshape(-1, 25))
    mu = mu.view(B, H, 12); lv = lv.view(B, H, 12)
    ll = -0.5 * float(model.beta_temp) * torch.sum(lv + ((y_mat.unsqueeze(1) - mu) ** 2) * torch.exp(-lv), dim=-1)
    idx_t = torch.tensor(env_ids, device=device, dtype=torch.long)
    lp = torch.log(torch.clamp(post[idx_t], min=1e-12)) + ll
    lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
    post[idx_t] = torch.exp(lp)


@torch.inference_mode()
def select_2step_budget_aware_actions(
    arena: AsyncStatefulPhysXArena,
    model: HistoryConditionedEnsembleObsModel,
    post_sub: torch.Tensor,
    ctx_base_sub: torch.Tensor,
    rem_ticks_sub: np.ndarray,
    rem_imp_sub: np.ndarray,
    avail_lists: list[list[int]],
    crn_eps: torch.Tensor,
    fur_penalty: float = 0.25,
) -> np.ndarray:
    """GPU-Vectorized 2-Step Budget-Aware Risk-Constrained Approximate VOI Planner (K2 = 12, bf16 MLP)."""
    device = post_sub.device
    B = post_sub.shape[0]
    H = 73
    T_tgt = 25
    h_all = torch.arange(H, device=device, dtype=torch.long)
    tgt_all = torch.where(h_all == 72, 24, torch.where((h_all % 3) == 2, 24, h_all // 3))
    one_hot = torch.zeros((H, T_tgt), device=device, dtype=torch.float32)
    one_hot.scatter_(1, tgt_all.unsqueeze(1), 1.0)

    def _risk_utility(tp: torch.Tensor) -> torch.Tensor:
        p_lk = tp[..., 24:25]
        u_unlk = tp[..., :24] - fur_penalty * p_lk
        return torch.cat([u_unlk, p_lk], dim=-1).max(dim=-1).values

    beta = float(model.beta_temp)
    log_p0 = torch.log(torch.clamp(post_sub, min=1e-12))
    u0 = _risk_utility(posterior_to_target_probs(post_sub))
    h_grid = h_all.unsqueeze(0).expand(B, H).reshape(-1)

    act_ids = arena.active_action_ids
    nA = len(act_ids)
    act_ticks = np.array([ACTIONS[a]["ticks"] for a in act_ids], dtype=np.int64)
    act_imp_est = np.array([float(np.linalg.norm(ACTIONS[a]["g_des6"])) * ACTIONS[a]["ticks"] * CTRL_DT * 0.96 + 0.16 for a in act_ids], dtype=np.float64)
    act_cost = np.array([ACTIONS[a]["ticks"] * CTRL_DT + 0.012 * imp for a, imp in zip(act_ids, act_imp_est)], dtype=np.float64)
    unload_pos = act_ids.index(ACT_UNLOAD)

    u1_gain = torch.zeros((B, nA), device=device, dtype=torch.float32)
    mu_list, lv_list = [], []
    for ai_pos, a_id in enumerate(act_ids):
        ctx_a = ctx_base_sub.clone()
        ctx_a[:, 24] = ACTIONS[a_id]["ticks"] / 12.0
        a_grid = torch.full((B * H,), a_id, device=device, dtype=torch.long)
        c_grid = ctx_a.unsqueeze(1).expand(B, H, 25).reshape(-1, 25)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, lv = model(h_grid, a_grid, c_grid)
        mu = mu.float().view(B, H, 12); lv = lv.float().view(B, H, 12)
        mu_list.append(mu); lv_list.append(lv)
        inv_v = torch.exp(-lv); std = torch.exp(0.5 * lv)

        eu = torch.zeros(B, device=device, dtype=torch.float32)
        for sgn in (+1.0, -1.0):
            y_s = mu + (sgn * 0.85 * std) * crn_eps
            diff = y_s.unsqueeze(2) - mu.unsqueeze(1)
            ll = -0.5 * beta * torch.sum(lv.unsqueeze(1) + (diff * diff) * inv_v.unsqueeze(1), dim=-1)
            lp = log_p0.unsqueeze(1) + ll
            lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
            p_t_y = torch.matmul(torch.exp(lp), one_hot)
            eu = eu + 0.5 * torch.sum(post_sub * _risk_utility(p_t_y), dim=-1)
        u1_gain[:, ai_pos] = torch.clamp(eu - u0, min=0.0)

    mu_all = torch.stack(mu_list, dim=1)
    lv_all = torch.stack(lv_list, dim=1)

    u1_np = u1_gain.detach().cpu().numpy()
    M1 = 4
    top4_pos = np.full((B, M1), unload_pos, dtype=np.int64)
    top4_valid = np.zeros((B, M1), dtype=bool)
    for b in range(B):
        feas = [pos for pos, a_id in enumerate(act_ids) if (a_id in avail_lists[b]) and (act_ticks[pos] <= rem_ticks_sub[b]) and (act_imp_est[pos] <= rem_imp_sub[b])]
        if not feas:
            continue
        rates = sorted(((u1_np[b, pos] / act_cost[pos], pos) for pos in feas), reverse=True)
        for j, (_, pos) in enumerate(rates[:M1]):
            top4_pos[b, j] = pos
            top4_valid[b, j] = True

    # Expanded K2 = 12 hypotheses for better mass coverage under Balanced Blind (Astra P1 fix!)
    K2 = min(12, H)
    tp_w, tp_h = torch.topk(post_sub, k=K2, dim=1)
    tp_w = tp_w / torch.clamp(tp_w.sum(dim=1, keepdim=True), min=1e-9)

    top4_t = torch.tensor(top4_pos, device=device, dtype=torch.long)
    idx_g = top4_t.view(B, M1, 1, 1).expand(B, M1, H, 12)
    mu1 = torch.gather(mu_all, 1, idx_g)
    lv1 = torch.gather(lv_all, 1, idx_g)
    inv1 = torch.exp(-lv1)

    idx_h = tp_h.view(B, 1, K2, 1).expand(B, M1, K2, 12)
    y1_k = torch.gather(mu1, 2, idx_h)
    diff1 = y1_k.unsqueeze(3) - mu1.unsqueeze(2)
    ll1 = -0.5 * beta * torch.sum(lv1.unsqueeze(2) + (diff1 * diff1) * inv1.unsqueeze(2), dim=-1)
    lp1 = log_p0.view(B, 1, 1, H) + ll1
    lp1 = lp1 - torch.logsumexp(lp1, dim=-1, keepdim=True)
    b1_all = torch.exp(lp1)
    v_k2 = _risk_utility(torch.matmul(b1_all, one_hot))

    # Update simulated post-Step-1 context: d, approximate damped vel, g, AND q_cmd equilibrium!
    act_ticks_t = torch.tensor(act_ticks, device=device, dtype=torch.int64)
    dt1_s = (act_ticks_t[top4_t].float() * CTRL_DT).view(B, M1, 1, 1)
    ctx2_base = ctx_base_sub.view(B, 1, 1, 25).expand(B, M1, K2, 25).clone()
    ctx2_base[..., :6] = ctx2_base[..., :6] + y1_k[..., :6]
    ctx2_base[..., 6:12] = torch.clamp((y1_k[..., :6] * 0.01 / dt1_s) * 10.0 * 0.5, -5.0, 5.0)
    ctx2_base[..., 12:18] = y1_k[..., 6:12]
    ctx2_base[..., 18:24] = ctx2_base[..., :6] + y1_k[..., 6:12] * (24.0 / 2400.0 * 100.0)

    cand2_pos = np.concatenate([top4_pos, np.full((B, 1), unload_pos, dtype=np.int64)], axis=1)
    act_ids_arr = np.array(act_ids, dtype=np.int64)
    act_imp_t = torch.tensor(act_imp_est, device=device, dtype=torch.float32)
    act_cost_t = torch.tensor(act_cost, device=device, dtype=torch.float32)
    rem_t_t = torch.tensor(rem_ticks_sub, device=device, dtype=torch.int64)
    rem_j_t = torch.tensor(rem_imp_sub, device=device, dtype=torch.float32)

    rem_t2 = rem_t_t.unsqueeze(1) - act_ticks_t[top4_t]
    rem_j2 = rem_j_t.unsqueeze(1) - act_imp_t[top4_t]
    BMK = B * M1 * K2
    h2_flat = h_all.view(1, H).expand(BMK, H).reshape(-1)
    bmk_arange = torch.arange(BMK, device=device)
    tp_h_flat = tp_h.view(B, 1, K2).expand(B, M1, K2).reshape(BMK)

    for j2 in range(5):
        pos2_np = cand2_pos[:, j2]
        pos2_t = torch.tensor(pos2_np, device=device, dtype=torch.long)
        a2_t = torch.tensor(act_ids_arr[pos2_np], device=device, dtype=torch.long)
        feas2 = (pos2_t.unsqueeze(1) != top4_t) & (act_ticks_t[pos2_t].unsqueeze(1) <= rem_t2) & (act_imp_t[pos2_t].unsqueeze(1) <= rem_j2)
        if j2 < M1:
            feas2 = feas2 & torch.tensor(top4_valid[:, j2], device=device, dtype=torch.bool).unsqueeze(1)
        if not torch.any(feas2):
            continue

        ctx2_j = ctx2_base.clone()
        ctx2_j[..., 24] = (act_ticks_t[pos2_t].float() / 12.0).view(B, 1, 1)
        a2_flat = a2_t.view(B, 1, 1, 1).expand(B, M1, K2, H).reshape(-1)
        c2_flat = ctx2_j.view(BMK, 1, 25).expand(BMK, H, 25).reshape(-1, 25)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu2, lv2 = model(h2_flat, a2_flat, c2_flat)
        mu2 = mu2.float().view(BMK, H, 12); lv2 = lv2.float().view(BMK, H, 12); inv2 = torch.exp(-lv2)

        y2_k = mu2[bmk_arange, tp_h_flat]
        diff2 = y2_k.unsqueeze(1) - mu2
        ll2 = -0.5 * beta * torch.sum(lv2 + (diff2 * diff2) * inv2, dim=-1)
        lp2 = lp1.view(BMK, H) + ll2
        lp2 = lp2 - torch.logsumexp(lp2, dim=-1, keepdim=True)
        u_after2 = _risk_utility(torch.matmul(torch.exp(lp2), one_hot)).view(B, M1, K2) - 0.015 * act_cost_t[pos2_t].view(B, 1, 1)
        v_k2 = torch.where(feas2.unsqueeze(2), torch.maximum(v_k2, u_after2), v_k2)

    val1 = torch.sum(tp_w.unsqueeze(1) * v_k2, dim=-1) - 0.025 * act_cost_t[top4_t]
    val1 = torch.where(torch.tensor(top4_valid, device=device, dtype=torch.bool), val1, torch.full_like(val1, -1e9))
    best_m1 = torch.argmax(val1, dim=1).detach().cpu().numpy()

    chosen = np.full(B, ACT_UNLOAD, dtype=np.int64)
    for b in range(B):
        if top4_valid[b, best_m1[b]]:
            chosen[b] = act_ids[top4_pos[b, best_m1[b]]]
    return chosen


def build_open_loop_schedule(arena: AsyncStatefulPhysXArena, i: int, recipe: str, rng: np.random.Generator, is_blind: bool, emp_order: list[int]) -> list[int]:
    if is_blind:
        ax_list = list(emp_order)
        if recipe == "firm_unload":
            seq = []
            for d in ax_list: seq.extend([12 + d, ACT_UNLOAD])
            return seq
        if recipe == "firm_firm":
            return [12 + d for d in ax_list]
        if recipe == "gentle_unload":
            seq = []
            for d in ax_list: seq.extend([d, ACT_UNLOAD])
            return seq
        return [12 + ax_list[0], ACT_UNLOAD, 12 + ax_list[1], ACT_UNLOAD, 12 + ax_list[2], 12 + ax_list[3]]

    cands = list(arena.env_tcp_cands[i])
    rot_i = int(arena.env_rot_id[i])
    rng.shuffle(cands)
    ax_list = []
    for m in cands:
        if m < 12:
            ax_list.append(m)
        else:
            side = (m - 12) % 2
            ax_list.append(map_local_mode_to_tcp_mode(10 if side == 0 else 11, rot_i))
    pull_y = map_local_mode_to_tcp_mode(2, rot_i)
    td_l = 24 + rot_i * 2

    if recipe == "firm_only":
        return [12 + d for d in ax_list]
    if recipe == "firm_unload":
        seq = []
        for d in ax_list: seq.extend([12 + d, ACT_UNLOAD])
        return seq
    if recipe == "firm_td_unload":
        if int(arena.env_family[i]) == 2:
            return [12 + pull_y, ACT_UNLOAD, td_l, ACT_UNLOAD]
        seq = []
        for d in ax_list: seq.extend([12 + d, ACT_UNLOAD])
        return seq
    if recipe == "firm_unload_gentle":
        if len(ax_list) == 2:
            return [12 + ax_list[0], ACT_UNLOAD, ax_list[1], ACT_UNLOAD]
        return [12 + ax_list[0], ACT_UNLOAD, ax_list[1], ax_list[2]]
    if recipe == "gentle_gentle_unload":
        return list(ax_list) + [ACT_UNLOAD] + [12 + d for d in ax_list]
    raise ValueError(recipe)


def run_async_policy_episode(
    arena: AsyncStatefulPhysXArena,
    model: HistoryConditionedEnsembleObsModel,
    params: dict[str, np.ndarray],
    emp_mode_freq: np.ndarray,
    policy_name: str,
    T_max_ticks: int,
    J_max_Ns: float,
    ep_seed: int,
    fam_recipes: dict[int, str] | None = None,
    blind_recipe: str = "firm_unload",
    stop_thresh: float = 0.96,
    custom_prior: torch.Tensor | None = None,
) -> dict:
    """100% ASYNCHRONOUS 60 Hz STATEFUL ROLLOUT with GPU-vectorized commands & exact instant freeze."""
    N = arena.n_envs
    rng_pol = np.random.default_rng(ep_seed)
    rng_noise = np.random.default_rng(ep_seed + 700001)
    ft_noise_all = rng_noise.normal(0.0, 0.30, size=(T_max_ticks + 1, N, 6)).astype(np.float32)
    dl_noise_all = rng_noise.normal(0.0, 0.00035, size=(T_max_ticks + 1, N, 3)).astype(np.float32)
    dr_noise_all = rng_noise.normal(0.0, math.radians(0.45) * L_CHAR, size=(T_max_ticks + 1, N, 3)).astype(np.float32)
    crn_g = torch.Generator(device=arena.device).manual_seed(ep_seed + 9001)
    crn_eps = torch.randn((1, 73, 12), generator=crn_g, device=arena.device)

    arena.reset_episode(params, params["tare_np"])

    if custom_prior is not None:
        post = custom_prior.clone()
    elif policy_name in ("Geo_Plan_2Step", "Geo_Opt_NonAdaptive", "Geo_Fixed_Ramp"):
        post = build_prior_batch(arena, "geo", emp_mode_freq, rng_pol)
    elif policy_name == "Geo_Shuffled_Plan":
        post = build_prior_batch(arena, "shuffled", emp_mode_freq, rng_pol)
    else:
        post = build_prior_batch(arena, "blind_emp", emp_mode_freq, rng_pol)

    # Order 12 TCP axes by empirical excitation frequency (tie-broken randomly per episode for balanced isotropy!)
    axis_emp_score = np.zeros(12, dtype=np.float64)
    for m in range(24):
        if m < 12:
            axis_emp_score[m] += emp_mode_freq[m]
        else:
            rot_id = (m - 12) // 2
            axis_emp_score[map_local_mode_to_tcp_mode(2, rot_id)] += emp_mode_freq[m]
    tie_jitter = rng_pol.uniform(0.0, 1e-6, size=12)
    emp_order = list(np.argsort(-(axis_emp_score + tie_jitter)))

    done = np.zeros(N, dtype=bool)
    tot_ticks = np.zeros(N, dtype=np.int64)
    tot_imp_gen = np.zeros(N, dtype=np.float64)
    tot_imp_lin = np.zeros(N, dtype=np.float64)
    tot_imp_ang = np.zeros(N, dtype=np.float64)
    tot_work = np.zeros(N, dtype=np.float64)
    pk_f_max = np.zeros(N, dtype=np.float64)
    pk_t_max = np.zeros(N, dtype=np.float64)
    pk_w_max = np.zeros(N, dtype=np.float64)
    action_traces = [[] for _ in range(N)]
    first_actions = np.full(N, -1, dtype=np.int64)
    rem_imp_t = torch.full((N,), float(J_max_Ns), device=arena.device, dtype=torch.float32)

    if policy_name == "Blind_Cont_Adm6D":
        phase0 = rng_pol.uniform(0.0, 2.0 * math.pi, size=N)
        perm_ax = rng_pol.integers(0, 3, size=N)
        sign_z = rng_pol.choice([-1.0, 1.0], size=N)
        t_first = rng_pol.random(N) < 0.5
        locked_on = np.zeros(N, dtype=bool)
        yield_dir = np.zeros((N, 6), dtype=np.float32)
        unloading = np.zeros(N, dtype=bool)
        unload_cnt = np.zeros(N, dtype=np.int64)
        frozen_d = np.zeros((N, 6), dtype=np.float32)
        has_frozen = np.zeros(N, dtype=bool)  # Explicit freeze flag (Astra P0-1 fix!)

        for t in range(T_max_ticks):
            rem_np = rem_imp_t.detach().cpu().numpy()
            # Freeze any env that ran out of budget before this tick!
            newly_oob = (~done) & (rem_np <= 0.02)
            if np.any(newly_oob):
                d_oob_t, _ = arena.measure_noisy_state(dl_noise_all[t], dr_noise_all[t])
                d_oob = d_oob_t.detach().cpu().numpy()
                frozen_d[newly_oob] = d_oob[newly_oob]
                has_frozen[newly_oob] = True
                done[newly_oob] = True

            act_np = ~done
            if not np.any(act_np):
                break
            frac = float(t) / max(float(T_max_ticks - 1), 1.0)
            in_sec = frac >= 0.5
            lf = (frac * 2.0) if not in_sec else ((frac - 0.5) * 2.0)
            th = math.pi * (0.08 + 0.84 * lf)
            zs = sign_z * np.cos(th); rs = np.sin(th)
            ang = phase0 + 2.0 * math.pi * 1.8 * lf
            raw3 = np.stack([rs * np.cos(ang), rs * np.sin(ang), zs], axis=1)
            rot3 = np.empty_like(raw3)
            for p_ax in range(3):
                m_ax = perm_ax == p_ax
                if np.any(m_ax): rot3[m_ax] = np.roll(raw3[m_ax], shift=p_ax, axis=1)
            u_sw = np.zeros((N, 6), dtype=np.float32)
            ut = t_first if (not in_sec) else (~t_first)
            u_sw[~ut, :3] = rot3[~ut]; u_sw[ut, 3:6] = rot3[ut]

            d_obs_t, _ = arena.measure_noisy_state(dl_noise_all[t], dr_noise_all[t])
            d_obs = d_obs_t.detach().cpu().numpy()
            d_mag = np.linalg.norm(d_obs, axis=1)
            g_des = np.zeros((N, 6), dtype=np.float32)
            for i in range(N):
                if not act_np[i]: continue
                if unloading[i]:
                    g_des[i] = 0.0; unload_cnt[i] += 1
                    if unload_cnt[i] >= 7:
                        frozen_d[i] = d_obs[i]; has_frozen[i] = True; done[i] = True; act_np[i] = False
                else:
                    if (not locked_on[i]) and d_mag[i] >= 0.0030:
                        locked_on[i] = True; yield_dir[i] = d_obs[i] / max(float(d_mag[i]), 1e-6)
                    if locked_on[i] and d_mag[i] >= 0.0065:
                        unloading[i] = True; g_des[i] = 0.0
                    else:
                        g_des[i] = min(F_CAP, 5.0 * (t + 1)) * (yield_dir[i] if locked_on[i] else u_sw[i])

            act_t = torch.tensor(act_np, device=arena.device, dtype=torch.bool)
            st = arena.step_control_tick_strict(torch.tensor(g_des, device=arena.device), act_t, rem_imp_t, torch.tensor(ft_noise_all[t], device=arena.device))
            ig = st["imp_gen"].detach().cpu().numpy()
            rem_imp_t = torch.clamp(rem_imp_t - torch.where(act_t, st["imp_gen"], torch.zeros_like(st["imp_gen"])), min=0.0)
            tot_ticks += act_np.astype(np.int64)
            tot_imp_gen += np.where(act_np, ig, 0.0)
            tot_imp_lin += np.where(act_np, st["imp_lin"].detach().cpu().numpy(), 0.0)
            tot_imp_ang += np.where(act_np, st["imp_ang"].detach().cpu().numpy(), 0.0)
            tot_work += np.where(act_np, st["mech_work"].detach().cpu().numpy(), 0.0)
            pk_f_max = np.maximum(pk_f_max, np.where(act_np, st["peak_f"].detach().cpu().numpy(), 0.0))
            pk_t_max = np.maximum(pk_t_max, np.where(act_np, st["peak_t"].detach().cpu().numpy(), 0.0))
            pk_w_max = np.maximum(pk_w_max, np.where(act_np, st["peak_w"].detach().cpu().numpy(), 0.0))

            # INSTANT FREEZE on imp_exhausted right after tick t (ZERO post-stop free evolution!)
            exh = act_np & st["imp_exhausted"].detach().cpu().numpy()
            if np.any(exh):
                d_exh_t, _ = arena.measure_noisy_state(dl_noise_all[t + 1], dr_noise_all[t + 1])
                d_exh = d_exh_t.detach().cpu().numpy()
                frozen_d[exh] = d_exh[exh]
                has_frozen[exh] = True
                done[exh] = True

        # Only unfrozen envs (reached exact T_max_ticks) read final state at t = T_max_ticks!
        unfrozen = ~has_frozen
        if np.any(unfrozen):
            d_end_t, _ = arena.measure_noisy_state(dl_noise_all[T_max_ticks], dr_noise_all[T_max_ticks])
            frozen_d[unfrozen] = d_end_t.detach().cpu().numpy()[unfrozen]
            has_frozen[unfrozen] = True

        tp_final = np.zeros((N, 25), dtype=np.float32)
        for i in range(N):
            dm = float(np.linalg.norm(frozen_d[i]))
            if dm >= 0.0038:
                lin_m = float(np.linalg.norm(frozen_d[i, :3])); rot_m = float(np.linalg.norm(frozen_d[i, 3:6]))
                if lin_m >= 0.0030 and rot_m >= 0.0020:
                    best_m, best_s = 12, -1e9
                    for m in range(12, 24):
                        d6_m, _ = get_tcp_mode_descriptor(m)
                        sc = float(np.dot(d6_m, frozen_d[i] / max(dm, 1e-9)))
                        if sc > best_s: best_s = sc; best_m = m
                    tp_final[i, best_m] = 0.90; tp_final[i, 24] = 0.10
                else:
                    m_best = int(np.argmax(DIRS_12 @ (frozen_d[i] / max(dm, 1e-9))))
                    tp_final[i, m_best] = 0.90; tp_final[i, 24] = 0.10
            else:
                tp_final[i, 24] = 0.95
        safe_ok = (pk_f_max < F_SAFE) & (pk_t_max < T_SAFE) & (pk_w_max < W_SAFE_NORM)
        budget_viol = (tot_ticks > T_max_ticks) | (tot_imp_gen > J_max_Ns + 1e-3)
        pred_target = np.argmax(tp_final, axis=1)
        return {
            "tp_final": tp_final, "pred_target": pred_target, "safe_ok": safe_ok, "budget_viol": budget_viol,
            "success": safe_ok & (~budget_viol) & (pred_target == params["target_gt"]),
            "ticks": tot_ticks, "imp_gen": tot_imp_gen, "imp_lin": tot_imp_lin, "imp_ang": tot_imp_ang,
            "work": tot_work, "pk_f": pk_f_max, "pk_t": pk_t_max, "pk_w": pk_w_max,
            "first_actions": first_actions, "traces": action_traces, "stop_reason": ["cont_adm"] * N, "step_audit": [[] for _ in range(N)],
        }

    fixed_seqs = [[] for _ in range(N)]
    seq_ptr = np.zeros(N, dtype=np.int64)
    if policy_name == "Geo_Fixed_Ramp":
        for i in range(N): fixed_seqs[i] = build_open_loop_schedule(arena, i, "firm_only", rng_pol, False, emp_order)
    elif policy_name == "Geo_Opt_NonAdaptive":
        for i in range(N):
            rec = fam_recipes[int(arena.env_family[i])] if fam_recipes else "firm_td_unload"
            fixed_seqs[i] = build_open_loop_schedule(arena, i, rec, rng_pol, False, emp_order)
    elif policy_name == "Blind_Emp_Opt":
        for i in range(N): fixed_seqs[i] = build_open_loop_schedule(arena, i, blind_recipe, rng_pol, True, emp_order)

    cur_act = np.full(N, -1, dtype=np.int64)
    ticks_left = np.zeros(N, dtype=np.int64)
    ticks_done = np.zeros(N, dtype=np.int64)
    act_clamped = np.zeros(N, dtype=bool)
    stop_reason = ["running"] * N
    step_audit = [[] for _ in range(N)]
    d_st = torch.zeros((N, 6), device=arena.device)
    v_st = torch.zeros((N, 6), device=arena.device)
    g_st = torch.zeros((N, 6), device=arena.device)
    q_st = torch.zeros((N, 6), device=arena.device)
    tried_static = [set() for _ in range(N)]
    is_planner = (custom_prior is not None) or (policy_name in ("Geo_Plan_2Step", "Blind_Emp_Plan", "Geo_Shuffled_Plan"))

    for t in range(T_max_ticks + 1):
        d_cur, v_cur = arena.measure_noisy_state(dl_noise_all[t], dr_noise_all[t])
        g_cur = arena.g_prev_meas.clone(); q_cur = arena.q_cmd6.clone()
        rem_t_np = T_max_ticks - tot_ticks
        rem_j_np = rem_imp_t.detach().cpu().numpy()

        fin_ids = np.where((~done) & (cur_act >= 0) & ((ticks_left == 0) | (t == T_max_ticks) | (rem_j_np <= 0.02) | act_clamped))[0]
        if len(fin_ids) > 0:
            # SMOKING-GUN FIX: ONLY run Bayesian update on COMPLETE, UNCLAMPED action executions!
            # When hard impulse cap clamps g_arm_tcp -> 0 mid-action, g_cur=0 corrupts RigidLk likelihood!
            valid_upd = np.array([i for i in fin_ids if (ticks_left[i] == 0) and (not act_clamped[i])], dtype=np.int64)
            clamped_fin = np.array([i for i in fin_ids if not ((ticks_left[i] == 0) and (not act_clamped[i]))], dtype=np.int64)
            if len(valid_upd) > 0:
                vu_t = torch.tensor(valid_upd, device=arena.device, dtype=torch.long)
                dt_t = torch.tensor(ticks_done[valid_upd].astype(np.float32) / 12.0, device=arena.device).unsqueeze(1)
                ctx_fin = torch.cat([d_st[vu_t]*100.0, v_st[vu_t]*10.0, g_st[vu_t]/24.0, q_st[vu_t]*100.0, dt_t], dim=1)
                y_fin = torch.cat([(d_cur[vu_t] - d_st[vu_t])*100.0, g_cur[vu_t]/24.0], dim=1)
                p_rig_pre = post[vu_t, 72].detach().cpu().numpy()
                bayesian_update_subset(model, post, valid_upd, cur_act[valid_upd], ctx_fin, y_fin)

                tp_fin = posterior_to_target_probs(post[vu_t])
                max_tp_fin = tp_fin.max(dim=1).values.detach().cpu().numpy()
                p_lk_fin = tp_fin[:, 24].detach().cpu().numpy()
                p_rig_post = post[vu_t, 72].detach().cpu().numpy()
                d_fin_norm = torch.linalg.norm(d_cur[vu_t], dim=1).detach().cpu().numpy()
                g_fin_norm = torch.linalg.norm(g_cur[vu_t], dim=1).detach().cpu().numpy()
                for idx_k, i in enumerate(valid_upd):
                    step_audit[i].append({
                        "a": ACTIONS[int(cur_act[i])]["name"],
                        "p_rig": round(float(p_rig_post[idx_k]), 4),
                        "dp_rig": round(float(p_rig_post[idx_k] - p_rig_pre[idx_k]), 4),
                        "p_lk": round(float(p_lk_fin[idx_k]), 4),
                        "p_max": round(float(max_tp_fin[idx_k]), 4),
                        "d_mm": round(float(d_fin_norm[idx_k] * 1000.0), 2),
                        "g_N": round(float(g_fin_norm[idx_k]), 2),
                    })
                    if cur_act[i] != ACT_UNLOAD and float(d_fin_norm[idx_k]) < 0.0028:
                        tried_static[i].add(int(cur_act[i]))
                        if 12 <= cur_act[i] < 24:
                            tried_static[i].add(int(cur_act[i]) - 12)
                    cur_act[i] = -1
                    ticks_done[i] = 0
                    if max_tp_fin[idx_k] >= stop_thresh:
                        done[i] = True; stop_reason[i] = "conf_stop"
                    elif t == T_max_ticks:
                        done[i] = True; stop_reason[i] = "time_limit"
                    elif rem_j_np[i] <= 0.05:
                        done[i] = True; stop_reason[i] = "imp_limit"
            for i in clamped_fin:
                step_audit[i].append({"a": ACTIONS[int(cur_act[i])]["name"], "clamped_skip": True, "ticks_done": int(ticks_done[i])})
                cur_act[i] = -1; ticks_done[i] = 0; act_clamped[i] = False
                done[i] = True; stop_reason[i] = "imp_clamped"

        if t == T_max_ticks:
            break

        ready_ids = np.where((~done) & (cur_act < 0))[0]
        if len(ready_ids) > 0:
            if is_planner:
                can_plan = [i for i in ready_ids if rem_t_np[i] >= 7 and rem_j_np[i] > 0.10]
                for i in ready_ids:
                    if i not in can_plan:
                        done[i] = True; stop_reason[i] = "budget_rem"
                if can_plan:
                    cp_arr = np.array(can_plan, dtype=np.int64)
                    cp_t = torch.tensor(cp_arr, device=arena.device, dtype=torch.long)
                    d_cp_norm = torch.linalg.norm(d_cur[cp_t], dim=1).detach().cpu().numpy()
                    g_cp_norm = torch.linalg.norm(g_cur[cp_t], dim=1).detach().cpu().numpy()
                    avail_l = []
                    for idx_k, i in enumerate(can_plan):
                        allow_u = (float(d_cp_norm[idx_k]) >= 0.0025) or (float(g_cp_norm[idx_k]) >= 6.0)
                        c_i = [a for a in arena.active_action_ids if (a not in tried_static[i]) and (a != ACT_UNLOAD or allow_u)]
                        avail_l.append(c_i if c_i else [ACT_UNLOAD])
                    ctx_sub = torch.cat([d_cur[cp_t]*100.0, v_cur[cp_t]*10.0, g_cur[cp_t]/24.0, q_cur[cp_t]*100.0, torch.ones((len(can_plan), 1), device=arena.device)], dim=1)
                    next_a = select_2step_budget_aware_actions(
                        arena, model, post[cp_t], ctx_sub,
                        rem_t_np[cp_arr], rem_j_np[cp_arr], avail_l, crn_eps
                    )
                    started = []
                    for idx_k, i in enumerate(can_plan):
                        a_pick = int(next_a[idx_k])
                        if ACTIONS[a_pick]["ticks"] > rem_t_np[i]:
                            done[i] = True; stop_reason[i] = "no_feas_act"
                            continue
                        cur_act[i] = a_pick
                        ticks_left[i] = ACTIONS[a_pick]["ticks"]
                        ticks_done[i] = 0
                        action_traces[i].append(ACTIONS[a_pick]["name"])
                        if first_actions[i] < 0:
                            first_actions[i] = a_pick
                        started.append(i)
                    if started:
                        st_t = torch.tensor(started, device=arena.device, dtype=torch.long)
                        d_st[st_t] = d_cur[st_t]; v_st[st_t] = v_cur[st_t]; g_st[st_t] = g_cur[st_t]; q_st[st_t] = q_cur[st_t]
            else:
                started = []
                for i in ready_ids:
                    if seq_ptr[i] < len(fixed_seqs[i]):
                        a_pick = fixed_seqs[i][seq_ptr[i]]
                        if ACTIONS[a_pick]["ticks"] <= rem_t_np[i] and rem_j_np[i] > 0.10:
                            seq_ptr[i] += 1
                            cur_act[i] = a_pick
                            ticks_left[i] = ACTIONS[a_pick]["ticks"]
                            ticks_done[i] = 0
                            action_traces[i].append(ACTIONS[a_pick]["name"])
                            if first_actions[i] < 0:
                                first_actions[i] = a_pick
                            started.append(i)
                        else:
                            done[i] = True; stop_reason[i] = "budget_rem"
                    else:
                        done[i] = True; stop_reason[i] = "seq_done"
                if started:
                    st_t = torch.tensor(started, device=arena.device, dtype=torch.long)
                    d_st[st_t] = d_cur[st_t]; v_st[st_t] = v_cur[st_t]; g_st[st_t] = g_cur[st_t]; q_st[st_t] = q_cur[st_t]

        step_act_np = (~done) & (cur_act >= 0)
        if not np.any(step_act_np):
            break

        # 100% GPU-vectorized tick target wrench (ZERO per-env .cpu() syncs!)
        step_act_t = torch.tensor(step_act_np, device=arena.device, dtype=torch.bool)
        safe_act = np.where(cur_act >= 0, cur_act, ACT_UNLOAD)
        ramp_t = torch.clamp(torch.tensor((ticks_done + 1).astype(np.float32) / 3.0, device=arena.device), max=1.0).unsqueeze(1)
        g_tgt_t = arena.actions_g_des_t[torch.tensor(safe_act, device=arena.device, dtype=torch.long)]
        g_des_tick_t = torch.where(step_act_t[:, None], (1.0 - ramp_t) * g_st + ramp_t * g_tgt_t, torch.zeros_like(g_st))

        st = arena.step_control_tick_strict(
            g_des_tick_t, step_act_t, rem_imp_t, torch.tensor(ft_noise_all[t], device=arena.device)
        )
        ig = st["imp_gen"].detach().cpu().numpy()
        rem_imp_t = torch.clamp(rem_imp_t - torch.where(step_act_t, st["imp_gen"], torch.zeros_like(st["imp_gen"])), min=0.0)
        tot_ticks += step_act_np.astype(np.int64)
        tot_imp_gen += np.where(step_act_np, ig, 0.0)
        tot_imp_lin += np.where(step_act_np, st["imp_lin"].detach().cpu().numpy(), 0.0)
        tot_imp_ang += np.where(step_act_np, st["imp_ang"].detach().cpu().numpy(), 0.0)
        tot_work += np.where(step_act_np, st["mech_work"].detach().cpu().numpy(), 0.0)
        pk_f_max = np.maximum(pk_f_max, np.where(step_act_np, st["peak_f"].detach().cpu().numpy(), 0.0))
        pk_t_max = np.maximum(pk_t_max, np.where(step_act_np, st["peak_t"].detach().cpu().numpy(), 0.0))
        pk_w_max = np.maximum(pk_w_max, np.where(step_act_np, st["peak_w"].detach().cpu().numpy(), 0.0))
        act_clamped = act_clamped | (step_act_np & st["imp_exhausted"].detach().cpu().numpy())
        ticks_left = np.where(step_act_np, ticks_left - 1, ticks_left)
        ticks_done = np.where(step_act_np, ticks_done + 1, ticks_done)

    tp_final = posterior_to_target_probs(post).detach().cpu().numpy()
    pred_target = np.argmax(tp_final, axis=1)
    safe_ok = (pk_f_max < F_SAFE) & (pk_t_max < T_SAFE) & (pk_w_max < W_SAFE_NORM)
    budget_viol = (tot_ticks > T_max_ticks) | (tot_imp_gen > J_max_Ns + 1e-3)
    success = safe_ok & (~budget_viol) & (pred_target == params["target_gt"])
    return {
        "tp_final": tp_final, "pred_target": pred_target, "safe_ok": safe_ok, "budget_viol": budget_viol,
        "success": success, "ticks": tot_ticks, "imp_gen": tot_imp_gen, "imp_lin": tot_imp_lin,
        "imp_ang": tot_imp_ang, "work": tot_work, "pk_f": pk_f_max, "pk_t": pk_t_max, "pk_w": pk_w_max,
        "first_actions": first_actions, "traces": action_traces, "stop_reason": stop_reason, "step_audit": step_audit,
    }


def _unlock_decision_scores(tp: np.ndarray, target_locked: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 unlock score: strictly nonzero only when max unlocked mode beats Locked probability."""
    tp64 = np.asarray(tp, dtype=np.float64)
    p_u = np.max(tp64[:, :target_locked], axis=1)
    m_u = np.argmax(tp64[:, :target_locked], axis=1)
    p_lk = tp64[:, target_locked]
    score = np.where(p_u > p_lk, p_u, 0.0).astype(np.float64)
    return score, m_u


def fit_conformal_fur_threshold(tp_cal: np.ndarray, gt_cal: np.ndarray, alpha: float, target_locked: int = 24) -> dict:
    """Exact full-float64 conformal order-statistic threshold (ZERO rounding! Astra P0 fix)."""
    lk_mask = (gt_cal == target_locked)
    n_lk = int(np.sum(lk_mask))
    scores, _ = _unlock_decision_scores(tp_cal, target_locked)
    s_lk = np.asarray(scores[lk_mask], dtype=np.float64)

    abstain_tau = 2.0  # Guaranteed > 1.0 full-abstain endpoint!
    uniq_s = np.unique(s_lk[s_lk >= 0.50])
    # Exact next representable float64 above each calibration locked score (zero rounding drift!)
    cands = [0.50] + [math.nextafter(float(v), math.inf) for v in uniq_s] + [abstain_tau]
    chosen_tau = abstain_tau
    chosen_cal_fur = 0.0
    for tau in cands:
        k_err = int(np.sum(s_lk >= tau))
        if (k_err + 1.0) / (n_lk + 1.0) <= alpha:
            chosen_tau = float(tau)
            chosen_cal_fur = float(k_err / max(n_lk, 1))
            break
    feasible_non_abstain = bool(chosen_tau <= 1.0)
    return {
        "tau": float(chosen_tau),  # FULL IEEE-754 float64 precision (NEVER rounded!)
        "threshold_feasible": feasible_non_abstain,
        "n_cal_locked": n_lk,
        "cal_fur": float(chosen_cal_fur),
    }


def evaluate_risk_controlled(tp: np.ndarray, gt: np.ndarray, safe_ok: np.ndarray, cal_info: dict, target_locked: int = 24) -> dict:
    tau = float(cal_info["tau"])
    scores, m_u = _unlock_decision_scores(tp, target_locked)
    pred_unlk = scores >= tau
    pred = np.where(pred_unlk, m_u, target_locked)
    lk_mask = (gt == target_locked)
    un_mask = ~lk_mask
    test_fur = float(np.mean((pred != target_locked)[lk_mask])) if np.any(lk_mask) else 0.0
    unlk_rec = float(np.mean((safe_ok & (pred == gt))[un_mask])) if np.any(un_mask) else 0.0
    acc = float(np.mean(safe_ok & (pred == gt)))
    cov = float(np.mean(pred_unlk))
    return {
        "tau": float(cal_info["tau"]),
        "threshold_feasible": bool(cal_info["threshold_feasible"]),
        "n_cal_locked": int(cal_info["n_cal_locked"]),
        "cal_fur": round(float(cal_info["cal_fur"]), 5),
        "test_fur": round(test_fur, 5),
        "unlk_rec": round(unlk_rec, 4),
        "unlock_coverage": round(cov, 4),
        "acc": round(acc, 4),
    }


def run_conformal_unit_tests() -> None:
    """Astra P0 Mandatory Unit Tests for exact float64 conformal FUR thresholding."""
    n = 1123
    # Case 1: Boundary scores 0.9999991, 0.9999993, and exact 1.0 with 100 ties -> MUST abstain with 0% FUR!
    for val in [np.float32(0.9999991), np.float32(0.9999993), np.float32(1.0)]:
        tp = np.zeros((n + 1, 25), dtype=np.float32); gt = np.full(n + 1, 24); gt[-1] = 0; tp[:, 24] = 1.0
        tp[:101, 0] = val; tp[:101, 24] = 1.0 - val
        tp[:100, 0] = 1.0; tp[:100, 24] = 0.0
        cal = fit_conformal_fur_threshold(tp, gt, 0.01)
        cal_rt = json.loads(json.dumps(cal))
        assert cal_rt["tau"] == cal["tau"], "JSON round-trip altered float64 tau!"
        ev = evaluate_risk_controlled(tp, gt, np.ones(n + 1, dtype=bool), cal_rt)
        assert ev["test_fur"] == 0.0 and ev["cal_fur"] == 0.0 and (not cal["threshold_feasible"]), f"Boundary fail: {val} -> {ev}"
    # Case 2: Exactly 10 scores at 0.9999993 -> (10+1)/(1123+1) <= 0.01 feasible with exact cal_fur == test_fur!
    tp2 = np.zeros((n + 1, 25), dtype=np.float32); gt2 = np.full(n + 1, 24); gt2[-1] = 0; tp2[:, 24] = 1.0
    tp2[:10, 0] = np.float32(0.9999993); tp2[:10, 24] = 1.0 - tp2[:10, 0]
    tp2[10:20, 0] = np.float32(0.9999991); tp2[10:20, 24] = 1.0 - tp2[10:20, 0]
    tp2[-1, 0] = np.float32(0.9999995); tp2[-1, 24] = 1.0 - tp2[-1, 0]
    cal2 = fit_conformal_fur_threshold(tp2, gt2, 0.01)
    cal2_rt = json.loads(json.dumps(cal2))
    ev2 = evaluate_risk_controlled(tp2, gt2, np.ones(n + 1, dtype=bool), cal2_rt)
    assert cal2["threshold_feasible"] and abs(ev2["test_fur"] - ev2["cal_fur"]) < 1e-9 and ev2["test_fur"] <= 0.01, f"Feasible boundary fail: {ev2}"
    assert ev2["unlk_rec"] == 1.0, f"Valid unlock should pass: {ev2}"
    print("[P0 CONFORMAL FLOAT64 UNIT TESTS PASS] boundary/ties/1.0/JSON-roundtrip/abstain all verified!", flush=True)


def compute_nll_ece(tp: np.ndarray, gt: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    p_true = np.clip(tp[np.arange(len(gt)), gt], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    conf = np.max(tp, axis=1)
    pred = np.argmax(tp, axis=1)
    corr = (pred == gt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= 0.0) & (conf <= edges[1])
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return round(nll, 4), round(ece, 4)


def bootstrap_ci(arr: np.ndarray, cluster_ids: np.ndarray | None = None, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        n = len(arr)
        idx = rng.integers(0, n, size=(n_boot, n))
        means = np.mean(arr[idx], axis=1)
    else:
        uniq = np.unique(cluster_ids)
        # Fast vectorized cluster means (all clusters equal size in our balanced grid!)
        c_means = np.array([float(np.mean(arr[cluster_ids == u])) for u in uniq], dtype=np.float64)
        idx = rng.integers(0, len(c_means), size=(n_boot, len(c_means)))
        means = np.mean(c_means[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    t0 = time.monotonic()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    arena = AsyncStatefulPhysXArena(args.coverage_mode, device, seed=args.seed)

    # P0-1: Mandatory Batch-Independence Regression Test
    run_conformal_unit_tests()
    reg_max_diff = run_batch_independence_regression_test(arena, args.mu_rail, args.seed)

    # 1. Calibration split (always run to compute exact domain empirical mode freq & Twin Audit;
    #    train B3 if no frozen ckpt supplied, otherwise load the EXACT shared frozen B3 checkpoint!)
    calib_data, twin_audit, emp_mode_freq, calib_act_cov = run_async_calibration_collect(arena, args.mu_rail, args.num_calib_batches, args.seed)
    if args.load_b3_ckpt:
        ckpt = torch.load(args.load_b3_ckpt, map_location=device, weights_only=False)
        hf, af = build_hyp_act_descriptors()
        model = HistoryConditionedEnsembleObsModel(hf, af, n_ens=5, y_dim=12).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.beta_temp = float(ckpt["beta_temp"])
        model.eval()
        b3_stats = dict(ckpt["b3_stats"])
        b3_stats["loaded_from_frozen_ckpt"] = str(args.load_b3_ckpt)
        print(f"[B3 FROZEN CKPT LOADED] {args.load_b3_ckpt} | beta={model.beta_temp}", flush=True)
    else:
        model, b3_stats = train_and_calibrate_b3_ensemble(calib_data, args.seed, device)
        # Astra Sec. 1.①: Multi-step closed-loop trajectory beta sweep on independent val_batches!
        # Sweeps beta in {0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45} on B_Main_650ms & B_Mid_900ms
        # selecting unified beta by full-trajectory 25-class NLL + RigidLk FUR + HighRes recall!
        val_beta_rng = np.random.default_rng(args.seed + 11111)
        val_beta_batches = [sample_episode_params(arena, args.mu_rail, val_beta_rng) for _ in range(args.num_val_batches)]
        beta_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45]
        beta_sweep_log = {}
        best_beta_ms, best_obj = float(model.beta_temp), 1e9
        print("[MULTI-STEP VAL BETA SWEEP] Evaluating closed-loop trajectories on val_select...", flush=True)
        for b_cand in beta_grid:
            model.beta_temp = b_cand
            tps_m, gts_m, regs_m, succ_m = [], [], [], []
            for bn_v, t_v, j_v in [("B_Main_650ms", 39, 10.5), ("B_Mid_900ms", 54, 15.0)]:
                for vb_i, vp in enumerate(val_beta_batches):
                    ev = run_async_policy_episode(arena, model, vp, emp_mode_freq, "Geo_Plan_2Step", t_v, j_v, args.seed + 2000 + vb_i)
                    tps_m.append(ev["tp_final"]); gts_m.append(vp["target_gt"]); regs_m.append(vp["regime"]); succ_m.append(ev["success"])
            tp_a = np.concatenate(tps_m); gt_a = np.concatenate(gts_m); rg_a = np.concatenate(regs_m); sc_a = np.concatenate(succ_m)
            nll_a, ece_a = compute_nll_ece(tp_a, gt_a)
            rig_fur = float(np.mean((np.argmax(tp_a, axis=1) != 24)[rg_a == 3]))
            hr_rec = float(np.mean(sc_a[rg_a == 1]))
            acc_a = float(np.mean(sc_a))
            # Joint objective: trajectory 25-class NLL + RigidLk FUR penalty (zero test leakage!)
            obj = nll_a + 1.5 * rig_fur - 0.15 * hr_rec
            beta_sweep_log[str(b_cand)] = {"val_nll": nll_a, "val_ece": ece_a, "val_acc": round(acc_a, 4), "val_rigid_fur": round(rig_fur, 4), "val_highres_rec": round(hr_rec, 4), "obj": round(obj, 4)}
            print(f"  beta={b_cand:.2f}: val_acc={100*acc_a:.2f}% | val_NLL={nll_a:.4f} | val_ECE={ece_a:.4f} | RigidLk_FUR={100*rig_fur:.2f}% | HighRes_Rec={100*hr_rec:.1f}% | obj={obj:.4f}", flush=True)
            if obj < best_obj:
                best_obj = obj; best_beta_ms = b_cand
        model.beta_temp = best_beta_ms
        b3_stats["single_step_beta"] = b3_stats["calibrated_beta"]
        b3_stats["calibrated_beta"] = best_beta_ms
        b3_stats["multistep_val_beta_sweep"] = beta_sweep_log
        print(f"[MULTI-STEP VAL BETA SELECTED] beta={best_beta_ms:.2f} (1-step was {b3_stats['single_step_beta']})", flush=True)
        if args.save_b3_ckpt:
            ckpt_p = Path(args.save_b3_ckpt)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "beta_temp": float(model.beta_temp),
                "b3_stats": b3_stats,
                "emp_mode_freq_calib": emp_mode_freq,
                "cubic_rots": CUBIC_ROTS,
                "seed": args.seed,
                "mu_rail": args.mu_rail,
            }, ckpt_p)
            print(f"[B3 FROZEN CKPT SAVED] -> {ckpt_p}", flush=True)

    budget_specs = [
        ("B_Tight_450ms",  27,  7.5),
        ("B_Main_650ms",   39, 10.5),
        ("B_Mid_900ms",    54, 15.0),
        ("B_Loose_1400ms", 84, 24.0),
    ]
    policies = [
        "Geo_Plan_2Step",
        "Geo_Opt_NonAdaptive",
        "Geo_Fixed_Ramp",
        "Blind_Emp_Plan",
        "Blind_Emp_Opt",
        "Geo_Shuffled_Plan",
        "Blind_Cont_Adm6D",
    ]

    # 2A. Model-Selection Validation Split (720 eps): freeze Geo_Opt recipes, Blind_Opt recipe, AND BestBlind!
    val_rng = np.random.default_rng(args.seed + 11111)
    val_batches = [sample_episode_params(arena, args.mu_rail, val_rng) for _ in range(args.num_val_batches)]
    geo_recipes = ["firm_only", "firm_unload", "firm_td_unload", "firm_unload_gentle", "gentle_gentle_unload"]
    blind_recipes = ["firm_unload", "firm_firm", "gentle_unload", "mixed"]

    frozen_fam_recipes: dict[str, dict[int, str]] = {}
    frozen_blind_recipes: dict[str, str] = {}
    frozen_best_blind: dict[str, str] = {}

    for bn, t_max, j_max in budget_specs:
        fam_scores = {f: {r: [] for r in geo_recipes} for f in range(5)}
        for vb_i, vp in enumerate(val_batches):
            for rec in geo_recipes:
                ev = run_async_policy_episode(arena, model, vp, emp_mode_freq, "Geo_Opt_NonAdaptive", t_max, j_max, args.seed + 2000 + vb_i, fam_recipes={f: rec for f in range(5)})
                for f in range(5):
                    fam_scores[f][rec].append(float(np.mean(ev["success"][arena.env_family == f])))
        frozen_fam_recipes[bn] = {f: max(geo_recipes, key=lambda r: float(np.mean(fam_scores[f][r]))) for f in range(5)}

        b_scores = {r: [] for r in blind_recipes}
        for vb_i, vp in enumerate(val_batches):
            for rec in blind_recipes:
                ev = run_async_policy_episode(arena, model, vp, emp_mode_freq, "Blind_Emp_Opt", t_max, j_max, args.seed + 2000 + vb_i, blind_recipe=rec)
                b_scores[rec].append(float(np.mean(ev["success"])))
        frozen_blind_recipes[bn] = max(blind_recipes, key=lambda r: float(np.mean(b_scores[r])))

        # Freeze BestBlind on Model-Selection Val (NEVER on test!)
        blind_val_acc = {}
        for bp in ["Blind_Emp_Plan", "Blind_Emp_Opt", "Blind_Cont_Adm6D"]:
            sc_l = []
            for vb_i, vp in enumerate(val_batches):
                ev = run_async_policy_episode(arena, model, vp, emp_mode_freq, bp, t_max, j_max, args.seed + 2000 + vb_i, blind_recipe=frozen_blind_recipes[bn])
                sc_l.append(float(np.mean(ev["success"])))
            blind_val_acc[bp] = float(np.mean(sc_l))
        frozen_best_blind[bn] = max(blind_val_acc, key=lambda k: blind_val_acc[k])
        print(f"[VAL-SELECT {bn}] Geo_Opt={ {FAMILY_NAMES[f]: frozen_fam_recipes[bn][f] for f in range(5)} } | Blind_Opt={frozen_blind_recipes[bn]} | BestBlind={frozen_best_blind[bn]} ({100*blind_val_acc[frozen_best_blind[bn]]:.1f}%)", flush=True)

    # 2B. Separate Risk-Calibration Split (6 x 360 = 2,160 eps -> ~1,080 locked samples!)
    rc_rng = np.random.default_rng(args.seed + 33333)
    rc_batches = [sample_episode_params(arena, args.mu_rail, rc_rng) for _ in range(args.num_risk_calib_batches)]
    n_rc_lk = sum(int(np.sum(rp["target_gt"] == 24)) for rp in rc_batches)
    print(f"\n[RISK-CALIB SPLIT] {len(rc_batches)*arena.n_envs} separate episodes ({n_rc_lk} locked samples)...", flush=True)
    frozen_fur_cal: dict[tuple[str, str], dict[str, dict]] = {}
    for bn, t_max, j_max in budget_specs:
        for p_name in policies:
            tps, gts = [], []
            for rb_i, rp in enumerate(rc_batches):
                ev = run_async_policy_episode(arena, model, rp, emp_mode_freq, p_name, t_max, j_max, args.seed + 40000 + rb_i * 13, fam_recipes=frozen_fam_recipes[bn], blind_recipe=frozen_blind_recipes[bn])
                tps.append(ev["tp_final"]); gts.append(rp["target_gt"])
            tp_c = np.concatenate(tps); gt_c = np.concatenate(gts)
            frozen_fur_cal[(p_name, bn)] = {
                "fur1": fit_conformal_fur_threshold(tp_c, gt_c, 0.01, 24),
                "fur5": fit_conformal_fur_threshold(tp_c, gt_c, 0.05, 24),
            }
        print(f"  [Risk-Calib {bn} done, elapsed={time.monotonic()-t0:.1f}s] GeoPlan tau1={frozen_fur_cal[('Geo_Plan_2Step', bn)]['fur1']['tau']:.4f} (feas={frozen_fur_cal[('Geo_Plan_2Step', bn)]['fur1']['threshold_feasible']})", flush=True)

    # 3. Held-Out Test Evaluation (4 x 360 = 1,440 paired episodes!)
    test_rng = np.random.default_rng(args.seed + 88888)
    N_tot = args.num_test_batches * arena.n_envs
    agg = {(p, bn): {"success": [], "safe": [], "bviol": [], "ticks": [], "imp_gen": [], "imp_lin": [], "imp_ang": [], "work": [],
                     "tp": [], "pred": [], "gt": [], "fam": [], "reg": [], "r_h": [], "fa": [], "slot": []}
           for p in policies for bn, _, _ in budget_specs}
    jsonl_path = out_dir / f"v4_2_{args.coverage_mode}_episodes.jsonl"
    jsonl_f = jsonl_path.open("w")

    print(f"\n[MATCHED CORE-V4.2 TEST] mode={args.coverage_mode} | mu_rail={args.mu_rail:.2f} | N={N_tot} paired async episodes...", flush=True)
    for b_idx in range(args.num_test_batches):
        tp_params = sample_episode_params(arena, args.mu_rail, test_rng)
        ep_seed = args.seed + 500000 + b_idx * 17
        for bn, t_max, j_max in budget_specs:
            for p_name in policies:
                ev = run_async_policy_episode(
                    arena, model, tp_params, emp_mode_freq, p_name, t_max, j_max, ep_seed,
                    fam_recipes=frozen_fam_recipes[bn], blind_recipe=frozen_blind_recipes[bn]
                )
                d = agg[(p_name, bn)]
                d["success"].append(ev["success"]); d["safe"].append(ev["safe_ok"]); d["bviol"].append(ev["budget_viol"])
                d["ticks"].append(ev["ticks"]); d["imp_gen"].append(ev["imp_gen"]); d["imp_lin"].append(ev["imp_lin"])
                d["imp_ang"].append(ev["imp_ang"]); d["work"].append(ev["work"]); d["tp"].append(ev["tp_final"])
                d["pred"].append(ev["pred_target"]); d["gt"].append(tp_params["target_gt"].copy())
                d["fam"].append(arena.env_family.copy()); d["reg"].append(tp_params["regime"].copy())
                d["r_h"].append(arena.env_r_hinge.copy()); d["fa"].append(ev["first_actions"].copy())
                d["slot"].append(np.arange(arena.n_envs, dtype=np.int64))

                for i in range(arena.n_envs):
                    rec_row = {
                        "ep_id": b_idx * arena.n_envs + i, "slot_id": i, "budget": bn, "policy": p_name,
                        "family": FAMILY_NAMES[int(arena.env_family[i])], "rot_id": int(arena.env_rot_id[i]),
                        "r_hinge": float(arena.env_r_hinge[i]), "regime": int(tp_params["regime"][i]),
                        "gt": int(tp_params["target_gt"][i]), "pred": int(ev["pred_target"][i]),
                        "ok": bool(ev["success"][i]), "safe": bool(ev["safe_ok"][i]), "bviol": bool(ev["budget_viol"][i]),
                        "ticks": int(ev["ticks"][i]), "imp_gen": round(float(ev["imp_gen"][i]), 3),
                        "pk_f": round(float(ev["pk_f"][i]), 2), "pk_t": round(float(ev["pk_t"][i]), 2), "pk_w": round(float(ev["pk_w"][i]), 3),
                        "stop_reason": ev["stop_reason"][i], "trace": ev["traces"][i],
                    }
                    if p_name == "Geo_Plan_2Step":
                        rec_row["step_audit"] = ev["step_audit"][i]
                    jsonl_f.write(json.dumps(rec_row) + "\n")
        print(f"  [Test Batch {b_idx+1}/{args.num_test_batches}] ({(b_idx+1)*arena.n_envs} eps done, elapsed={time.monotonic()-t0:.1f}s)", flush=True)
    jsonl_f.close()

    # Save ALL 4 budgets' raw tp_final / gt / safe_ok / success arrays for complete independent verification!
    npz_dump = {
        "slot": np.concatenate(agg[("Geo_Plan_2Step", "B_Main_650ms")]["slot"]).astype(np.int64),
        "fam": np.concatenate(agg[("Geo_Plan_2Step", "B_Main_650ms")]["fam"]).astype(np.int64),
        "r_h": np.concatenate(agg[("Geo_Plan_2Step", "B_Main_650ms")]["r_h"]).astype(np.float32),
        "reg": np.concatenate(agg[("Geo_Plan_2Step", "B_Main_650ms")]["reg"]).astype(np.int64),
    }
    for bn, _, _ in budget_specs:
        for p in policies:
            da = agg[(p, bn)]
            npz_dump[f"{bn}__{p}__tp"] = np.concatenate(da["tp"]).astype(np.float32)
            npz_dump[f"{bn}__{p}__gt"] = np.concatenate(da["gt"]).astype(np.int64)
            npz_dump[f"{bn}__{p}__safe"] = np.concatenate(da["safe"]).astype(bool)
            npz_dump[f"{bn}__{p}__succ"] = np.concatenate(da["success"]).astype(bool)
    arrays_path = out_dir / f"v4_2_{args.coverage_mode}_test_arrays.npz"
    np.savez_compressed(arrays_path, **npz_dump)

    summary = {
        "version": "matched_core_v4_2",
        "coverage_mode": args.coverage_mode, "mu_rail": args.mu_rail, "n_envs": arena.n_envs, "n_test": N_tot,
        "num_modes": 24, "num_hyp": 73, "num_actions": NUM_ACTIONS,
        "num_calib_batches": args.num_calib_batches, "num_val_batches": args.num_val_batches,
        "num_risk_calib_batches": args.num_risk_calib_batches, "n_risk_calib_locked": n_rc_lk,
        "regression_batch_indep_max_diff": reg_max_diff,
        "conditional_freq_audit": arena.cond_freq_table,
        "calib_action_coverage": calib_act_cov,
        "twin_unload_vs_hold_audit": twin_audit,
        "b3_ensemble_stats": b3_stats,
        "emp_mode_freq": [round(float(x), 5) for x in emp_mode_freq],
        "frozen_fam_recipes": {bn: {FAMILY_NAMES[f]: r for f, r in d.items()} for bn, d in frozen_fam_recipes.items()},
        "frozen_blind_recipes": frozen_blind_recipes,
        "frozen_best_blind": frozen_best_blind,
        "budgets": {},
    }

    print("\n" + "=" * 138)
    print(f"MATCHED CORE-V4.2 SCORECARD | mode={args.coverage_mode} | mu_rail={args.mu_rail:.2f} | N={N_tot} (360 isotropic slots) | RC_lk={n_rc_lk}")
    print("=" * 138)

    for bn, t_max, j_max in budget_specs:
        print(f"\n--- Budget {bn}: T_max={t_max*CTRL_DT*1000:.0f} ms ({t_max}t), J_max={j_max:.1f} N*s ---")
        print(f"  {'Policy':20s} | {'SafeJointID [SlotCI]':>22s} | {'Safe':>5s} | {'BViol':>5s} | {'FUR':>5s} | {'UR@1%F(tFUR)':>13s} | {'NLL':>5s} | {'ECE':>5s} | {'Time':>6s} | {'J_gen':>5s}")
        b_res = {}
        succ_map = {}
        slots_arr = np.concatenate(agg[("Geo_Plan_2Step", bn)]["slot"])
        for p in policies:
            da = agg[(p, bn)]
            s = np.concatenate(da["success"]).astype(np.float64)
            sf = np.concatenate(da["safe"]).astype(np.float64)
            bv = np.concatenate(da["bviol"]).astype(np.float64)
            tk = np.concatenate(da["ticks"]).astype(np.float64)
            ig = np.concatenate(da["imp_gen"]).astype(np.float64)
            il = np.concatenate(da["imp_lin"]).astype(np.float64)
            ia = np.concatenate(da["imp_ang"]).astype(np.float64)
            wk = np.concatenate(da["work"]).astype(np.float64)
            tp = np.concatenate(da["tp"])
            gt = np.concatenate(da["gt"])
            pr = np.concatenate(da["pred"])
            fam = np.concatenate(da["fam"])
            reg = np.concatenate(da["reg"])
            r_h = np.concatenate(da["r_h"])
            fa = np.concatenate(da["fa"])

            m, lo, hi = bootstrap_ci(s, cluster_ids=slots_arr)
            m_ep, lo_ep, hi_ep = bootstrap_ci(s, cluster_ids=None)
            succ_map[p] = s
            lk_m = (gt == 24)
            un_m = ~lk_m
            fur = float(np.mean((pr != 24)[lk_m]))
            unlk_rec = float(np.mean(s[un_m]))
            rc1 = evaluate_risk_controlled(tp, gt, sf > 0.5, frozen_fur_cal[(p, bn)]["fur1"], 24)
            rc5 = evaluate_risk_controlled(tp, gt, sf > 0.5, frozen_fur_cal[(p, bn)]["fur5"], 24)
            nll, ece = compute_nll_ece(tp, gt)

            fa_valid = fa[fa >= 0]
            fa_dist = {}
            if len(fa_valid) > 0:
                vals, cnts = np.unique(fa_valid, return_counts=True)
                order = np.argsort(-cnts)[:6]
                fa_dist = {ACTIONS[int(vals[k])]["name"]: round(float(cnts[k] / len(fa_valid)), 3) for k in order}

            b_res[p] = {
                "success": round(m, 4), "ci95_slot_clustered": [round(lo, 4), round(hi, 4)],
                "ci95_episode": [round(lo_ep, 4), round(hi_ep, 4)],
                "safe_rate": round(float(np.mean(sf)), 4),
                "budget_viol_rate": round(float(np.mean(bv)), 4),
                "max_imp_excess": round(float(np.max(ig - j_max)), 4),
                "false_unlock_rate": round(fur, 4),
                "unlocked_recall": round(unlk_rec, 4),
                "target_nll": nll, "target_ece": ece,
                "risk_ctrl_fur1": rc1, "risk_ctrl_fur5": rc5,
                "mean_time_ms": round(float(np.mean(tk) * CTRL_DT * 1000.0), 1),
                "mean_imp_gen_Ns": round(float(np.mean(ig)), 3),
                "mean_imp_lin_Ns": round(float(np.mean(il)), 3),
                "mean_imp_ang_Nms": round(float(np.mean(ia)), 3),
                "mean_work_J": round(float(np.mean(wk)), 3),
                "first_action_top6": fa_dist,
                "by_family": {FAMILY_NAMES[fi]: round(float(np.mean(s[fam == fi])), 4) for fi in range(5)},
                "by_regime": {["Free", "HighRes", "ElasticLk", "RigidLk"][ri]: round(float(np.mean(s[reg == ri])), 4) for ri in range(4)},
                "hinged_doors_only": round(float(np.mean(s[(fam == 2) & (r_h > 0.0)])), 4),
            }
            print(
                f"  {p:20s} | {100*m:5.1f}% [{100*lo:5.1f}%,{100*hi:5.1f}%] | {100*np.mean(sf):4.1f}% | "
                f"{100*np.mean(bv):4.1f}% | {100*fur:4.1f}% | {100*rc1['unlk_rec']:5.1f}%({100*rc1['test_fur']:4.1f}%) | "
                f"{nll:5.3f} | {ece:5.3f} | {np.mean(tk)*CTRL_DT*1000:6.1f} | {np.mean(ig):5.2f}"
            )

        fam_arr = np.concatenate(agg[("Geo_Plan_2Step", bn)]["fam"])
        rh_arr = np.concatenate(agg[("Geo_Plan_2Step", bn)]["r_h"])
        best_blind = frozen_best_blind[bn]
        diffs = {}
        for tag, a_p, b_p in [
            ("GeoPlan_vs_BestBlind", "Geo_Plan_2Step", best_blind),
            ("GeoOpt_vs_BlindOpt", "Geo_Opt_NonAdaptive", "Blind_Emp_Opt"),
            ("GeoPlan_vs_BlindPlan", "Geo_Plan_2Step", "Blind_Emp_Plan"),
            ("GeoPlan_vs_GeoOpt", "Geo_Plan_2Step", "Geo_Opt_NonAdaptive"),
            ("GeoPlan_vs_FixedRamp", "Geo_Plan_2Step", "Geo_Fixed_Ramp"),
            ("GeoPlan_vs_Shuffled", "Geo_Plan_2Step", "Geo_Shuffled_Plan"),
        ]:
            dm, dlo, dhi = bootstrap_ci(succ_map[a_p] - succ_map[b_p], cluster_ids=slots_arr)
            diffs[tag] = {"other": b_p, "pp_slot_ci": [round(100*dm, 2), round(100*dlo, 2), round(100*dhi, 2)]}
        hinge_m = (fam_arr == 2) & (rh_arr > 0.0)
        hm, hlo, hhi = bootstrap_ci((succ_map["Geo_Plan_2Step"] - succ_map[best_blind])[hinge_m], cluster_ids=slots_arr[hinge_m])
        diffs["HingedOnly_vs_BestBlind"] = {"other": best_blind, "pp_slot_ci": [round(100*hm, 2), round(100*hlo, 2), round(100*hhi, 2)]}

        print(
            f"  >> 2x2 Contrasts (Val-Frozen BestBlind={best_blind}, Slot-Clustered CI): "
            f"GeoPlan-BestBlind={diffs['GeoPlan_vs_BestBlind']['pp_slot_ci'][0]:+.1f}pp [{diffs['GeoPlan_vs_BestBlind']['pp_slot_ci'][1]:+.1f},{diffs['GeoPlan_vs_BestBlind']['pp_slot_ci'][2]:+.1f}] | "
            f"GeoPlan-GeoOpt={diffs['GeoPlan_vs_GeoOpt']['pp_slot_ci'][0]:+.1f}pp [{diffs['GeoPlan_vs_GeoOpt']['pp_slot_ci'][1]:+.1f},{diffs['GeoPlan_vs_GeoOpt']['pp_slot_ci'][2]:+.1f}] | "
            f"HingedOnly={diffs['HingedOnly_vs_BestBlind']['pp_slot_ci'][0]:+.1f}pp"
        )
        if bn == "B_Main_650ms":
            print(f"  >> Blind_Emp_Plan First-Action Top-6: {b_res['Blind_Emp_Plan']['first_action_top6']}")
            for fn in FAMILY_NAMES:
                print(
                    f"     {fn:11s}: GeoPlan={100*b_res['Geo_Plan_2Step']['by_family'][fn]:5.1f}% | GeoOpt={100*b_res['Geo_Opt_NonAdaptive']['by_family'][fn]:5.1f}% | "
                    f"FixedRamp={100*b_res['Geo_Fixed_Ramp']['by_family'][fn]:5.1f}% | BlindPlan={100*b_res['Blind_Emp_Plan']['by_family'][fn]:5.1f}% | BlindOpt={100*b_res['Blind_Emp_Opt']['by_family'][fn]:5.1f}%"
                )
        summary["budgets"][bn] = {"T_max_ms": round(t_max * CTRL_DT * 1000.0, 1), "J_max_Ns": j_max, "results": b_res, "paired_diffs": diffs}

    out_json = out_dir / f"v4_2_{args.coverage_mode}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n[MATCHED CORE-V4.2 ({args.coverage_mode}) DONE in {time.monotonic()-t0:.1f}s] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
