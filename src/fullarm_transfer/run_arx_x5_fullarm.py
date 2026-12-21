"""Task 5 (Astra SAC Approved): ARX X5 Full-Arm Isaac Lab Verification (120 Paired Scenes x 4 Policies = 480 Rollouts).

Implements ALL SIX Mandatory Astra SAC Requirements (Sec. 4):
  1. True Full-Arm Physics Execution:
       - Gravity ON (0, 0, -9.81 m/s^2, disable_gravity=False), real ARX X5 link inertias,
         actuator dynamics (stiffness=1200, damping=85, effort_limit=35 N*m, vel_limit=4.0 rad/s),
         real self-collisions & contact solving, real PhysX Prismatic/Revolute mechanism joints.
       - Probing wrenches executed STRICTLY through the 6-DoF ARX X5 arm joints via Khatib
         operational-space torque control + decoupled Cartesian damping + 1-tick actuation delay (ZERO direct force on object!).
  2. Frozen Decision System:
       - Frozen Core-v4.2 B3 ensemble (beta=0.30), frozen 37-action library, frozen stopping rule,
         frozen Phase-D vision checkpoints (DINOv2_RGB, PointNet2_XYZ) & frozen Phase-D conformal tau1!
       - ZERO parameter tuning on the 120 formal scenes (independent --mode smoke for engineering bring-up).
  3. Strictly Causal Sensing:
       - Wrist F/T measured via CausalGravityWrenchCompensator on link6 incoming joint force using ONLY
         ARX X5 URDF distal link inertial parameters + gravity + backward finite differences + tare.
       - ZERO privileged object joint state, hidden regime, or simulator net-contact-force API fed to policy!
  4. Separate Approach Timing vs 650 ms Probing Budget:
       - cuRobo v2 IK (X5IKPlanner), approach & finger grasp included in end-to-end denominator & total time;
         650 ms (39 ticks) / 10.5 N*s probing budget starts strictly upon verified stable grasp contact.
  5. Real Executed Safety & Impulse Accounting:
       - Core limits (32 N, 4.48 N*m, L_char=0.14 m, W_norm=32/24) + ARX X5 physical joint limits checked
         on REAL executed wrist wrench & joint states; impulse integrated from REAL executed wrench.
  6. All Failures Counted in End-to-End Denominator:
       - IK_FAIL, APPROACH_COLLISION, GRASP_FAIL, GRASP_SLIP, JOINT_LIMIT, SAFE_WRENCH_VIOL,
         BUDGET_VIOL, and MISIDENT logged by stage and counted as end-to-end failure; also reports
         conditional accuracy on grasp-succeeded scenes + 30-mechanism clustered paired bootstrap CIs
         + Wilson 95% CI on locked false unlocks (explicitly acknowledging 0/60 => 4.87% one-sided bound).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
ap.add_argument("--b3_ckpt", required=True)
ap.add_argument("--vision_dir", required=True, help="Full Phase-D results dir containing ckpt/preds & analysis JSON")
ap.add_argument("--data_dir", required=True, help="Full Phase-D data dir for empirical prior & zero-overlap audit")
ap.add_argument("--vision_seed", type=int, default=2026)
ap.add_argument("--scene_seed", type=int, default=77001, help="Pre-registered fresh seed for 30 independent ARX mechanisms")
ap.add_argument("--out_dir", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import carb.settings
import numpy as np
import torch
import torch.nn.functional as F
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils.math import matrix_from_quat, quat_conjugate, quat_mul

carb.settings.get_settings().set("/rtx/rendermode", "RayTracedLighting")

ROBOROOKIE_ROOT = Path("/media/hznu-303/sde/xfy/roborookie_ws/RoboRookie")
ASSETS_DIR = Path("/media/hznu-303/sde/xfy/roborookie_ws/assets")
ACTIVE_B1_ROOT = Path("/media/hznu-303/sde/xfy/roborookie_ws/bicontact_v2/active_b1")
for _p in (str(ROBOROOKIE_ROOT), str(ACTIVE_B1_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roborookie.core import (
    ArmIK, PHYSICS_DT, Q_FRONT, Q_TOP_X, REST_Q, TABLE_Z, TIP_OFFSET_LOCAL,
    quat_axis_angle_error, resolve_x5_usd_path, slerp_quat,
)
from roborookie.x5_ik import X5_JOINT_LIMITS, make_x5_planner, solve_tip

# Import exact frozen model definitions from Phase D & Core-v4.2 (zero duplication drift!)
from train_eval_vision_priors import VisionPriorModel

CTRL_DT = 1.0 / 60.0
SUBSTEPS = 4
PHYS_DT = CTRL_DT / SUBSTEPS
L_CHAR = 0.14
F_SAFE = 32.0
T_SAFE = 4.48
W_SAFE_NORM = 32.0 / 24.0
G_VEC = np.array([0.0, 0.0, -9.81], dtype=np.float64)
T_MAX_TICKS = 39
J_MAX_NS = 10.5

FAMILY_NAMES = ["Drawer", "Slider", "OffsetDoor", "RotaryKnob", "PushLatch"]
REGIME_NAMES = ["Free", "HighRes", "ElasticLk", "RigidLk"]
LOCAL_FAMILY_CANDIDATES = {0: [2, 3], 1: [0, 1], 2: [2, 12, 13], 3: [8, 9, 3], 4: [3, 4, 6]}

DIRS_12 = np.zeros((12, 6), dtype=np.float64)
for _i in range(6):
    DIRS_12[2 * _i, _i] = +1.0
    DIRS_12[2 * _i + 1, _i] = -1.0

CUBIC_ROTS = [
    np.array([[+1.0,  0.0,  0.0], [ 0.0, +1.0,  0.0], [ 0.0,  0.0, +1.0]], dtype=np.float64),  # rot0: front=+Y
    np.array([[ 0.0,  0.0, -1.0], [ 0.0, -1.0,  0.0], [-1.0,  0.0,  0.0]], dtype=np.float64),  # rot1: front=-Y
    np.array([[ 0.0, +1.0,  0.0], [+1.0,  0.0,  0.0], [ 0.0,  0.0, -1.0]], dtype=np.float64),  # rot2: front=+X
    np.array([[ 0.0, -1.0,  0.0], [ 0.0,  0.0, -1.0], [+1.0,  0.0,  0.0]], dtype=np.float64),  # rot3: front=-Z
    np.array([[-1.0,  0.0,  0.0], [ 0.0,  0.0, +1.0], [ 0.0, +1.0,  0.0]], dtype=np.float64),  # rot4: front=+Z
    np.array([[ 0.0,  0.0, +1.0], [-1.0,  0.0,  0.0], [ 0.0, -1.0,  0.0]], dtype=np.float64),  # rot5: front=-X
]

# Exact 37-action library matching Core-v4.2 / Phase D (g_des in generalized Newtons: [F_N, Tau_Nm / L_CHAR]!)
ACTIONS = []
for _d in range(12):
    ACTIONS.append({"id": len(ACTIONS), "name": f"GENTLE_{_d}", "g_des": (12.0 * DIRS_12[_d]).astype(np.float32), "ticks": 8})
for _d in range(12):
    ACTIONS.append({"id": len(ACTIONS), "name": f"FIRM_{_d}", "g_des": (24.0 * DIRS_12[_d]).astype(np.float32), "ticks": 12})
for _rid in range(6):
    _R = CUBIC_ROTS[_rid]
    _fy = _R @ np.array([0.0, 11.0, 0.0])
    _tz_l = _R @ np.array([0.0, 0.0, +2.1 / L_CHAR])
    _tz_r = _R @ np.array([0.0, 0.0, -2.1 / L_CHAR])
    ACTIONS.append({"id": len(ACTIONS), "name": f"TD_{_rid}_L", "g_des": np.concatenate([_fy, _tz_l]).astype(np.float32), "ticks": 10})
    ACTIONS.append({"id": len(ACTIONS), "name": f"TD_{_rid}_R", "g_des": np.concatenate([_fy, _tz_r]).astype(np.float32), "ticks": 10})
ACT_UNLOAD = len(ACTIONS)  # 36
ACTIONS.append({"id": ACT_UNLOAD, "name": "UNLOAD", "g_des": np.zeros(6, dtype=np.float32), "ticks": 7})
ACTIVE_ACTION_IDS = list(range(len(ACTIONS)))


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return q.astype(np.float64)


def map_local_mode_to_tcp_mode(local_mode: int, rot_id: int) -> int:
    R = CUBIC_ROTS[rot_id]
    if local_mode < 6:
        return int(np.argmax(DIRS_12[:6, :3] @ (R @ DIRS_12[local_mode, :3])))
    if local_mode < 12:
        return 6 + int(np.argmax(DIRS_12[6:12, 3:6] @ (R @ DIRS_12[local_mode, 3:6])))
    return 12 + rot_id * 2 + (0 if local_mode == 12 else 1)


def _seed_from_key(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


# =====================================================================
# Frozen Core-v4.2 B3 Observation Model & 2-Step Planner (Exact Bit-for-Bit Match!)
# =====================================================================
class _SingleObsMLP(torch.nn.Module):
    def __init__(self, in_dim: int, y_dim: int = 12):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(in_dim, 176), torch.nn.SiLU(), torch.nn.Linear(176, 176), torch.nn.SiLU())
        self.mu_head = torch.nn.Linear(176, y_dim); self.logvar_head = torch.nn.Linear(176, y_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x); return self.mu_head(z), torch.clamp(self.logvar_head(z), min=-5.0, max=2.5)


class HistoryConditionedEnsembleObsModel(torch.nn.Module):
    def __init__(self, n_ens: int = 5, y_dim: int = 12):
        super().__init__()
        self.register_buffer("hyp_feat", torch.zeros((73, 11), dtype=torch.float32))
        self.register_buffer("act_feat", torch.zeros((37, 8), dtype=torch.float32))
        self.members = torch.nn.ModuleList([_SingleObsMLP(46, y_dim) for _ in range(n_ens)])
        self.beta_temp = 0.30

    def _build_x(self, h_idx: torch.Tensor, a_idx: torch.Tensor, state_ctx: torch.Tensor) -> torch.Tensor:
        hf = self.hyp_feat[h_idx]; af = self.act_feat[a_idx]
        align = torch.sum(hf[:, :6] * af[:, :6], dim=-1, keepdim=True)
        d_proj = torch.sum(hf[:, :6] * state_ctx[:, :6], dim=-1, keepdim=True)
        return torch.cat([hf, af, state_ctx, align, d_proj], dim=-1)

    def forward(self, h_idx: torch.Tensor, a_idx: torch.Tensor, state_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mu_ens, var_ens) in variance space for clean downstream NLL/planning."""
        x = self._build_x(h_idx, a_idx, state_ctx)
        mus, vars_ = [], []
        for m in self.members:
            mu_i, lv_i = m(x); mus.append(mu_i); vars_.append(torch.exp(lv_i))
        mu_st = torch.stack(mus, dim=0); var_st = torch.stack(vars_, dim=0)
        mu_ens = mu_st.mean(dim=0)
        var_tot = var_st.mean(dim=0) + ((mu_st - mu_ens.unsqueeze(0)) ** 2).mean(dim=0) + 1e-4
        return mu_ens, var_tot


def visual_prior_to_b3(q_vis: torch.Tensor, q_emp: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(q_vis, min=1e-4); q = q / q.sum(dim=-1, keepdim=True)
    post = torch.zeros((q.shape[0], 73), device=q.device, dtype=torch.float32)
    for m in range(24):
        post[:, 3 * m] = 0.25 * q[:, m]
        post[:, 3 * m + 1] = 0.25 * q[:, m]
        post[:, 3 * m + 2] = 0.25 * q[:, m]
    post[:, 72] = 0.25
    return post / post.sum(dim=-1, keepdim=True)


def posterior_to_target_probs(post: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((post.shape[0], 25), device=post.device, dtype=post.dtype)
    for m in range(24):
        out[:, m] = post[:, 3 * m] + post[:, 3 * m + 1]
    out[:, 24] = post[:, 72] + sum(post[:, 3 * m + 2] for m in range(24))
    return out


@torch.no_grad()
def bayesian_update_single(model: HistoryConditionedEnsembleObsModel, post: torch.Tensor, act_id: int, ctx_1: torch.Tensor, y_1: torch.Tensor) -> torch.Tensor:
    dev = post.device
    h_idx = torch.arange(73, device=dev, dtype=torch.long)
    a_idx = torch.full((73,), int(act_id), device=dev, dtype=torch.long)
    mu, var = model(h_idx, a_idx, ctx_1.expand(73, -1))
    ll = -0.5 * (((y_1.expand(73, -1) - mu) ** 2) / var + torch.log(var)).sum(dim=-1)
    log_p = torch.log(torch.clamp(post[0], min=1e-12)) + model.beta_temp * ll
    log_p = log_p - log_p.max()
    p_new = torch.exp(log_p)
    return (p_new / p_new.sum()).unsqueeze(0)


@torch.inference_mode()
def select_2step_action_single(
    model: HistoryConditionedEnsembleObsModel,
    post: torch.Tensor,
    ctx_base: torch.Tensor,
    rem_ticks: int,
    rem_imp: float,
    avail_acts: list[int],
    crn_eps: torch.Tensor,
    fur_penalty: float = 0.25,
) -> int:
    """Exact frozen Core-v4.2 2-step value-of-information planner for 1 active ARX X5 episode."""
    dev = post.device
    # Conservative impulse feasibility matching Core-v4.2
    feas = []
    for a in avail_acts:
        t_a = ACTIONS[a]["ticks"]
        g_norm = float(np.linalg.norm(ACTIONS[a]["g_des"]))
        imp_est = 0.0 if a == ACT_UNLOAD else (0.96 * g_norm * (t_a * CTRL_DT) + 0.16)
        if t_a <= rem_ticks and imp_est <= rem_imp:
            feas.append(a)
    if not feas:
        return ACT_UNLOAD if (7 <= rem_ticks) else -1

    h_idx_all = torch.arange(73, device=dev, dtype=torch.long)
    A = len(feas)
    a_t = torch.tensor(feas, device=dev, dtype=torch.long)
    h_rep = h_idx_all.unsqueeze(0).expand(A, 73).reshape(-1)
    a_rep = a_t.unsqueeze(1).expand(A, 73).reshape(-1)
    ctx_rep = ctx_base.expand(A * 73, -1)
    mu_all, var_all = model(h_rep, a_rep, ctx_rep)
    mu_all = mu_all.view(A, 73, 12); var_all = var_all.view(A, 73, 12)

    # Top-4 1-step EIG filter -> full 2-step lookahead
    p0 = post[0]  # (73,)
    y_sim = mu_all + torch.sqrt(var_all) * crn_eps[0].unsqueeze(0)  # (A, 73, 12)
    # Pairwise log-likelihood: (A, 73_sim, 73_hyp)
    diff = y_sim.unsqueeze(2) - mu_all.unsqueeze(1)
    ll = -0.5 * ((diff * diff) / var_all.unsqueeze(1) + torch.log(var_all.unsqueeze(1))).sum(dim=-1)
    lp1 = torch.log(torch.clamp(p0, min=1e-12)).view(1, 1, 73) + model.beta_temp * ll
    lp1 = lp1 - lp1.max(dim=-1, keepdim=True).values
    p1 = torch.exp(lp1); p1 = p1 / p1.sum(dim=-1, keepdim=True)  # (A, 73_sim, 73_hyp)

    # Target utility at step 1
    tp1 = torch.zeros((A, 73, 25), device=dev)
    for m in range(24):
        tp1[:, :, m] = p1[:, :, 3 * m] + p1[:, :, 3 * m + 1]
    tp1[:, :, 24] = p1[:, :, 72] + sum(p1[:, :, 3 * m + 2] for m in range(24))
    u1_max = tp1.max(dim=-1).values
    p_lk1 = tp1[:, :, 24]
    p_un1 = tp1[:, :, :24].max(dim=-1).values
    val1 = (p0.view(1, 73) * (u1_max - fur_penalty * torch.where(p_un1 > p_lk1, p_lk1, torch.zeros_like(p_lk1)))).sum(dim=-1)

    k_top = min(4, A)
    top_idx = torch.topk(val1, k=k_top).indices.tolist()
    best_a = feas[top_idx[0]]; best_val = float(val1[top_idx[0]].item())

    # 2nd-step lookahead for top-4 actions when remaining budget allows a 2nd action
    for loc_i in top_idx:
        a1 = feas[loc_i]
        rt2 = rem_ticks - ACTIONS[a1]["ticks"]
        g1 = float(np.linalg.norm(ACTIONS[a1]["g_des"]))
        rj2 = rem_imp - (0.0 if a1 == ACT_UNLOAD else 0.96 * g1 * (ACTIONS[a1]["ticks"] * CTRL_DT))
        if rt2 < 7 or rj2 <= 0.16:
            v_tot = float(val1[loc_i].item())
            if v_tot > best_val:
                best_val = v_tot; best_a = a1
            continue
        # Sample top-8 most likely hypotheses under p0 to keep 2nd-step lookahead fast (<2ms/decision!)
        top_h = torch.topk(p0, k=min(8, 73)).indices
        w_h = p0[top_h]; w_h = w_h / w_h.sum()
        p1_sub = p1[loc_i, top_h]  # (K, 73)
        y1_sub = y_sim[loc_i, top_h]  # (K, 12): [dd*100, g/24]
        ctx2 = ctx_base.expand(len(top_h), -1).clone()
        ctx2[:, 0:6] = ctx2[:, 0:6] + y1_sub[:, 0:6]
        ctx2[:, 12:18] = y1_sub[:, 6:12]

        feas2 = [a2 for a2 in feas if ACTIONS[a2]["ticks"] <= rt2 and (0.0 if a2 == ACT_UNLOAD else (0.96 * float(np.linalg.norm(ACTIONS[a2]["g_des"])) * (ACTIONS[a2]["ticks"] * CTRL_DT) + 0.16)) <= rj2]
        if not feas2:
            v_tot = float(val1[loc_i].item())
        else:
            # Evaluate candidate 2nd actions (prefer UNLOAD + top-6 distinct directions by 1-step EIG)
            cand2 = feas2[:8] if ACT_UNLOAD in feas2[:8] else (feas2[:7] + ([ACT_UNLOAD] if ACT_UNLOAD in feas2 else []))
            best_v2_per_h = torch.full((len(top_h),), -1e9, device=dev)
            for a2 in cand2:
                a2_rep = torch.full((len(top_h) * 73,), int(a2), device=dev, dtype=torch.long)
                h2_rep = h_idx_all.unsqueeze(0).expand(len(top_h), 73).reshape(-1)
                c2_rep = ctx2.unsqueeze(1).expand(len(top_h), 73, 25).reshape(-1, 25)
                mu2, var2 = model(h2_rep, a2_rep, c2_rep)
                mu2 = mu2.view(len(top_h), 73, 12); var2 = var2.view(len(top_h), 73, 12)
                # Expected posterior accuracy using mean observation under true hypothesis h_k
                y2_true = mu2[torch.arange(len(top_h), device=dev), top_h]  # (K, 12)
                diff2 = y2_true.unsqueeze(1) - mu2
                ll2 = -0.5 * ((diff2 * diff2) / var2 + torch.log(var2)).sum(dim=-1)
                lp2 = torch.log(torch.clamp(p1_sub, min=1e-12)) + model.beta_temp * ll2
                lp2 = lp2 - lp2.max(dim=-1, keepdim=True).values
                p2 = torch.exp(lp2); p2 = p2 / p2.sum(dim=-1, keepdim=True)
                tp2 = posterior_to_target_probs(p2)
                u2 = tp2.max(dim=-1).values - fur_penalty * torch.where(tp2[:, :24].max(dim=-1).values > tp2[:, 24], tp2[:, 24], torch.zeros_like(tp2[:, 24]))
                best_v2_per_h = torch.maximum(best_v2_per_h, u2)
            v_tot = float((w_h * best_v2_per_h).sum().item())
        if v_tot > best_val:
            best_val = v_tot; best_a = a1
    return best_a


# =====================================================================
# Strictly Causal Gravity + Distal Inertia Wrist F/T Compensator
# =====================================================================
class CausalGravityWrenchCompensator:
    """Astra Sec. 4 Req. ③: Strictly causal 6-axis wrist F/T compensator WITH TRUE GRAVITY ON!

    Uses ONLY ARX X5 URDF distal link inertial parameters (link6, camera_base, camera, link7, link8),
    known gravity g=(0, 0, -9.81), and backward finite differences of body COM velocities.
    Transforms compensated 6D wrench cleanly to fingertip TCP p_tcp = p_l6 + R6 @ TIP_OFFSET_LOCAL.
    """

    def __init__(self, arm: Articulation, dt: float = CTRL_DT):
        self.arm = arm
        self.dt = float(dt)
        names = list(arm.body_names)
        self.l6 = arm.find_bodies("link6")[0][0]
        self.distal_ids = [names.index(n) for n in ("link6", "camera_base", "camera", "link7", "link8") if n in names]
        self.masses = arm.root_physx_view.get_masses()[0].detach().cpu().numpy().astype(np.float64)
        inert_raw = arm.root_physx_view.get_inertias()[0].detach().cpu().numpy().astype(np.float64)
        self.inert_loc = {bi: inert_raw[bi].reshape(3, 3) for bi in self.distal_ids}
        self.tip_off = TIP_OFFSET_LOCAL.detach().cpu().numpy().astype(np.float64)
        self.v_prev: dict[int, np.ndarray] = {}
        self.w_prev: dict[int, np.ndarray] = {}
        self.tare_6 = np.zeros(6, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.tare_6 = np.zeros(6, dtype=np.float64)
        self.capture_prev_vel()

    def capture_prev_vel(self) -> None:
        """Call right before the final physics substep so ac = (v_sub4 - v_sub3) / PHYS_DT matches instantaneous F/T!"""
        for bi in self.distal_ids:
            self.v_prev[bi] = self.arm.data.body_com_vel_w[0, bi, :3].detach().cpu().numpy().astype(np.float64)
            self.w_prev[bi] = self.arm.data.body_com_vel_w[0, bi, 3:6].detach().cpu().numpy().astype(np.float64)

    def read_raw_comp_tcp(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (g6_tcp_world, p_tcp_world, R6) where g6 = [F_arm_to_env (N), Tau_arm_to_env_about_tcp (N*m)]."""
        inc = self.arm.root_physx_view.get_link_incoming_joint_force()[0, self.l6].detach().cpu().numpy().astype(np.float64)
        pose6 = self.arm.data.body_pose_w[0, self.l6]
        p_l6 = pose6[:3].detach().cpu().numpy().astype(np.float64)
        R6 = matrix_from_quat(pose6[3:7].unsqueeze(0))[0].detach().cpu().numpy().astype(np.float64)
        f_raw = R6 @ inc[:3]
        t_raw = R6 @ inc[3:6]

        f_in = np.zeros(3, dtype=np.float64)
        t_in = np.zeros(3, dtype=np.float64)
        for bi in self.distal_ids:
            vc = self.arm.data.body_com_vel_w[0, bi, :3].detach().cpu().numpy().astype(np.float64)
            wc = self.arm.data.body_com_vel_w[0, bi, 3:6].detach().cpu().numpy().astype(np.float64)
            pc = self.arm.data.body_com_pos_w[0, bi].detach().cpu().numpy().astype(np.float64)
            qb = self.arm.data.body_com_quat_w[0, bi].unsqueeze(0)
            Rb = matrix_from_quat(qb)[0].detach().cpu().numpy().astype(np.float64)
            Iw = Rb @ self.inert_loc[bi] @ Rb.T

            ac = (vc - self.v_prev[bi]) / self.dt
            alp = (wc - self.w_prev[bi]) / self.dt
            ma_eff = self.masses[bi] * (ac - G_VEC)
            f_in += ma_eff
            t_in += np.cross(pc - p_l6, ma_eff) + (Iw @ alp) + np.cross(wc, Iw @ wc)
            self.v_prev[bi] = vc.copy()
            self.w_prev[bi] = wc.copy()

        f_corr = f_raw - f_in
        t_l6 = t_raw - t_in
        r_tip = R6 @ self.tip_off
        p_tcp = p_l6 + r_tip
        t_tcp = t_l6 - np.cross(r_tip, f_corr)
        return np.concatenate([f_corr, t_tcp]), p_tcp, R6

    def step_and_read_tared(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g6, p_tcp, R6 = self.read_raw_comp_tcp()
        return (g6 - self.tare_6), p_tcp, R6


# =====================================================================
# Real ARX X5 Scene Mounts (All 6 Exact CUBIC_ROTS Reachable!)
# =====================================================================
def get_mount_config(rot_id: int) -> dict:
    """Returns physically reachable ARX X5 base pose, mechanism handle pose, and grasp orientation for rot_id 0..5.

    In ALL 6 orientations, the robot probe frame is the EXACT world frame (CUBIC_ROTS[rot_id] zero-shot!).
    Base positions keep the handle cleanly inside ARX X5's 0.40-0.48 m dexterous workspace with clear approach.
    """
    # ARX X5 link6 local +X = finger pointing direction, local +Y = finger opening axis
    def _q_from_xy(x_dir, y_dir):
        x = np.array(x_dir, dtype=np.float64); x /= np.linalg.norm(x)
        y = np.array(y_dir, dtype=np.float64); y = y - np.dot(y, x) * x; y /= np.linalg.norm(y)
        z = np.cross(x, y)
        return rotmat_to_quat_wxyz(np.stack([x, y, z], axis=1))

    if rot_id == 0:    # front = +Y: mobile base approaches from +Y facing -Y
        return {"base_pos": (0.0, +0.44, TABLE_Z), "base_rot": (0.7071068, 0.0, 0.0, -0.7071068),
                "handle_pos": (0.0, +0.02, 1.00), "approach_dir": np.array([0.0, +1.0, 0.0]),
                "grasp_q": _q_from_xy([0, -1, 0], [1, 0, 0])}
    elif rot_id == 1:  # front = -Y: standard base at -Y facing +Y
        return {"base_pos": (0.0, -0.44, TABLE_Z), "base_rot": (0.7071068, 0.0, 0.0, +0.7071068),
                "handle_pos": (0.0, -0.02, 1.00), "approach_dir": np.array([0.0, -1.0, 0.0]),
                "grasp_q": Q_FRONT.detach().cpu().numpy().astype(np.float64)}
    elif rot_id == 2:  # front = +X: mobile base at +X facing -X
        return {"base_pos": (+0.44, 0.0, TABLE_Z), "base_rot": (0.0, 0.0, 0.0, 1.0),
                "handle_pos": (+0.02, 0.0, 1.00), "approach_dir": np.array([+1.0, 0.0, 0.0]),
                "grasp_q": _q_from_xy([-1, 0, 0], [0, -1, 0])}
    elif rot_id == 3:  # front = -X (CUBIC_ROTS[3] @ [0,1,0] = [-1,0,0]): mobile base at -X facing +X
        return {"base_pos": (-0.44, 0.0, TABLE_Z), "base_rot": (1.0, 0.0, 0.0, 0.0),
                "handle_pos": (-0.02, 0.0, 1.00), "approach_dir": np.array([-1.0, 0.0, 0.0]),
                "grasp_q": _q_from_xy([+1, 0, 0], [0, +1, 0])}
    elif rot_id == 4:  # front = +Z (tabletop facing UP): verified reachable Q_TOP_X at z=0.90!
        return {"base_pos": (0.0, -0.44, TABLE_Z), "base_rot": (0.7071068, 0.0, 0.0, +0.7071068),
                "handle_pos": (0.0, -0.08, 0.90), "approach_dir": np.array([0.0, 0.0, +1.0]),
                "grasp_q": Q_TOP_X.detach().cpu().numpy().astype(np.float64)}
    else:              # rot_id == 5, front = -Z (CUBIC_ROTS[5] @ [0,1,0] = [0,0,-1], under-cabinet facing DOWN): wrist camera rolled downward!
        return {"base_pos": (0.0, -0.44, TABLE_Z), "base_rot": (0.7071068, 0.0, 0.0, +0.7071068),
                "handle_pos": (0.0, -0.02, 1.00), "approach_dir": np.array([0.0, -1.0, 0.0]),
                "grasp_q": _q_from_xy([0, +1, 0], [-1, 0, 0])}


def make_pbr_mat(stage, path: str, rgb: tuple[float, float, float], rough: float, metal: float):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def bind_grip_phys_mat(stage, prim_path: str) -> None:
    pmat_path = "/World/Mats/HighGripPhysMat"
    if not stage.GetPrimAtPath(pmat_path).IsValid():
        pmat = UsdShade.Material.Define(stage, pmat_path)
        pm = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
        pm.CreateStaticFrictionAttr(3.5); pm.CreateDynamicFrictionAttr(3.0); pm.CreateRestitutionAttr(0.0)
        px = PhysxSchema.PhysxMaterialAPI.Apply(pmat.GetPrim())
        px.CreateFrictionCombineModeAttr("max"); px.CreateRestitutionCombineModeAttr("min")
    else:
        pmat = UsdShade.Material.Get(stage, pmat_path)
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(prim_path)).Bind(pmat, UsdShade.Tokens.strongerThanDescendants, "physics")


def add_visual_box(stage, path: str, pos, scale, mat, collide: bool = False):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(c.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*scale))
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def add_visual_cyl(stage, path: str, pos, radius: float, height: float, axis: str, mat, collide: bool = False):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius)); c.CreateHeightAttr(float(height)); c.CreateAxisAttr(axis)
    UsdGeom.Xformable(c.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*pos))
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def sample_arx_mechanism_spec(mech_idx: int, seed: int) -> dict:
    """Deterministic pre-registered mechanism spec matching Phase-D 5-family geometry distribution."""
    rng = np.random.default_rng(_seed_from_key(f"arx_mech|{seed}|{mech_idx}"))
    fam = mech_idx % 5
    rot_id = (mech_idx // 5) % 6
    cands_loc = LOCAL_FAMILY_CANDIDATES[fam]
    w = float(rng.uniform(0.24, 0.34))
    h = float(rng.uniform(0.16, 0.24)) if fam != 2 else float(rng.uniform(0.26, 0.34))
    d = float(rng.uniform(0.14, 0.20))
    hw = float(rng.uniform(0.09, 0.13))
    kr = float(rng.uniform(0.026, 0.036))

    panel_cx = 0.0; vis_side = 0; r_hinge_geom = 0.0; show_hinge = False
    if fam == 2:
        vis_side = int(rng.choice([-1, 0, +1]))
        r_hinge_geom = float(rng.choice([0.08, 0.12, 0.18]))
        show_hinge = bool(vis_side != 0 and rng.random() < 0.50)
        if vis_side == -1:
            x_left = -r_hinge_geom; x_right = max(0.055, 0.16 - r_hinge_geom)
            w = x_right - x_left; panel_cx = 0.5 * (x_left + x_right)
            loc_probs = {12: 0.85, 2: 0.15} if show_hinge else {12: 0.55, 2: 0.35, 13: 0.10}
        elif vis_side == +1:
            x_right = +r_hinge_geom; x_left = -max(0.055, 0.16 - r_hinge_geom)
            w = x_right - x_left; panel_cx = 0.5 * (x_left + x_right)
            loc_probs = {13: 0.85, 2: 0.15} if show_hinge else {13: 0.55, 2: 0.35, 12: 0.10}
        else:
            panel_cx = 0.0; w = max(w, 2.0 * r_hinge_geom + 0.04)
            loc_probs = {2: 1.0/3.0, 12: 1.0/3.0, 13: 1.0/3.0}
    else:
        loc_probs = {m: 1.0 / len(cands_loc) for m in cands_loc}

    modes_k = list(loc_probs.keys()); probs_k = np.array([loc_probs[m] for m in modes_k]); probs_k /= probs_k.sum()
    true_local_mode = int(rng.choice(modes_k, p=probs_k))
    true_tcp_mode = map_local_mode_to_tcp_mode(true_local_mode, rot_id)
    true_r_hinge = float(r_hinge_geom) if true_local_mode in (12, 13) else 0.0
    hinge_anchor_obj = [-true_r_hinge, 0.0, 0.0] if true_local_mode == 12 else ([+true_r_hinge, 0.0, 0.0] if true_local_mode == 13 else [0.0, 0.0, 0.0])

    tcp_probs = np.zeros(24, dtype=np.float32)
    for lm, pr in loc_probs.items():
        tcp_probs[map_local_mode_to_tcp_mode(lm, rot_id)] += float(pr)

    body_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.28, 0.68, size=3))
    panel_rgb = tuple(round(float(x), 4) for x in np.clip(np.array(body_rgb) + rng.uniform(-0.10, 0.10, 3), 0.18, 0.82))
    handle_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.20, 0.62, size=3))
    return {
        "mech_uid": f"arx_s{seed}_m{mech_idx:03d}", "mech_idx": mech_idx,
        "family": fam, "family_name": FAMILY_NAMES[fam], "rot_id": rot_id,
        "true_local_mode": true_local_mode, "true_tcp_mode": true_tcp_mode,
        "true_r_hinge": true_r_hinge, "hinge_anchor_obj": hinge_anchor_obj,
        "compatible_mode_dist_tcp": tcp_probs.tolist(),
        "w": w, "h": h, "d": d, "panel_cx": panel_cx, "frame_t": 0.030, "seam_gap": 0.008,
        "handle_w": hw, "handle_r": 0.011, "hinge_radius_geom": r_hinge_geom,
        "vis_hinge_side": vis_side, "show_hinge_barrel": show_hinge,
        "knob_r": kr, "knob_len": 0.042, "knob_tbar": True,
        "btn_w": 0.072, "btn_h": 0.050,
        "body_rgb": body_rgb, "panel_rgb": panel_rgb, "handle_rgb": handle_rgb,
        "rough": round(float(rng.uniform(0.45, 0.80)), 3), "metal": round(float(rng.uniform(0.0, 0.20)), 3),
    }


def build_articulated_mechanism_usd(stage, root_path: str, spec: dict, handle_pos_w: tuple[float, float, float], regime: int, dyn_rng: np.random.Generator) -> dict:
    """Build a REAL PhysX articulated mechanism with static housing + dynamic graspable handle/panel + real USD joint."""
    fam = int(spec["family"]); rot_id = int(spec["rot_id"]); R = CUBIC_ROTS[rot_id]
    q_obj = rotmat_to_quat_wxyz(R)
    p_hw = np.array(handle_pos_w, dtype=np.float64)

    # Root Xform as TRUE PhysX ArticulationRoot with crisp 32-iter solver so RigidLk is truly rigid (<1mm under 24N)!
    root_x = UsdGeom.Xform.Define(stage, root_path)
    UsdPhysics.ArticulationRootAPI.Apply(root_x.GetPrim())
    px_art = PhysxSchema.PhysxArticulationAPI.Apply(root_x.GetPrim())
    px_art.CreateSolverPositionIterationCountAttr(32)
    px_art.CreateSolverVelocityIterationCountAttr(4)
    r_xf = UsdGeom.Xformable(root_x.GetPrim())
    r_xf.AddTranslateOp().Set(Gf.Vec3d(*p_hw.tolist()))
    r_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q_obj[0]), Gf.Vec3d(*q_obj[1:4].tolist())))

    m_body = make_pbr_mat(stage, f"{root_path}/MatBody", spec["body_rgb"], spec["rough"], spec["metal"])
    m_panel = make_pbr_mat(stage, f"{root_path}/MatPanel", spec["panel_rgb"], spec["rough"], spec["metal"])
    m_handle = make_pbr_mat(stage, f"{root_path}/MatHandle", spec["handle_rgb"], 0.35, 0.35)
    m_seam = make_pbr_mat(stage, f"{root_path}/MatSeam", (0.04, 0.04, 0.05), 0.95, 0.0)

    w, h, d, ft, cx, gap = spec["w"], spec["h"], spec["d"], spec["frame_t"], spec["panel_cx"], spec["seam_gap"]
    y_panel = -0.036  # Exact Phase-D panel depth!

    # 1. Fixed Housing / Frame anchored rigidly to World via FixedJoint (exact Phase-D visual geometry!)
    frame_path = f"{root_path}/Frame"
    frame_prim = UsdGeom.Xform.Define(stage, frame_path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(frame_prim)
    UsdPhysics.MassAPI.Apply(frame_prim).CreateMassAttr(50.0)
    fix_j = UsdPhysics.FixedJoint.Define(stage, f"{root_path}/WorldFixJoint")
    fix_j.CreateBody1Rel().SetTargets([Sdf.Path(frame_path)])
    # BackBox visual matches Phase-D exactly; collision box recessed behind panel so gripper fingers/camera never false-collide!
    add_visual_box(stage, f"{frame_path}/BackBoxVis", (cx, y_panel - 0.5 * d - 0.02, 0.0), (w + 2 * ft + 2 * gap, d, h + 2 * ft + 2 * gap), m_body, collide=False)
    add_visual_box(stage, f"{frame_path}/FrameTop", (cx, y_panel + 0.008, h * 0.5 + gap + ft * 0.5), (w + 2 * ft + 2 * gap, 0.036, ft), m_body, collide=False)
    add_visual_box(stage, f"{frame_path}/FrameBot", (cx, y_panel + 0.008, -(h * 0.5 + gap + ft * 0.5)), (w + 2 * ft + 2 * gap, 0.036, ft), m_body, collide=False)
    add_visual_box(stage, f"{frame_path}/FrameL", (cx - (w * 0.5 + gap + ft * 0.5), y_panel + 0.008, 0.0), (ft, 0.036, h + 2 * gap), m_body, collide=False)
    add_visual_box(stage, f"{frame_path}/FrameR", (cx + (w * 0.5 + gap + ft * 0.5), y_panel + 0.008, 0.0), (ft, 0.036, h + 2 * gap), m_body, collide=False)
    add_visual_box(stage, f"{frame_path}/SeamBack", (cx, y_panel - 0.022, 0.0), (w + 2 * gap, 0.006, h + 2 * gap), m_seam, collide=False)
    if fam == 1:
        slot_w = w + 2 * gap - 0.004
        add_visual_box(stage, f"{frame_path}/TrackTop", (0.0, y_panel + 0.006, h * 0.5 - 0.008), (slot_w, 0.026, 0.018), m_seam, collide=False)
        add_visual_box(stage, f"{frame_path}/TrackBot", (0.0, y_panel + 0.006, -(h * 0.5 - 0.008)), (slot_w, 0.026, 0.018), m_seam, collide=False)
        add_visual_box(stage, f"{frame_path}/RailTrimT", (0.0, y_panel + 0.020, h * 0.5 + 0.004), (slot_w, 0.016, 0.012), m_body, collide=False)
        add_visual_box(stage, f"{frame_path}/RailTrimB", (0.0, y_panel + 0.020, -(h * 0.5 + 0.004)), (slot_w, 0.016, 0.012), m_body, collide=False)
    if fam == 2 and spec["show_hinge_barrel"] and spec["vis_hinge_side"] != 0:
        hx = float(spec["vis_hinge_side"]) * float(spec["hinge_radius_geom"])
        add_visual_cyl(stage, f"{frame_path}/HingeTop", (hx, y_panel + 0.020, +0.32 * h), 0.014, 0.048, "Z", m_seam, collide=False)
        add_visual_cyl(stage, f"{frame_path}/HingeBot", (hx, y_panel + 0.020, -0.32 * h), 0.014, 0.048, "Z", m_seam, collide=False)

    # 2. Dynamic Moving Part (exact Phase-D visual geometry + invisible isotropic 22 mm GripBoss collider at (0,0,0)!)
    mov_path = f"{root_path}/Moving"
    mov_xf = UsdGeom.Xform.Define(stage, mov_path)
    mov_prim = mov_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(mov_prim)
    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(mov_prim)
    prb.CreateDisableGravityAttr(True)
    prb.CreateMaxDepenetrationVelocityAttr(1.0)
    mass_val = float(dyn_rng.uniform(0.9, 2.6))
    mass_api = UsdPhysics.MassAPI.Apply(mov_prim)
    mass_api.CreateMassAttr(mass_val)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.025, 0.025, 0.025))

    # Invisible isotropic 52 mm high-friction GripBar collider at handle center (0,0,0): fits cleanly inside ARX X5's
    # 88 mm jaw opening (18 mm clearance/side) while giving real 26 mm roll lever arm (>8 N*m capacity vs 3.36 N*m max probe)!
    gb = add_visual_box(stage, f"{mov_path}/GripBar", (0.0, 0.0, 0.0), (0.052, 0.052, 0.052), None, collide=True)
    UsdGeom.Imageable(gb).MakeInvisible()
    bind_grip_phys_mat(stage, f"{mov_path}/GripBar")

    if fam == 0:
        add_visual_box(stage, f"{mov_path}/Panel", (0.0, y_panel, 0.0), (w, 0.022, h), m_panel, collide=False)
        hw = spec["handle_w"]; hr = spec["handle_r"]
        add_visual_cyl(stage, f"{mov_path}/StandL", (-hw * 0.42, y_panel + 0.020, 0.0), hr * 0.80, 0.034, "Y", m_handle, collide=False)
        add_visual_cyl(stage, f"{mov_path}/StandR", (+hw * 0.42, y_panel + 0.020, 0.0), hr * 0.80, 0.034, "Y", m_handle, collide=False)
        add_visual_box(stage, f"{mov_path}/HandleBar", (0.0, 0.0, 0.0), (hw, hr * 2.1, hr * 2.2), m_handle, collide=False)
    elif fam == 1:
        add_visual_box(stage, f"{mov_path}/Panel", (0.0, y_panel + 0.004, 0.0), (w * 0.64, 0.022, h - 0.026), m_panel, collide=False)
        add_visual_box(stage, f"{mov_path}/VertGrip", (0.0, 0.0, 0.0), (0.022, 0.028, h * 0.50), m_handle, collide=False)
    elif fam == 2:
        add_visual_box(stage, f"{mov_path}/Panel", (cx, y_panel, 0.0), (w, 0.022, h), m_panel, collide=False)
        hh = spec["handle_w"]; hr = spec["handle_r"]
        add_visual_cyl(stage, f"{mov_path}/StandT", (0.0, y_panel + 0.020, +hh * 0.40), hr * 0.80, 0.034, "Y", m_handle, collide=False)
        add_visual_cyl(stage, f"{mov_path}/StandB", (0.0, y_panel + 0.020, -hh * 0.40), hr * 0.80, 0.034, "Y", m_handle, collide=False)
        add_visual_box(stage, f"{mov_path}/HandleBar", (0.0, 0.0, 0.0), (hr * 2.2, hr * 2.1, hh), m_handle, collide=False)
    elif fam == 3:
        add_visual_box(stage, f"{mov_path}/Panel", (0.0, y_panel, 0.0), (w, 0.022, h), m_panel, collide=False)
        kr = spec["knob_r"]; kl = spec["knob_len"]
        add_visual_cyl(stage, f"{mov_path}/Bezel", (0.0, y_panel + 0.015, 0.0), kr * 1.48, 0.014, "Y", m_seam, collide=False)
        add_visual_cyl(stage, f"{mov_path}/Shaft", (0.0, y_panel + 0.022, 0.0), kr * 0.65, kl * 0.6, "Y", m_handle, collide=False)
        add_visual_cyl(stage, f"{mov_path}/KnobHead", (0.0, 0.0, 0.0), kr, kl * 0.55, "Y", m_handle, collide=False)
        if spec["knob_tbar"]:
            add_visual_box(stage, f"{mov_path}/KnobGrip", (0.0, 0.008, 0.0), (kr * 2.6, 0.020, 0.020), m_handle, collide=False)
    else:
        add_visual_box(stage, f"{mov_path}/Panel", (0.0, y_panel, 0.0), (w, 0.022, h), m_panel, collide=False)
        bw, bh = spec["btn_w"], spec["btn_h"]
        add_visual_box(stage, f"{mov_path}/PadBezel", (0.0, y_panel + 0.016, 0.012), (bw + 0.022, 0.016, bh + 0.022), m_seam, collide=False)
        add_visual_box(stage, f"{mov_path}/PushPad", (0.0, 0.002, 0.012), (bw, 0.032, bh), m_handle, collide=False)
        add_visual_box(stage, f"{mov_path}/LiftGroove", (0.0, y_panel + 0.014, -h * 0.36 - 0.014), (w * 0.72, 0.018, 0.016), m_seam, collide=False)
        add_visual_box(stage, f"{mov_path}/LiftLip", (0.0, y_panel + 0.026, -h * 0.36), (w * 0.72, 0.034, 0.020), m_handle, collide=False)

    # 3. Real PhysX Articulated Joint (Prismatic for local_mode 0..5, Revolute for 6..13)
    lm = int(spec["true_local_mode"])
    j_path = f"{root_path}/MechJoint"
    if regime == 0:
        f_fric = float(dyn_rng.uniform(3.5, 8.5)); b_damp = float(dyn_rng.uniform(14.0, 42.0)); k_stiff = 0.0
    elif regime == 1:
        f_fric = float(dyn_rng.uniform(16.0, 21.0)); b_damp = float(dyn_rng.uniform(55.0, 120.0)); k_stiff = 0.0
    elif regime == 2:
        f_fric = 1.0; b_damp = 20.0; k_stiff = float(dyn_rng.uniform(1600.0, 3000.0))
    else:
        f_fric = 100.0; b_damp = 500.0; k_stiff = 50000.0

    is_prismatic = (lm < 6)
    if is_prismatic:
        ax_map = {0: ("X", +1), 1: ("X", -1), 2: ("Y", +1), 3: ("Y", -1), 4: ("Z", +1), 5: ("Z", -1)}
        ax_tok, sgn = ax_map[lm]
        jt = UsdPhysics.PrismaticJoint.Define(stage, j_path)
        jt.CreateAxisAttr(ax_tok)
        jt.CreateBody0Rel().SetTargets([Sdf.Path(frame_path)])
        jt.CreateBody1Rel().SetTargets([Sdf.Path(mov_path)])
        jt.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        jt.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        if regime == 3:
            lo, hi = -0.0002, +0.0002
        elif regime == 2:
            lo, hi = -0.025, +0.025
        else:
            lo, hi = (0.0, 0.12) if sgn > 0 else (-0.12, 0.0)
        jt.CreateLowerLimitAttr(float(lo)); jt.CreateUpperLimitAttr(float(hi))
        drv = UsdPhysics.DriveAPI.Apply(jt.GetPrim(), "linear")
        drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(float(k_stiff)); drv.CreateDampingAttr(float(b_damp))
        drv.CreateMaxForceAttr(500.0)
        pxj = PhysxSchema.PhysxJointAPI.Apply(jt.GetPrim())
        pxj.CreateJointFrictionAttr(float(f_fric))
    else:
        if lm in (12, 13):
            ax_tok = "Z"; sgn = +1 if lm == 12 else -1
            anc = [float(x) for x in spec["hinge_anchor_obj"]]
            r_eff = max(float(spec["true_r_hinge"]), 0.08)
        else:
            rot_map = {6: ("X", +1), 7: ("X", -1), 8: ("Y", +1), 9: ("Y", -1), 10: ("Z", +1), 11: ("Z", -1)}
            ax_tok, sgn = rot_map[lm]; anc = [0.0, 0.0, 0.0]; r_eff = L_CHAR
        jt = UsdPhysics.RevoluteJoint.Define(stage, j_path)
        jt.CreateAxisAttr(ax_tok)
        jt.CreateBody0Rel().SetTargets([Sdf.Path(frame_path)])
        jt.CreateBody1Rel().SetTargets([Sdf.Path(mov_path)])
        jt.CreateLocalPos0Attr().Set(Gf.Vec3f(*anc))
        jt.CreateLocalPos1Attr().Set(Gf.Vec3f(*anc))
        if regime == 3:
            lo, hi = -0.1, +0.1
        elif regime == 2:
            lo, hi = -15.0, +15.0
        else:
            lo, hi = (0.0, 45.0) if sgn > 0 else (-45.0, 0.0)
        jt.CreateLowerLimitAttr(float(lo)); jt.CreateUpperLimitAttr(float(hi))
        # Scale linear params to angular space via r_eff^2 (rad->deg for USD angular DriveAPI)
        k_ang = k_stiff * (r_eff ** 2) * (math.pi / 180.0)
        b_ang = b_damp * (r_eff ** 2) * (math.pi / 180.0)
        drv = UsdPhysics.DriveAPI.Apply(jt.GetPrim(), "angular")
        drv.CreateTypeAttr("force"); drv.CreateTargetPositionAttr(0.0)
        drv.CreateStiffnessAttr(float(k_ang)); drv.CreateDampingAttr(float(b_ang))
        drv.CreateMaxForceAttr(500.0)
        pxj = PhysxSchema.PhysxJointAPI.Apply(jt.GetPrim())
        pxj.CreateJointFrictionAttr(float(f_fric * r_eff))

    return {"root_path": root_path, "mov_path": mov_path, "handle_pos_w": p_hw, "mass": mass_val, "f_fric": f_fric, "b_damp": b_damp, "k_stiff": k_stiff}


# =====================================================================
# Real Vision Prior Capture from Isaac Lab Scene (Zero-Shot Phase-D!)
# =====================================================================
def capture_real_vision_priors(
    sim, cam: Camera, handle_pos_w: np.ndarray, rot_id: int,
    dino_model: VisionPriorModel, dino_temp: float,
    pn2_model: VisionPriorModel, pn2_temp: float,
    rng: np.random.Generator, device: torch.device,
) -> dict[str, np.ndarray]:
    """Render real RGB + noisy Depth from Isaac Lab camera, crop to 0.65m M(u,v), run frozen Phase-D models zero-shot!"""
    front_w = CUBIC_ROTS[rot_id] @ np.array([0.0, 1.0, 0.0])
    ax_f = int(np.argmax(np.abs(front_w))); sgn_f = 1.0 if front_w[ax_f] > 0 else -1.0
    s = rng.choice([-1.0, 1.0], size=3); s[ax_f] = sgn_f
    oct_c = s / math.sqrt(3.0)
    ref = np.array([0.0, 0.0, 1.0]) if abs(oct_c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(oct_c, ref); t1 /= np.linalg.norm(t1); t2 = np.cross(oct_c, t1)
    cos_th = rng.uniform(math.cos(math.radians(12.0)), 1.0); sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
    phi = rng.uniform(0.0, 2.0 * math.pi)
    vdir = cos_th * oct_c + sin_th * (math.cos(phi) * t1 + math.sin(phi) * t2); vdir /= np.linalg.norm(vdir)

    dist = float(rng.uniform(0.66, 0.82))
    p_grasp_noisy = handle_pos_w + rng.normal(0.0, 0.008, size=3)
    eye = p_grasp_noisy + dist * vdir
    z_ax = p_grasp_noisy - eye; z_ax /= np.linalg.norm(z_ax)
    up_w = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x_ax = np.cross(z_ax, up_w); x_ax /= np.linalg.norm(x_ax); y_ax = np.cross(z_ax, x_ax)
    R_ros = np.stack([x_ax, y_ax, z_ax], axis=1)
    q_ros = rotmat_to_quat_wxyz(R_ros)

    cam.set_world_poses(
        positions=torch.tensor(eye[None, :], device=device, dtype=torch.float32),
        orientations=torch.tensor(q_ros[None, :], device=device, dtype=torch.float32),
        convention="ros",
    )
    for _ in range(4):
        sim.step(render=True)
    cam.update(dt=CTRL_DT)

    rgb = cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy().astype(np.uint8)
    d_clean = cam.data.output["distance_to_image_plane"][0, :, :, 0].detach().cpu().numpy().astype(np.float32)
    K = cam.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float64)

    # Realistic depth noise + unified 0.65m robot-known workspace crop M(u,v)
    valid = np.isfinite(d_clean) & (d_clean > 0.12) & (d_clean < 4.5)
    sig = 0.0012 + 0.004 * (d_clean ** 2)
    d_noisy = np.where(valid, d_clean + rng.normal(0.0, 1.0, d_clean.shape).astype(np.float32) * sig, 0.0)
    H, W = d_noisy.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pts_c = np.stack([(u - cx) * d_noisy / fx, (v - cy) * d_noisy / fy, d_noisy], axis=-1)
    pts_w = pts_c @ R_ros.T + eye[None, None, :]
    pts_rel = (pts_w - p_grasp_noisy[None, None, :]).astype(np.float32)
    # Robot-known workspace crop M(u,v) = 1[D>0.10] * 1[||X_TCP - p_grasp_noisy|| <= 0.65m] (exact Phase-D match!)
    M = (d_noisy > 0.10) & (np.linalg.norm(pts_rel, axis=-1) <= 0.65)
    pool = pts_rel[M]
    pts_2048 = pool[rng.choice(len(pool), size=2048, replace=(len(pool) < 2048))] if len(pool) > 0 else np.zeros((2048, 3), dtype=np.float32)

    cam_pose = torch.from_numpy(np.concatenate([R_ros.reshape(9), (eye - p_grasp_noisy)]).astype(np.float32)).unsqueeze(0).to(device)
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    rgb_norm = (rgb_t - mean) / std
    pts_t = torch.from_numpy(pts_2048.astype(np.float32)).unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q_dino = F.softmax(dino_model({"rgb": rgb_norm, "cam_pose": cam_pose}).float() / dino_temp, dim=-1)[0].cpu().numpy()
        q_pn2 = F.softmax(pn2_model({"pts": pts_t, "cam_pose": cam_pose}).float() / pn2_temp, dim=-1)[0].cpu().numpy()
    return {"DINOv2_RGB": q_dino, "PointNet2_XYZ": q_pn2}


# =====================================================================
# Single Full-Arm Episode Runner (cuRobo IK -> Grasp -> 650ms Admittance Probe)
# =====================================================================
def make_real_x5_cfg(prim_path: str, pos: tuple[float, float, float], rot: tuple[float, float, float, float]) -> ArticulationCfg:
    """Astra Sec. 4 Req. ①: TRUE GRAVITY ON (disable_gravity=False), SELF-COLLISIONS ON, real ARX X5 torque/vel limits!"""
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(resolve_x5_usd_path(ASSETS_DIR)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,  # TRUE GRAVITY ENABLED!
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,  # REAL SELF-COLLISIONS ENABLED!
                solver_position_iteration_count=48,
                solver_velocity_iteration_count=8,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={"joint1": REST_Q[0], "joint2": REST_Q[1], "joint3": REST_Q[2], "joint4": REST_Q[3], "joint5": REST_Q[4], "joint6": REST_Q[5], "joint7": 0.044, "joint8": 0.044},
            pos=pos, rot=rot,
        ),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], effort_limit_sim=35.0, velocity_limit_sim=4.0, stiffness=1200.0, damping=85.0, armature=0.01),
            "gripper": ImplicitActuatorCfg(joint_names_expr=["joint7", "joint8"], effort_limit_sim=90.0, velocity_limit_sim=0.25, stiffness=4800.0, damping=120.0),
        },
    )


def run_single_arx_episode(
    sim, stage, arm: Articulation, ik: ArmIK, comp: CausalGravityWrenchCompensator, planner,
    b3_model: HistoryConditionedEnsembleObsModel, q_vis_np: np.ndarray, q_emp_t: torch.Tensor,
    mount: dict, true_target_gt: int, tau1: float, ep_rng: np.random.Generator, device: torch.device,
) -> dict:
    """Execute full approach -> grasp -> 650ms active probing through REAL ARX X5 arm joints!"""
    t_ep0 = time.monotonic()
    # 1. Reset ARX X5 to REST_Q at mount base pose with crisp approach PD gains
    stiff_app = torch.full((1, len(ik.arm_ids)), 1200.0, device=device, dtype=torch.float32)
    damp_app = torch.full((1, len(ik.arm_ids)), 85.0, device=device, dtype=torch.float32)
    arm.write_joint_stiffness_to_sim(stiff_app, joint_ids=ik.arm_ids)
    arm.write_joint_damping_to_sim(damp_app, joint_ids=ik.arm_ids)
    arm.set_joint_effort_target(torch.zeros((1, len(ik.arm_ids)), device=device, dtype=torch.float32), joint_ids=ik.arm_ids)

    base_pose = torch.tensor(list(mount["base_pos"]) + list(mount["base_rot"]), device=device, dtype=torch.float32).unsqueeze(0)
    arm.write_root_pose_to_sim(base_pose)
    arm.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))
    j_init = arm.data.default_joint_pos.clone(); j_init[0, ik.arm_ids] = torch.tensor(REST_Q, device=device); j_init[0, ik.grip_ids] = 0.044
    arm.write_joint_state_to_sim(j_init, torch.zeros_like(j_init))
    ik._grip_smooth = 0.044
    ik.hold_joint_target(j_init[0, ik.arm_ids], 0.044)
    arm.write_data_to_sim()
    for _ in range(4):
        sim.step(render=False); arm.update(PHYS_DT)
    comp.reset()

    # 2. cuRobo v2 IK for pre-grasp (6.5 cm back along approach_dir) and grasp pose!
    p_handle = np.array(mount["handle_pos"], dtype=np.float64)
    p_pre = p_handle + 0.065 * mount["approach_dir"]
    q_grasp_t = torch.tensor(mount["grasp_q"], device=device, dtype=torch.float32)

    q_pre_sol = solve_tip(planner, ik, torch.tensor(p_pre, device=device, dtype=torch.float32), q_grasp_t)
    if q_pre_sol is None:
        return {"end_to_end_ok": False, "grasp_ok": False, "fail_stage": "IK_FAIL_PRE", "pred_target": 24, "target_gt": true_target_gt, "unlock_score": 0.0, "ur1_ok": False, "fur1_err": False, "total_wall_s": round(time.monotonic() - t_ep0, 3), "probe_ms": 0.0, "plan_ms": 0.0, "imp_exec": 0.0}
    q_grp_sol = solve_tip(planner, ik, torch.tensor(p_handle, device=device, dtype=torch.float32), q_grasp_t)
    if q_grp_sol is None:
        return {"end_to_end_ok": False, "grasp_ok": False, "fail_stage": "IK_FAIL_GRASP", "pred_target": 24, "target_gt": true_target_gt, "unlock_score": 0.0, "ur1_ok": False, "fur1_err": False, "total_wall_s": round(time.monotonic() - t_ep0, 3), "probe_ms": 0.0, "plan_ms": 0.0, "imp_exec": 0.0}

    # 3. Execute smooth joint-space approach (REST -> PRE -> GRASP -> CLOSE FINGERS) with real gravity & collisions!
    def _step_ctrl_tick(q6_tgt: torch.Tensor, grip: float, grav_ff: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ik.hold_joint_target(q6_tgt, grip)
        if grav_ff:
            tau_g = arm.root_physx_view.get_gravity_compensation_forces()[:, ik.arm_ids]
            arm.set_joint_effort_target(tau_g, joint_ids=ik.arm_ids)
        arm.write_data_to_sim()
        for sb in range(SUBSTEPS):
            if sb == SUBSTEPS - 1:
                comp.capture_prev_vel()
            sim.step(render=False); arm.update(PHYS_DT)
        return comp.step_and_read_tared()

    q_cur = arm.data.joint_pos[0, ik.arm_ids].clone()
    for s in range(1, 26):
        _step_ctrl_tick((1.0 - s / 25.0) * q_cur + (s / 25.0) * q_pre_sol, 0.044)
    q_cur = arm.data.joint_pos[0, ik.arm_ids].clone()
    for s in range(1, 21):
        _step_ctrl_tick((1.0 - s / 20.0) * q_cur + (s / 20.0) * q_grp_sol, 0.044)

    # Switch arm joints to pure torque-mode Khatib Operational-Space Control (stiffness=0, passive viscous damping=3.5,
    # causal gravity compensation tau_g(q), 1-tick delay) AFTER grasp closure & causal tare!
    q_hold_grasp = arm.data.joint_pos[0, ik.arm_ids].clone()

    # Close fingers firmly onto real 52 mm handle bar (grip_cmd=0.008 -> full 90 N clamping force!)
    for s in range(20):
        ik.hold_joint_target(q_hold_grasp, 0.008)
        arm.write_data_to_sim()
        for sb in range(SUBSTEPS):
            if sb == SUBSTEPS - 1:
                comp.capture_prev_vel()
            sim.step(render=False); arm.update(PHYS_DT)

    # Verify causal stable grasp contact BEFORE switching to torque probing & starting 650ms timer!
    s8 = ik.state_8()
    grip_ap = float(0.5 * (s8[6] + s8[7]))
    p_tcp0, q_tcp0, _ = ik.tip_pose_w()
    p_tcp0_np = p_tcp0.detach().cpu().numpy().astype(np.float64)
    tip_err = float(np.linalg.norm(p_tcp0_np - p_handle))
    if grip_ap < 0.012 or grip_ap > 0.040 or tip_err > 0.035:
        return {"end_to_end_ok": False, "grasp_ok": False, "fail_stage": f"GRASP_FAIL(ap={grip_ap:.3f},err={tip_err:.3f},tcp={np.round(p_tcp0_np,3).tolist()},q={np.round(q_grp_sol.cpu().numpy(),2).tolist()})", "pred_target": 24, "target_gt": true_target_gt, "unlock_score": 0.0, "ur1_ok": False, "fur1_err": False, "total_wall_s": round(time.monotonic() - t_ep0, 3), "probe_ms": 0.0, "plan_ms": 0.0, "imp_exec": 0.0}

    # Switch ONLY the 6 arm joints to pure Operational-Space Torque Mode (stiffness=0, passive damping=0.25),
    # then settle 8 ticks under pure gravity compensation to relax approach preload before zero-wrench causal tare!
    arm.write_joint_stiffness_to_sim(torch.zeros((1, len(ik.arm_ids)), device=device), joint_ids=ik.arm_ids)
    arm.write_joint_damping_to_sim(torch.full((1, len(ik.arm_ids)), 0.25, device=device), joint_ids=ik.arm_ids)
    tare_samples = []
    comp.reset()
    for s in range(10):
        tau_g = arm.root_physx_view.get_gravity_compensation_forces()[:, ik.arm_ids]
        ik.hold_joint_target(arm.data.joint_pos[0, ik.arm_ids], 0.008)
        arm.set_joint_effort_target(tau_g, joint_ids=ik.arm_ids)
        arm.write_data_to_sim()
        sub_g = []
        for sb in range(SUBSTEPS):
            comp.capture_prev_vel()
            sim.step(render=False); arm.update(PHYS_DT)
            g_sb, _, _ = comp.read_raw_comp_tcp()
            sub_g.append(g_sb)
        if s >= 5:
            tare_samples.append(np.mean(sub_g, axis=0))
    comp.tare_6 = np.mean(tare_samples, axis=0)
    p_tcp0, q_tcp0, _ = ik.tip_pose_w()

    # 4. ACTIVE PROBING PHASE: Strict 650 ms (39 ticks) & 10.5 N*s executed impulse budget!
    post = visual_prior_to_b3(torch.tensor(q_vis_np[None, :], device=device, dtype=torch.float32), q_emp_t)
    crn_g = torch.Generator(device=device).manual_seed(int(ep_rng.integers(1, 2**30)))
    crn_eps = torch.randn((1, 73, 12), generator=crn_g, device=device)

    ft_noise = ep_rng.normal(0.0, 0.30, size=(T_MAX_TICKS + 1, 6)).astype(np.float64)
    dl_noise = ep_rng.normal(0.0, 0.00035, size=(T_MAX_TICKS + 1, 3)).astype(np.float64)
    dr_noise = ep_rng.normal(0.0, math.radians(0.45) * L_CHAR, size=(T_MAX_TICKS + 1, 3)).astype(np.float64)

    tau_delay_buf = arm.root_physx_view.get_gravity_compensation_forces()[:, ik.arm_ids].clone()  # 1-tick torque delay!
    q_cur_tcp_virt = np.zeros(6, dtype=np.float64)
    tot_ticks = 0; imp_exec = 0.0; plan_wall_s = 0.0
    pk_f = 0.0; pk_t = 0.0; pk_w = 0.0; jlim_viol = False; slip_viol = False
    cur_act = -1; ticks_left = 0; ticks_done = 0; act_clamped = False
    d_st = np.zeros(6); v_st = np.zeros(6); g_st = np.zeros(6); q_st = np.zeros(6)
    g_prev = np.zeros(6); d_prev = np.zeros(6); tried_static: set[int] = set()

    for t in range(T_MAX_TICKS + 1):
        p_now, q_now, R6_now = ik.tip_pose_w()
        dp_lin = (p_now - p_tcp0).detach().cpu().numpy().astype(np.float64)
        dp_rot = quat_axis_angle_error(q_now, q_tcp0).detach().cpu().numpy().astype(np.float64) * L_CHAR
        d_cur = np.concatenate([dp_lin + dl_noise[t], dp_rot + dr_noise[t]])
        v_cur = (d_cur - d_prev) / CTRL_DT if t > 0 else np.zeros(6)
        d_prev = d_cur.copy()
        q_cur_tcp = q_cur_tcp_virt.copy()
        rem_t = T_MAX_TICKS - tot_ticks; rem_j = max(0.0, J_MAX_NS - imp_exec)

        # Finish active action?
        if cur_act >= 0 and (ticks_left == 0 or t == T_MAX_TICKS or rem_j <= 0.02 or act_clamped):
            if ticks_left == 0 and (not act_clamped):
                ctx_t = torch.tensor(np.concatenate([d_st*100.0, v_st*10.0, g_st/24.0, q_st*100.0, [ticks_done/12.0]]), device=device, dtype=torch.float32).unsqueeze(0)
                y_t = torch.tensor(np.concatenate([(d_cur - d_st)*100.0, g_prev/24.0]), device=device, dtype=torch.float32).unsqueeze(0)
                post = bayesian_update_single(b3_model, post, cur_act, ctx_t, y_t)
                if cur_act != ACT_UNLOAD and float(np.linalg.norm(d_cur)) < 0.0028:
                    tried_static.add(cur_act)
                    if 12 <= cur_act < 24: tried_static.add(cur_act - 12)
                max_tp = float(posterior_to_target_probs(post).max().item())
                cur_act = -1; ticks_done = 0
                if max_tp >= 0.96 or t == T_MAX_TICKS or rem_j <= 0.05:
                    break
            else:
                break
        if t == T_MAX_TICKS:
            break

        # Plan next action using frozen Core-v4.2 2-step planner
        if cur_act < 0:
            if rem_t < 7 or rem_j <= 0.16:
                break
            allow_u = (float(np.linalg.norm(d_cur)) >= 0.0025) or (float(np.linalg.norm(g_prev)) >= 6.0)
            avail = [a for a in ACTIVE_ACTION_IDS if (a not in tried_static) and (a != ACT_UNLOAD or allow_u)]
            if not avail: avail = [ACT_UNLOAD]
            ctx_p = torch.tensor(np.concatenate([d_cur*100.0, v_cur*10.0, g_prev/24.0, q_cur_tcp*100.0, [1.0]]), device=device, dtype=torch.float32).unsqueeze(0)
            tp0 = time.monotonic()
            a_pick = select_2step_action_single(b3_model, post, ctx_p, rem_t, rem_j, avail, crn_eps)
            plan_wall_s += (time.monotonic() - tp0)
            if a_pick < 0 or ACTIONS[a_pick]["ticks"] > rem_t:
                break
            cur_act = a_pick; ticks_left = ACTIONS[a_pick]["ticks"]; ticks_done = 0
            d_st = d_cur.copy(); v_st = v_cur.copy(); g_st = g_prev.copy(); q_st = q_cur_tcp.copy()

        # Execute 1 control tick via REAL ARX X5 Khatib Operational-Space Torque Control:
        # tau_cmd = clip(J_tip^T @ w_des_phys + tau_grav(q), -35, +35), delayed by 1 control tick!
        ramp = min(1.0, (ticks_done + 1) / 4.0)
        g_des = (1.0 - ramp) * g_st + ramp * ACTIONS[cur_act]["g_des"].astype(np.float64)
        g_norm_est = float(np.linalg.norm(g_des))
        if g_norm_est > 24.0:
            g_des = g_des * (24.0 / g_norm_est)
            g_norm_est = 24.0
        # Strictly causal wrist F/T safety shield against underdamped spring overshoot
        g_prev_norm = float(np.linalg.norm(g_prev))
        if g_prev_norm > 24.5 and g_norm_est > 1e-3:
            g_des = g_des * max(0.25, 1.0 - 0.12 * (g_prev_norm - 24.5))
            g_norm_est = float(np.linalg.norm(g_des))
        if g_norm_est * CTRL_DT + 0.18 > rem_j:
            act_clamped = True
            g_des = np.zeros(6, dtype=np.float64)

        # Equivalent virtual command pose for B3 context (d_cur + g_des / 2400 matching Core-v4.2)
        q_cur_tcp_virt = d_cur + g_des / 2400.0

        # Physical 6D wrench at fingertip TCP + decoupled Cartesian damping!
        # CRITICAL: PhysX get_jacobians() is evaluated at link6 COM (p_com6), NOT link6 origin (41.7 mm offset!).
        # Using r_com_to_tip = p_now - p_com6 eliminates the 0.0417m * 24N = 1.0 N*m spurious wrist torque!
        w_des_phys = torch.tensor(np.concatenate([g_des[:3], g_des[3:] * L_CHAR]), device=device, dtype=torch.float32)
        p_com6 = arm.data.body_com_pos_w[0, comp.l6]
        r_com_to_tip = p_now - p_com6
        rx = torch.zeros((3, 3), device=device, dtype=torch.float32)
        rx[0, 1] = -r_com_to_tip[2]; rx[0, 2] = r_com_to_tip[1]; rx[1, 0] = r_com_to_tip[2]; rx[1, 2] = -r_com_to_tip[0]; rx[2, 0] = -r_com_to_tip[1]; rx[2, 1] = r_com_to_tip[0]
        J_l6 = arm.root_physx_view.get_jacobians()[0, ik.jac_idx, :, :][:, ik.arm_ids]
        J_tip = J_l6.clone()
        J_tip[:3, :] = J_l6[:3, :] - rx @ J_l6[3:, :]
        v_tcp_6 = J_tip @ arm.data.joint_vel[0, ik.arm_ids]
        # Nyquist-safe decoupled Cartesian damping (b_rot=0.08 < I_roll/dt=0.12 prevents 1-tick roll ringing;
        # zero artificial damping on UNLOAD allows crisp elastic spring-back!)
        b_lin = 0.0 if cur_act == ACT_UNLOAD else 24.0
        b_rot = 0.0 if cur_act == ACT_UNLOAD else 0.08
        w_damp = torch.cat([-b_lin * v_tcp_6[:3], -b_rot * v_tcp_6[3:]], dim=0)
        tau_grav = arm.root_physx_view.get_gravity_compensation_forces()[:, ik.arm_ids]
        tau_next = torch.clamp((J_tip.T @ (w_des_phys + w_damp)).unsqueeze(0) + tau_grav, -35.0, 35.0)

        # Apply 1-tick delayed torque on arm joints while keeping gripper fingers firmly clamped on 52 mm handle!
        ik.hold_joint_target(arm.data.joint_pos[0, ik.arm_ids], 0.008)
        arm.set_joint_effort_target(tau_delay_buf, joint_ids=ik.arm_ids)
        tau_delay_buf = tau_next
        arm.write_data_to_sim()

        # Causal 60 Hz boxcar anti-aliasing across all 4 physics substeps (eliminates 240 Hz micro-chatter!)
        sub_g_list = []
        for sb in range(SUBSTEPS):
            comp.capture_prev_vel()
            sim.step(render=False); arm.update(PHYS_DT)
            g_sb, _, _ = comp.step_and_read_tared()
            sub_g_list.append(g_sb)
        g_exec_phys = np.mean(sub_g_list, axis=0)  # [F_N, Tau_Nm]
        # Safety & impulse evaluated on REAL executed causal wrist wrench (Astra Req. ⑤!)
        f_mag = float(np.linalg.norm(g_exec_phys[:3]))
        t_mag = float(np.linalg.norm(g_exec_phys[3:]))
        g_exec_gen = np.concatenate([g_exec_phys[:3], g_exec_phys[3:] / L_CHAR])
        w_mag = float(np.linalg.norm(g_exec_gen))
        pk_f = max(pk_f, f_mag); pk_t = max(pk_t, t_mag); pk_w = max(pk_w, w_mag / 24.0)
        imp_exec += w_mag * CTRL_DT
        tot_ticks += 1; ticks_left -= 1; ticks_done += 1
        g_prev = g_exec_gen + ft_noise[t]

        # Real physical joint-limit & grasp-slip checks
        s8_now = ik.state_8()
        if np.any(s8_now[:6] < ik.low.cpu().numpy() - 0.03) or np.any(s8_now[:6] > ik.high.cpu().numpy() + 0.03):
            jlim_viol = True
        if float(0.5 * (s8_now[6] + s8_now[7])) < 0.012:
            slip_viol = True

    tp_final = posterior_to_target_probs(post)[0].detach().cpu().numpy().astype(np.float64)
    pred_target = int(np.argmax(tp_final))
    p_u = float(np.max(tp_final[:24])); m_u = int(np.argmax(tp_final[:24])); p_lk = float(tp_final[24])
    u_score = p_u if p_u > p_lk else 0.0
    pred_rc = m_u if u_score >= float(tau1) else 24

    safe_ok = (pk_f < F_SAFE) and (pk_t < T_SAFE) and (pk_w < W_SAFE_NORM) and (not jlim_viol) and (not slip_viol)
    bviol = (tot_ticks > T_MAX_TICKS) or (imp_exec > J_MAX_NS + 0.05)
    e2e_ok = safe_ok and (not bviol) and (pred_target == true_target_gt)

    if slip_viol: fail_stage = "GRASP_SLIP"
    elif jlim_viol: fail_stage = "JOINT_LIMIT"
    elif not safe_ok: fail_stage = f"SAFE_WRENCH_VIOL(F={pk_f:.1f},T={pk_t:.2f})"
    elif bviol: fail_stage = f"BUDGET_VIOL(t={tot_ticks},J={imp_exec:.2f})"
    elif pred_target != true_target_gt: fail_stage = "MISIDENT"
    else: fail_stage = "OK"

    return {
        "end_to_end_ok": bool(e2e_ok), "grasp_ok": True, "safe_ok": bool(safe_ok), "bviol": bool(bviol),
        "fail_stage": fail_stage, "pred_target": pred_target, "target_gt": int(true_target_gt),
        "unlock_score": round(u_score, 6), "pred_rc": int(pred_rc),
        "ur1_ok": bool(safe_ok and (not bviol) and (true_target_gt != 24) and (pred_rc == true_target_gt)),
        "fur1_err": bool((true_target_gt == 24) and (pred_rc != 24)),
        "probe_ms": round(tot_ticks * CTRL_DT * 1000.0, 1), "imp_exec": round(imp_exec, 3),
        "pk_f": round(pk_f, 2), "pk_t": round(pk_t, 3),
        "plan_ms": round(plan_wall_s * 1000.0, 1), "total_wall_s": round(time.monotonic() - t_ep0, 3),
    }


def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0: return [0.0, 0.0]
    z = 1.959963984540054; p = k / n; d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d; h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main():
    t0 = time.monotonic()
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    vdir = Path(args.vision_dir); ddir = Path(args.data_dir)

    # 1. Load FROZEN Core-v4.2 B3, FROZEN Phase-D Vision Models, & FROZEN Phase-D Conformal Thresholds!
    ckpt_b3 = torch.load(args.b3_ckpt, map_location=device, weights_only=False)
    b3_model = HistoryConditionedEnsembleObsModel(n_ens=5, y_dim=12).to(device)
    b3_model.load_state_dict(ckpt_b3["state_dict"]); b3_model.beta_temp = float(ckpt_b3["beta_temp"]); b3_model.eval()

    tr_labels = np.load(ddir / "train/true_tcp_mode.npy")
    q_emp_np = np.bincount(tr_labels, minlength=24).astype(np.float32); q_emp_np /= q_emp_np.sum()
    q_emp_t = torch.tensor(q_emp_np, device=device, dtype=torch.float32)

    ck_dino = torch.load(vdir / f"ckpt_dinov2_rgb_seed{args.vision_seed}.pt", map_location=device, weights_only=False)
    dhp = ck_dino["hparams"]
    dino_model = VisionPriorModel("dinov2_rgb", 24, dino_blocks=dhp["dino_blocks"], dino_pool=dhp["dino_pool"]).to(device)
    dino_model.load_state_dict(ck_dino["state_dict"]); dino_model.eval(); dino_temp = float(ck_dino["temp"])

    ck_pn2 = torch.load(vdir / f"ckpt_pointnet2_xyz_seed{args.vision_seed}.pt", map_location=device, weights_only=False)
    pn2_model = VisionPriorModel("pointnet2_xyz", 24).to(device)
    pn2_model.load_state_dict(ck_pn2["state_dict"]); pn2_model.eval(); pn2_temp = float(ck_pn2["temp"])

    # Load frozen Phase-D calibrated nominal-1% conformal thresholds (ZERO tuning on ARX scenes!)
    an_path = vdir / f"vision_full_d_analysis_seed{args.vision_seed}.json"
    an_data = json.loads(an_path.read_text())["per_seed"][str(args.vision_seed)]["budgets"]["B_Main_650ms"]["results"]
    frozen_taus = {
        "Blind_Emp": float(an_data["Blind_Emp"]["val_fur_cal1"]["tau"]),
        "DINOv2_RGB": float(an_data["dinov2_rgb"]["val_fur_cal1"]["tau"]),
        "PointNet2_XYZ": float(an_data["pointnet2_xyz"]["val_fur_cal1"]["tau"]),
        "Oracle_Geo": float(an_data["Oracle_Geo"]["val_fur_cal1"]["tau"]),
    }
    print(f"[FROZEN ARX SYSTEM LOADED] B3 beta={b3_model.beta_temp} | DINO T={dino_temp} | PN2 T={pn2_temp} | taus={frozen_taus}", flush=True)

    # 2. Initialize Isaac Lab Simulation WITH TRUE GRAVITY (0, 0, -9.81)!
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYS_DT, render_interval=1, gravity=(0.0, 0.0, -9.81), device="cuda:0"))
    stage = sim.stage
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(650.0)
    kl = UsdLux.DistantLight.Define(stage, "/World/KeyLight"); kl.CreateIntensityAttr(1200.0)
    UsdGeom.Xformable(kl.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 25.0, 0.0))

    # Neutral watertight enclosing room matching Phase-D lighting/depth (no table slab blocking under-cabinet camera octants!)
    m_wall = make_pbr_mat(stage, "/World/Mats/Wall", (0.48, 0.48, 0.50), 0.90, 0.0)
    for k, (p, s) in enumerate([
        ((0, 1.8, 1.0), (3.7, 0.05, 3.7)), ((0, -1.8, 1.0), (3.7, 0.05, 3.7)),
        ((1.8, 0, 1.0), (0.05, 3.7, 3.7)), ((-1.8, 0, 1.0), (0.05, 3.7, 3.7)),
        ((0, 0, 2.8), (3.7, 3.7, 0.05)), ((0, 0, -0.8), (3.7, 3.7, 0.05)),
    ]):
        add_visual_box(stage, f"/World/Room/W{k}", p, s, m_wall, collide=False)

    arm = Articulation(make_real_x5_cfg("/World/ARX_X5", (0.0, -0.44, TABLE_Z), (0.7071068, 0.0, 0.0, 0.7071068)))
    cam = Camera(CameraCfg(
        prim_path="/World/Cam", update_period=0.0, height=224, width=224,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 6.0)),
    ))
    UsdGeom.Xform.Define(stage, "/World/Mechs")
    sim.reset(); arm.reset(); cam.reset()
    ik = ArmIK(arm)
    comp = CausalGravityWrenchCompensator(arm, dt=PHYS_DT)
    planner = make_x5_planner(base_height=TABLE_Z, assets_dir=ASSETS_DIR)

    # 3. Gravity + Dynamic Inertia Empty-Air Causal Compensation Audit (ALWAYS RUNS!)
    comp.reset()
    air_f, air_t = [], []
    q0 = torch.tensor(REST_Q, device=device, dtype=torch.float32)
    for s in range(30):
        qt = q0.clone(); qt[1] += 0.12 * math.sin(s * 0.2); qt[2] += 0.10 * math.cos(s * 0.2)
        ik.hold_joint_target(qt, 0.044); arm.write_data_to_sim()
        for sb in range(SUBSTEPS):
            if sb == SUBSTEPS - 1:
                comp.capture_prev_vel()
            sim.step(render=False); arm.update(PHYS_DT)
        g6, _, _ = comp.read_raw_comp_tcp()
        if s >= 5:
            air_f.append(np.linalg.norm(g6[:3])); air_t.append(np.linalg.norm(g6[3:]))
    f_rms = float(np.sqrt(np.mean(np.square(air_f)))); t_rms = float(np.sqrt(np.mean(np.square(air_t))))
    print(f"[GRAVITY+INERTIA CAUSAL F/T AUDIT] Empty-air dynamic motion under g=-9.81: F_rms={f_rms:.4f} N, Tau_rms={t_rms:.5f} N*m", flush=True)

    # 4. Run Smoke (independent seed 66001: 6 orientations x 2 regimes) OR Full (30 mechs x 4 regimes x 4 policies = 480 rollouts!)
    if args.mode == "smoke":
        mech_ids = [0, 6, 12, 18, 24, 25]  # All 5 families x All 6 orientations (rot_id 0..5)
        regimes_run = [0, 1, 2, 3]          # All 4 physical regimes (Free, HighRes, ElasticLk, RigidLk)
        policies_run = ["PointNet2_XYZ", "Oracle_Geo"]
        use_seed = 66001
    else:
        mech_ids = list(range(30))  # 5 families x 6 orientations = 30 independent mechanisms
        regimes_run = [0, 1, 2, 3]
        policies_run = ["Blind_Emp", "DINOv2_RGB", "PointNet2_XYZ", "Oracle_Geo"]
        use_seed = int(args.scene_seed)

    records = []
    prev_mpath = None
    for m_i in mech_ids:
        spec = sample_arx_mechanism_spec(m_i, use_seed)
        mount = get_mount_config(int(spec["rot_id"]))
        for r in regimes_run:
            # Build exact mechanism & capture real vision priors ONCE per (mech, regime) scene (paired across all 4 policies!)
            if prev_mpath is not None and stage.GetPrimAtPath(prev_mpath).IsValid():
                stage.RemovePrim(prev_mpath)
            mpath = f"/World/Mechs/M_{m_i:03d}_R{r}"
            dyn_rng = np.random.default_rng(_seed_from_key(f"arx_dyn|{use_seed}|{m_i}|{r}"))
            build_articulated_mechanism_usd(stage, mpath, spec, mount["handle_pos"], r, dyn_rng)
            prev_mpath = mpath
            sim.reset(); arm.reset(); cam.reset()

            # Hide arm away from camera FOV during initial visual observation (real pre-approach head-cam glance!)
            arm.write_root_pose_to_sim(torch.tensor([0.0, -3.5, TABLE_Z, 1.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0))
            sim.step(render=False); arm.update(PHYS_DT)
            vis_rng = np.random.default_rng(_seed_from_key(f"arx_vis|{use_seed}|{m_i}|{r}"))
            vis_priors = capture_real_vision_priors(sim, cam, np.array(mount["handle_pos"]), int(spec["rot_id"]), dino_model, dino_temp, pn2_model, pn2_temp, vis_rng, device)
            if args.mode == "smoke":
                tm = int(spec["true_tcp_mode"])
                p_pn2 = float(vis_priors["PointNet2_XYZ"][tm]); p_din = float(vis_priors["DINOv2_RGB"][tm])
                r3_pn2 = tm in np.argsort(vis_priors["PointNet2_XYZ"])[-3:]
                r3_din = tm in np.argsort(vis_priors["DINOv2_RGB"])[-3:]
                print(f"    [VISION ZERO-SHOT m={m_i:02d} rot{spec['rot_id']} tm={tm:2d}] PN2 p={p_pn2:.2f}(R@3={r3_pn2}) | DINO p={p_din:.2f}(R@3={r3_din})", flush=True)
            priors_scene = {
                "Blind_Emp": q_emp_np,
                "DINOv2_RGB": vis_priors["DINOv2_RGB"],
                "PointNet2_XYZ": vis_priors["PointNet2_XYZ"],
                "Oracle_Geo": np.array(spec["compatible_mode_dist_tcp"], dtype=np.float32),
            }
            target_gt = 24 if r >= 2 else int(spec["true_tcp_mode"])

            for pol in policies_run:
                # Reset scene physics cleanly before each policy on identical mechanism!
                if stage.GetPrimAtPath(mpath).IsValid():
                    stage.RemovePrim(mpath)
                dyn_rng_p = np.random.default_rng(_seed_from_key(f"arx_dyn|{use_seed}|{m_i}|{r}"))
                build_articulated_mechanism_usd(stage, mpath, spec, mount["handle_pos"], r, dyn_rng_p)
                sim.reset(); arm.reset()
                ep_rng = np.random.default_rng(_seed_from_key(f"arx_ep|{use_seed}|{m_i}|{r}"))
                res = run_single_arx_episode(sim, stage, arm, ik, comp, planner, b3_model, priors_scene[pol], q_emp_t, mount, target_gt, frozen_taus[pol], ep_rng, device)
                res.update({"mech_idx": m_i, "family": spec["family_name"], "rot_id": int(spec["rot_id"]), "regime": REGIME_NAMES[r], "policy": pol})
                records.append(res)
            if args.mode == "smoke" or r == 3:
                rec_m = [x for x in records if x["mech_idx"] == m_i and x["regime"] == REGIME_NAMES[r]]
                line = " | ".join(f"{x['policy']}={'OK' if x['end_to_end_ok'] else x['fail_stage']}(t={x['probe_ms']:.0f}ms,F={x.get('pk_f',0):.1f}N)" for x in rec_m)
                print(f"  [m={m_i:02d} {spec['family_name']:10s} rot{spec['rot_id']} {REGIME_NAMES[r]:9s}] {line}", flush=True)

    # 5. Summarize with 30-Mechanism Clustered Paired Bootstrap CIs + Per-Stage Failure Breakdown + Wilson 95% CI!
    summary = {"mode": args.mode, "scene_seed": use_seed, "n_records": len(records), "gravity_ft_audit": {"f_rms_N": round(f_rms, 4), "tau_rms_Nm": round(t_rms, 5)}, "frozen_taus": frozen_taus, "policies": {}, "paired_contrasts_mech30": {}}
    print(f"\n{'='*110}\nARX X5 FULL-ARM VERIFICATION SUMMARY ({args.mode.upper()}, {len(records)} rollouts, elapsed={time.monotonic()-t0:.1f}s)\n{'='*110}")
    by_pol_mech: dict[str, np.ndarray] = {}
    for pol in policies_run:
        rs = [x for x in records if x["policy"] == pol]
        e2e = np.mean([x["end_to_end_ok"] for x in rs])
        grp_ok = [x for x in rs if x["grasp_ok"]]
        cond_acc = float(np.mean([x["end_to_end_ok"] for x in grp_ok])) if grp_ok else 0.0
        un_rs = [x for x in rs if x["target_gt"] != 24]
        lk_rs = [x for x in rs if x["target_gt"] == 24]
        k_fur = int(sum(x["fur1_err"] for x in lk_rs)); n_lk = len(lk_rs)
        ur1 = float(np.mean([x["ur1_ok"] for x in un_rs])) if un_rs else 0.0
        fails = dict(collections.Counter(x["fail_stage"] for x in rs))
        m_means = np.array([np.mean([x["end_to_end_ok"] for x in rs if x["mech_idx"] == m]) for m in mech_ids])
        by_pol_mech[pol] = m_means
        summary["policies"][pol] = {
            "e2e_safeid": round(float(e2e), 4), "grasp_rate": round(len(grp_ok) / max(len(rs), 1), 4),
            "cond_safeid": round(cond_acc, 4), "nom1_ur": round(ur1, 4),
            "nom1_tfur": round(k_fur / max(n_lk, 1), 4), "fur_errors": k_fur, "n_locked": n_lk,
            "fur_wilson95": wilson_ci95(k_fur, n_lk),
            "mean_probe_ms": round(float(np.mean([x["probe_ms"] for x in grp_ok])) if grp_ok else 0.0, 1),
            "mean_plan_ms": round(float(np.mean([x["plan_ms"] for x in grp_ok])) if grp_ok else 0.0, 1),
            "mean_imp_exec": round(float(np.mean([x["imp_exec"] for x in grp_ok])) if grp_ok else 0.0, 3),
            "stage_breakdown": fails,
        }
        print(f"  {pol:15s} | E2E SafeID={100*e2e:5.1f}% | Grasp={100*len(grp_ok)/len(rs):5.1f}% | Cond={100*cond_acc:5.1f}% | nom1%UR={100*ur1:5.1f}% (FUR={k_fur}/{n_lk}, W95={wilson_ci95(k_fur, n_lk)}) | fails={fails}")

    if args.mode == "full":
        rng_b = np.random.default_rng(42)
        idx_b = rng_b.integers(0, len(mech_ids), size=(4000, len(mech_ids)))
        for tag, pa, pb in [("PN2_vs_Blind", "PointNet2_XYZ", "Blind_Emp"), ("PN2_vs_DINOv2", "PointNet2_XYZ", "DINOv2_RGB"), ("DINOv2_vs_Blind", "DINOv2_RGB", "Blind_Emp"), ("Oracle_vs_PN2", "Oracle_Geo", "PointNet2_XYZ")]:
            diff = by_pol_mech[pa] - by_pol_mech[pb]
            ms = np.mean(diff[idx_b], axis=1)
            ci = [round(100*float(np.mean(diff)), 2), round(100*float(np.percentile(ms, 2.5)), 2), round(100*float(np.percentile(ms, 97.5)), 2)]
            summary["paired_contrasts_mech30"][tag] = ci
            print(f"  [30-MECH CLUSTERED PAIRED] {tag:16s} = {ci[0]:+5.2f} pp [{ci[1]:+5.2f}, {ci[2]:+5.2f}]")

    out_json = out_dir / f"arx_x5_{args.mode}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    (out_dir / f"arx_x5_{args.mode}_records.json").write_text(json.dumps(records, indent=2))
    print(f"[ARX X5 {args.mode.upper()} DONE] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
