"""Stage B1.1-Vision (v3 — Astra Full Phase-D Ready): Per-Split Manifest-Bound Closed-Loop Rollout Engine.

Evaluates ALL 11 priors inside the EXACT frozen Core-v4.2 B3 + 60 Hz async PhysX 5 planner (zero clamped-wrench
B3 corruption, conservative impulse feasibility, planner chunking B_chunk=300 -> scales effortlessly to 1,200 Full
assets per split on 1x RTX 4090!):
  1. Blind_Emp       2. camera_only     3. rgb_scratch      4. dinov2_rgb
  5. depth_2d        6. xyz_image       7. pointnet2_xyz    8. rgbd_fusion
  9. rgbd_xyz_fusion 10. Shuffled_Visual (TRUE bijective asset derangement!) 11. Oracle_Geo

Saves structured per-split arrays (shape [n_assets, V, 4_regimes, ...]) to rollouts_{split}_seed{seed}.npz for
exact float64 conformal risk calibration, Risk-Recall Frontiers, and joint calibration-uncertainty bootstrap CIs!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["val_fur", "test_id", "test_ood"])
ap.add_argument("--data_dir", required=True)
ap.add_argument("--preds_dir", required=True)
ap.add_argument("--b3_ckpt", required=True)
ap.add_argument("--seed", type=int, default=2026, help="Training seed whose vision predictions are loaded")
ap.add_argument("--eval_seed", type=int, default=9026, help="Frozen environment/sensor RNG seed shared across training seeds (Astra P0-A)")
ap.add_argument("--mu_rail", type=float, default=0.35)
ap.add_argument("--planner_chunk", type=int, default=300)
ap.add_argument("--priors", default="ALL", help="Comma-separated prior list or ALL")
ap.add_argument("--include_diagnostics", action="store_true", help="Include 1-seed diagnostics (pointnet2_full_frustum, dinov2_rgb_masked)")
ap.add_argument("--skip_static_controls", action="store_true", help="Skip seed-independent controls (Blind_Emp, Camera_Bayes, Oracle_Geo) when reusing seed 2026")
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
import isaaclab.sim as sim_utils
from isaacsim.core.prims import RigidPrim
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

CTRL_DT = 1.0 / 60.0
SUBSTEPS = 4
PHYS_DT = CTRL_DT / SUBSTEPS
L_CHAR = 0.14
F_CAP = 24.0
F_SAFE = 32.0
T_SAFE = 4.48
W_SAFE_NORM = 32.0 / 24.0

CUBIC_ROTS = [
    np.array([[+1.0,  0.0,  0.0], [ 0.0, +1.0,  0.0], [ 0.0,  0.0, +1.0]], dtype=np.float64),
    np.array([[ 0.0,  0.0, -1.0], [ 0.0, -1.0,  0.0], [-1.0,  0.0,  0.0]], dtype=np.float64),
    np.array([[ 0.0, +1.0,  0.0], [+1.0,  0.0,  0.0], [ 0.0,  0.0, -1.0]], dtype=np.float64),
    np.array([[ 0.0, -1.0,  0.0], [ 0.0,  0.0, -1.0], [+1.0,  0.0,  0.0]], dtype=np.float64),
    np.array([[-1.0,  0.0,  0.0], [ 0.0,  0.0, +1.0], [ 0.0, +1.0,  0.0]], dtype=np.float64),
    np.array([[ 0.0,  0.0, +1.0], [-1.0,  0.0,  0.0], [ 0.0, -1.0,  0.0]], dtype=np.float64),
]
DIRS_12 = np.zeros((12, 6), dtype=np.float64)
for _i in range(6):
    DIRS_12[2 * _i, _i] = +1.0
    DIRS_12[2 * _i + 1, _i] = -1.0

ACTIONS = []
for _d in range(12):
    ACTIONS.append({"name": f"GENTLE_{_d}", "g_des6": 12.0 * DIRS_12[_d], "ticks": 8, "kind": "gentle"})
for _d in range(12):
    ACTIONS.append({"name": f"FIRM_{_d}", "g_des6": 24.0 * DIRS_12[_d], "ticks": 12, "kind": "firm"})
for _rid in range(6):
    _R = CUBIC_ROTS[_rid]
    _fy = _R @ np.array([0.0, 11.0, 0.0])
    _tz_l = _R @ np.array([0.0, 0.0, +2.1 / L_CHAR])
    _tz_r = _R @ np.array([0.0, 0.0, -2.1 / L_CHAR])
    ACTIONS.append({"name": f"TD_{_rid}_L", "g_des6": np.concatenate([_fy, _tz_l]), "ticks": 10, "kind": "torque_disc"})
    ACTIONS.append({"name": f"TD_{_rid}_R", "g_des6": np.concatenate([_fy, _tz_r]), "ticks": 10, "kind": "torque_disc"})
ACT_UNLOAD = len(ACTIONS)  # 36
ACTIONS.append({"name": "UNLOAD", "g_des6": np.zeros(6, dtype=np.float64), "ticks": 7, "kind": "unload"})
NUM_ACTIONS = len(ACTIONS)
ACTIONS_G_DES_NP = np.array([a["g_des6"] for a in ACTIONS], dtype=np.float32)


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


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[:, 0], -q[:, 1], -q[:, 2], -q[:, 3]], dim=1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[:, 1:4]; t = 2.0 * torch.cross(qv, v, dim=1)
    return v + q[:, 0:1] * t + torch.cross(qv, t, dim=1)


def quat_wxyz_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = q * torch.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    v = q[:, 1:4]; vn = torch.linalg.norm(v, dim=1, keepdim=True)
    ang = 2.0 * torch.atan2(vn, torch.clamp(q[:, 0:1], -1.0, 1.0))
    return v * torch.where(vn > 1e-7, ang / torch.clamp(vn, min=1e-7), 2.0 * torch.ones_like(vn))


class _SingleObsMLP(nn.Module):
    def __init__(self, in_dim: int, y_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 176), nn.SiLU(), nn.Linear(176, 176), nn.SiLU())
        self.mu_head = nn.Linear(176, y_dim); self.logvar_head = nn.Linear(176, y_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x); return self.mu_head(z), torch.clamp(self.logvar_head(z), min=-5.0, max=2.5)


class HistoryConditionedEnsembleObsModel(nn.Module):
    def __init__(self, n_ens: int = 5, y_dim: int = 12):
        super().__init__()
        self.register_buffer("hyp_feat", torch.zeros((73, 11), dtype=torch.float32))
        self.register_buffer("act_feat", torch.zeros((37, 8), dtype=torch.float32))
        self.members = nn.ModuleList([_SingleObsMLP(46, y_dim) for _ in range(n_ens)])
        self.beta_temp = 0.25

    def _build_x(self, h_idx: torch.Tensor, a_idx: torch.Tensor, state_ctx: torch.Tensor) -> torch.Tensor:
        hf = self.hyp_feat[h_idx]; af = self.act_feat[a_idx]
        align = torch.sum(hf[:, :6] * af[:, :6], dim=-1, keepdim=True)
        d_proj = torch.sum(hf[:, :6] * state_ctx[:, :6], dim=-1, keepdim=True)
        return torch.cat([hf, af, state_ctx, align, d_proj], dim=-1)

    def forward(self, h_idx: torch.Tensor, a_idx: torch.Tensor, state_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._build_x(h_idx, a_idx, state_ctx)
        mus, vars_ = [], []
        for m in self.members:
            mu_i, lv_i = m(x); mus.append(mu_i); vars_.append(torch.exp(lv_i))
        mu_st = torch.stack(mus, dim=0); var_st = torch.stack(vars_, dim=0)
        mu_ens = mu_st.mean(dim=0)
        return mu_ens, torch.log(var_st.mean(dim=0) + ((mu_st - mu_ens.unsqueeze(0))**2).mean(dim=0) + 1e-4)


class ManifestBoundPhysXArena:
    def __init__(self, assets: list[dict], device: torch.device, seed: int = 2026):
        self.device = device; self.assets = assets; self.n_envs = len(assets)
        self.active_action_ids = list(range(NUM_ACTIONS))
        self.actions_g_des_t = torch.tensor(ACTIONS_G_DES_NP, device=device, dtype=torch.float32)

        sim_cfg = sim_utils.SimulationCfg(
            dt=PHYS_DT, render_interval=SUBSTEPS, gravity=(0.0, 0.0, 0.0), device=str(device),
            physx=sim_utils.PhysxCfg(solver_type=1, min_position_iteration_count=10, min_velocity_iteration_count=2),
        )
        self.sim = sim_utils.SimulationContext(sim_cfg); self.stage = self.sim.stage

        self.base_pos = np.zeros((self.n_envs, 3), dtype=np.float64)
        # Deterministic asset-UID-based world yaw (independent of chunk/split ordering!)
        self.env_world_yaw = np.array([
            np.random.default_rng(int(hashlib.sha256(a["asset_uid"].encode()).hexdigest()[:8], 16)).uniform(0.0, 2.0 * math.pi)
            for a in assets
        ], dtype=np.float64)
        self.env_rot_id = np.array([int(a["rot_id"]) for a in assets], dtype=np.int64)
        self.env_family = np.array([int(a["family"]) for a in assets], dtype=np.int64)
        self.env_local_mode = np.array([int(a["true_local_mode"]) for a in assets], dtype=np.int64)
        self.env_tcp_mode = np.array([int(a["true_tcp_mode"]) for a in assets], dtype=np.int64)
        self.env_r_hinge = np.array([float(a["true_r_hinge"]) for a in assets], dtype=np.float64)
        self.env_joint_kind = np.zeros(self.n_envs, dtype=np.int64)
        self.env_axis_obj = np.zeros((self.n_envs, 3), dtype=np.float64)
        self.env_hinge_obj = np.zeros((self.n_envs, 3), dtype=np.float64)
        self.base_quat_tcp_world = np.zeros((self.n_envs, 4), dtype=np.float64)
        self.base_quat_obj_world = np.zeros((self.n_envs, 4), dtype=np.float64)
        self.quat_obj_in_tcp = np.zeros((self.n_envs, 4), dtype=np.float64)

        axis_letters = ["X", "Y", "Z"]; axis_vecs = np.eye(3, dtype=np.float64)
        cols = int(math.ceil(math.sqrt(self.n_envs)))
        for i in range(self.n_envs):
            loc_m = int(self.env_local_mode[i]); r_h = float(self.env_r_hinge[i])
            R_w_tcp = _mat_rot_z(math.degrees(float(self.env_world_yaw[i])))
            R_tcp_obj = CUBIC_ROTS[int(self.env_rot_id[i])]
            q_w_tcp = rotmat_to_quat_wxyz(R_w_tcp); q_w_obj = rotmat_to_quat_wxyz(R_w_tcp @ R_tcp_obj)
            self.base_quat_tcp_world[i] = q_w_tcp; self.base_quat_obj_world[i] = q_w_obj
            self.quat_obj_in_tcp[i] = rotmat_to_quat_wxyz(R_tcp_obj)
            q_usd = Gf.Quatf(float(q_w_obj[0]), float(q_w_obj[1]), float(q_w_obj[2]), float(q_w_obj[3]))

            gx = (i % cols) * 1.25; gy = (i // cols) * 1.25; gz = 0.50
            self.base_pos[i] = [gx, gy, gz]
            root_p = f"/World/Env_{i:04d}"; UsdGeom.Xform.Define(self.stage, root_p)
            h_path = f"{root_p}/Housing"; h_xf = UsdGeom.Xform.Define(self.stage, h_path)
            UsdGeom.Xformable(h_xf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(gx, gy, gz))
            UsdGeom.Xformable(h_xf.GetPrim()).AddOrientOp().Set(q_usd)
            rb_h = UsdPhysics.RigidBodyAPI.Apply(h_xf.GetPrim()); rb_h.CreateRigidBodyEnabledAttr(True); rb_h.CreateKinematicEnabledAttr(True)

            c_path = f"{root_p}/Carriage"; c_xf = UsdGeom.Xform.Define(self.stage, c_path)
            UsdGeom.Xformable(c_xf.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(gx, gy, gz))
            UsdGeom.Xformable(c_xf.GetPrim()).AddOrientOp().Set(q_usd)
            UsdGeom.Cube.Define(self.stage, f"{c_path}/Geo").CreateSizeAttr(L_CHAR)
            UsdPhysics.RigidBodyAPI.Apply(c_xf.GetPrim()).CreateRigidBodyEnabledAttr(True)
            ma = UsdPhysics.MassAPI.Apply(c_xf.GetPrim()); ma.CreateMassAttr(1.5)
            I_nom = float(1.5 * L_CHAR * L_CHAR); ma.CreateDiagonalInertiaAttr(Gf.Vec3f(I_nom, I_nom, I_nom))
            prb = PhysxSchema.PhysxRigidBodyAPI.Apply(c_xf.GetPrim()); prb.CreateLinearDampingAttr(0.15); prb.CreateAngularDampingAttr(0.15)

            if loc_m < 6:
                self.env_joint_kind[i] = 0; ax_id = loc_m // 2; sgn = +1.0 if (loc_m % 2 == 0) else -1.0
                self.env_axis_obj[i] = sgn * axis_vecs[ax_id]
                pj = UsdPhysics.PrismaticJoint.Define(self.stage, f"{root_p}/Joint"); pj.CreateAxisAttr(axis_letters[ax_id])
                lo, hi = (0.0, 0.08) if sgn > 0 else (-0.08, 0.0); pj.CreateLowerLimitAttr(lo); pj.CreateUpperLimitAttr(hi)
                pj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0)); pj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
                pj.CreateBody0Rel().SetTargets([Sdf.Path(h_path)]); pj.CreateBody1Rel().SetTargets([Sdf.Path(c_path)])
            elif loc_m < 12:
                self.env_joint_kind[i] = 1; ax_id = (loc_m - 6) // 2; sgn = +1.0 if ((loc_m - 6) % 2 == 0) else -1.0
                self.env_axis_obj[i] = sgn * axis_vecs[ax_id]
                rj = UsdPhysics.RevoluteJoint.Define(self.stage, f"{root_p}/Joint"); rj.CreateAxisAttr(axis_letters[ax_id])
                lo, hi = (0.0, 32.0) if sgn > 0 else (-32.0, 0.0); rj.CreateLowerLimitAttr(lo); rj.CreateUpperLimitAttr(hi)
                rj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0)); rj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
                rj.CreateBody0Rel().SetTargets([Sdf.Path(h_path)]); rj.CreateBody1Rel().SetTargets([Sdf.Path(c_path)])
            else:
                self.env_joint_kind[i] = 2; sgn = +1.0 if loc_m == 12 else -1.0; hx_loc = -r_h if loc_m == 12 else +r_h
                self.env_axis_obj[i] = np.array([0.0, 0.0, sgn], dtype=np.float64); self.env_hinge_obj[i] = np.array([hx_loc, 0.0, 0.0], dtype=np.float64)
                rj = UsdPhysics.RevoluteJoint.Define(self.stage, f"{root_p}/Joint"); rj.CreateAxisAttr("Z")
                lo, hi = (0.0, 35.0) if sgn > 0 else (-35.0, 0.0); rj.CreateLowerLimitAttr(lo); rj.CreateUpperLimitAttr(hi)
                rj.CreateLocalPos0Attr(Gf.Vec3f(hx_loc, 0, 0)); rj.CreateLocalPos1Attr(Gf.Vec3f(hx_loc, 0, 0))
                rj.CreateBody0Rel().SetTargets([Sdf.Path(h_path)]); rj.CreateBody1Rel().SetTargets([Sdf.Path(c_path)])

        self.sim.reset()
        self.carr_view = RigidPrim("/World/Env_.*/Carriage", name="carriages"); self.carr_view.initialize()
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
        self.q_cmd6 = torch.zeros((self.n_envs, 6), device=self.device); self.g_prev_meas = torch.zeros((self.n_envs, 6), device=self.device)
        self.g_last_true = torch.zeros((self.n_envs, 6), device=self.device); self.tare_g = torch.zeros((self.n_envs, 6), device=self.device)

    def reset_episode(self, params: dict[str, np.ndarray], tare_np: np.ndarray) -> None:
        masses = params["masses"]; m_t = torch.tensor(masses, device=self.device, dtype=torch.float32)
        self.carr_view.set_masses(m_t)
        diag9 = torch.zeros((self.n_envs, 9), dtype=torch.float32)
        inert_cpu = torch.tensor(masses * (L_CHAR * L_CHAR), dtype=torch.float32)
        diag9[:, 0] = inert_cpu; diag9[:, 4] = inert_cpu; diag9[:, 8] = inert_cpu
        self.carr_view._physics_view.set_inertias(diag9, indices=self.all_indices_cpu)
        self.carr_view.set_world_poses(positions=self.base_pos_t, orientations=self.q_w_obj_t)
        self.carr_view.set_velocities(torch.zeros((self.n_envs, 6), device=self.device))
        self.sim.step(render=False)
        self.q_cmd6.zero_(); self.g_last_true.zero_()
        self.tare_g = torch.tensor(tare_np, device=self.device, dtype=torch.float32); self.g_prev_meas = self.tare_g.clone()
        self.ep_regime = torch.tensor(params["regime"], device=self.device, dtype=torch.int64)
        self.ep_fs = torch.tensor(params["f_stiction"], device=self.device, dtype=torch.float32); self.ep_fc = 0.75 * self.ep_fs
        self.ep_bv = torch.tensor(params["b_visc"], device=self.device, dtype=torch.float32)
        self.ep_klatch = torch.tensor(params["k_latch"], device=self.device, dtype=torch.float32)
        self.ep_kw = torch.tensor(params["k_wrist"], device=self.device, dtype=torch.float32); self.ep_bw = 2.0 * 0.80 * torch.sqrt(self.ep_kw * 1.5)
        self.ep_kh = torch.tensor(params["k_handle"], device=self.device, dtype=torch.float32); self.ep_m = m_t; self.ep_mu_rail = float(params["mu_rail"])

    def get_tcp_delta6_vel6(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_cur, q_cur = self.carr_view.get_world_poses()
        dp_tcp = quat_rotate(self.q_tcp_w_t, p_cur - self.base_pos_t)
        dth_tcp = quat_rotate(self.q_tcp_w_t, quat_wxyz_to_rotvec(quat_mul(q_cur, self.q_obj_w_t)))
        q_rel_obj = quat_mul(self.q_obj_w_t, q_cur)
        v6_w = self.carr_view.get_velocities()
        return torch.cat([dp_tcp, L_CHAR * dth_tcp], dim=1), torch.cat([quat_rotate(self.q_tcp_w_t, v6_w[:, :3]), L_CHAR * quat_rotate(self.q_tcp_w_t, v6_w[:, 3:6])], dim=1), q_rel_obj

    def measure_noisy_state(self, noise_lin: np.ndarray, noise_rot: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        delta6, vel6, _ = self.get_tcp_delta6_vel6()
        d_el = self.g_last_true / self.ep_kh[:, None]
        noise_d = torch.tensor(np.concatenate([noise_lin, noise_rot], axis=1), device=self.device, dtype=torch.float32)
        return delta6 + d_el + noise_d, vel6

    def step_control_tick_strict(self, g_des6_tcp: torch.Tensor, active: torch.Tensor, rem_imp_t: torch.Tensor, ft_noise_t: torch.Tensor) -> dict[str, torch.Tensor]:
        N = self.n_envs
        delta6_pre, _, _ = self.get_tcp_delta6_vel6()
        dq_step = (g_des6_tcp - self.g_prev_meas) / 3400.0
        dq_step = dq_step * torch.clamp(0.0032 / torch.clamp(torch.linalg.norm(dq_step, dim=1, keepdim=True), min=1e-9), max=1.0)
        self.q_cmd6 = torch.where(active[:, None], self.q_cmd6 + dq_step, delta6_pre)

        peak_f = torch.zeros(N, device=self.device); peak_t = torch.zeros(N, device=self.device)
        peak_w = torch.zeros(N, device=self.device); imp_gen = torch.zeros(N, device=self.device)
        imp_exhausted = torch.zeros(N, device=self.device, dtype=torch.bool)
        g_arm_last = torch.zeros((N, 6), device=self.device)

        is_pris = self.joint_kind_t == 0; is_crev = self.joint_kind_t == 1; is_door = self.joint_kind_t == 2
        is_rigid_lk = self.ep_regime == 3; is_elast_lk = self.ep_regime == 2

        for _ in range(SUBSTEPS):
            delta6_tcp, vel6_tcp, q_rel_obj = self.get_tcp_delta6_vel6()
            g_arm_raw = self.ep_kw[:, None] * (self.q_cmd6 - delta6_tcp) - self.ep_bw[:, None] * vel6_tcp
            sub_imp = torch.linalg.norm(g_arm_raw, dim=1) * PHYS_DT
            can_app = active & ((imp_gen + sub_imp) <= rem_imp_t)
            imp_exhausted = imp_exhausted | (active & (~can_app))
            rem_l = torch.clamp(rem_imp_t - imp_gen, min=0.0)
            sc = torch.where(active & (~can_app) & (sub_imp > 1e-9), torch.clamp(rem_l / torch.clamp(sub_imp, min=1e-9), 0.0, 1.0), torch.where(can_app, torch.ones_like(rem_l), torch.zeros_like(rem_l)))
            g_arm_tcp = g_arm_raw * sc[:, None]; g_arm_last = g_arm_tcp

            f_obj = quat_rotate(self.q_obj_tcp_t, g_arm_tcp[:, :3]); t_obj = L_CHAR * quat_rotate(self.q_obj_tcp_t, g_arm_tcp[:, 3:6])
            dp_obj = quat_rotate(self.q_obj_tcp_t, delta6_tcp[:, :3]); dth_obj = quat_rotate(self.q_obj_tcp_t, delta6_tcp[:, 3:6] / L_CHAR)
            v_obj = quat_rotate(self.q_obj_tcp_t, vel6_tcp[:, :3]); w_obj = quat_rotate(self.q_obj_tcp_t, vel6_tcp[:, 3:6] / L_CHAR)
            g_obj6 = torch.cat([f_obj, t_obj / L_CHAR], dim=1)

            q_p = torch.sum(dp_obj * self.axis_obj_t, dim=1); v_p = torch.sum(v_obj * self.axis_obj_t, dim=1); d_p = torch.sum(f_obj * self.axis_obj_t, dim=1)
            g_perp_p = torch.linalg.norm(g_obj6 - d_p[:, None] * torch.cat([self.axis_obj_t, torch.zeros_like(self.axis_obj_t)], dim=1), dim=1)

            q_c = L_CHAR * torch.sum(dth_obj * self.axis_obj_t, dim=1); v_c = L_CHAR * torch.sum(w_obj * self.axis_obj_t, dim=1); d_c = torch.sum((t_obj / L_CHAR) * self.axis_obj_t, dim=1)
            g_perp_c = torch.linalg.norm(g_obj6 - d_c[:, None] * torch.cat([torch.zeros_like(self.axis_obj_t), self.axis_obj_t], dim=1), dim=1)

            r_arm_cur = quat_rotate(q_rel_obj, -self.hinge_obj_t); r_eff = torch.clamp(self.r_hinge_t, min=L_CHAR)
            q_d = r_eff * torch.sum(dth_obj * self.axis_obj_t, dim=1); v_d = r_eff * torch.sum(w_obj * self.axis_obj_t, dim=1)
            d_d = torch.sum((torch.cross(r_arm_cur, f_obj, dim=1) + t_obj) * self.axis_obj_t, dim=1) / r_eff
            r_unit = r_arm_cur / torch.clamp(torch.linalg.norm(r_arm_cur, dim=1, keepdim=True), min=1e-6)
            g_perp_d = torch.sqrt(torch.sum(f_obj * r_unit, dim=1)**2 + f_obj[:, 2]**2 + (t_obj[:, 0]**2 + t_obj[:, 1]**2) / (L_CHAR*L_CHAR) + 1e-12)

            q_j = torch.where(is_pris, q_p, torch.where(is_crev, q_c, q_d))
            v_j = torch.where(is_pris, v_p, torch.where(is_crev, v_c, v_d))
            d_j = torch.where(is_pris, d_p, torch.where(is_crev, d_c, d_d))
            g_perp = torch.where(is_pris, g_perp_p, torch.where(is_crev, g_perp_c, g_perp_d))

            fs_eff = self.ep_fs + self.ep_mu_rail * g_perp; fc_eff = self.ep_fc + self.ep_mu_rail * g_perp
            moving = torch.abs(v_j) > 0.0025; stiction_hold = (~moving) & (torch.abs(d_j) <= fs_eff)
            f_kin = (fc_eff + (fs_eff - fc_eff) * torch.exp(-((v_j / 0.015)**2))) * torch.tanh(v_j / 0.003)
            f_visc = torch.minimum(self.ep_bv * torch.abs(v_j), 0.45 * self.ep_m * torch.abs(v_j) / PHYS_DT) * torch.sign(v_j)
            f_res = torch.where(is_rigid_lk, d_j + 0.55 * self.ep_m * v_j / PHYS_DT,
                                torch.where(is_elast_lk, self.ep_klatch * q_j + 24.0 * v_j + torch.where(q_j > 0.016, 6000.0 * (q_j - 0.016), torch.zeros_like(q_j)),
                                            torch.where(stiction_hold, d_j + 0.45 * self.ep_m * v_j / PHYS_DT, f_kin + f_visc)))

            f_net_obj = f_obj - torch.where(is_pris[:, None], f_res[:, None] * self.axis_obj_t, torch.zeros_like(f_obj))
            t_net_obj = t_obj - torch.where(is_crev[:, None], (L_CHAR * f_res)[:, None] * self.axis_obj_t, torch.zeros_like(t_obj)) \
                              - torch.where(is_door[:, None], (r_eff * f_res)[:, None] * self.axis_obj_t, torch.zeros_like(t_obj))
            f_w = torch.where(active[:, None], quat_rotate(self.q_w_obj_t, f_net_obj), torch.zeros_like(f_obj)).contiguous()
            t_w = torch.where(active[:, None], quat_rotate(self.q_w_obj_t, t_net_obj), torch.zeros_like(t_obj)).contiguous()
            self.carr_view._physics_view.apply_forces_and_torques_at_position(
                force_data=f_w, torque_data=t_w, position_data=self.carr_view.get_world_poses()[0].contiguous(), indices=self.all_indices, is_global=True
            )
            self.sim.step(render=False)

            f_norm = torch.linalg.norm(g_arm_tcp[:, :3], dim=1); t_norm = L_CHAR * torch.linalg.norm(g_arm_tcp[:, 3:6], dim=1); g_norm = torch.linalg.norm(g_arm_tcp, dim=1)
            peak_f = torch.maximum(peak_f, f_norm); peak_t = torch.maximum(peak_t, t_norm); peak_w = torch.maximum(peak_w, g_norm / F_CAP)
            imp_gen = imp_gen + g_norm * PHYS_DT

        self.g_last_true = torch.where(active[:, None], g_arm_last, self.g_last_true)
        self.g_prev_meas = torch.where(active[:, None], g_arm_last + self.tare_g + ft_noise_t, self.g_prev_meas)
        return {"peak_f": peak_f, "peak_t": peak_t, "peak_w": peak_w, "imp_gen": imp_gen, "imp_exhausted": imp_exhausted}


def visual_prior_to_b3(q_vis: torch.Tensor, q_emp: torch.Tensor) -> torch.Tensor:
    if q_vis.ndim != 2 or q_vis.shape[1] != 24:
        raise ValueError(f"Expected [N, 24] TCP-mode priors, got {tuple(q_vis.shape)}")
    if not torch.isfinite(q_vis).all() or (q_vis < 0).any():
        raise ValueError("Invalid visual probabilities")
    if not torch.allclose(q_vis.sum(1), torch.ones_like(q_vis[:, 0]), atol=1e-4):
        raise ValueError("Unnormalized visual probabilities")
    q = 0.95 * q_vis + 0.05 * q_emp.unsqueeze(0)
    b = q.new_zeros((len(q), 73))
    b[:, :72] = 0.25 * q.repeat_interleave(3, dim=1); b[:, 72] = 0.25
    return b


def posterior_to_target_probs(post: torch.Tensor) -> torch.Tensor:
    N = post.shape[0]; tp = torch.zeros((N, 25), device=post.device, dtype=torch.float32)
    pm = post[:, :72].view(N, 24, 3); tp[:, :24] = pm[:, :, 0] + pm[:, :, 1]; tp[:, 24] = post[:, 72] + torch.sum(pm[:, :, 2], dim=1)
    return tp


@torch.no_grad()
def bayesian_update_subset(model: HistoryConditionedEnsembleObsModel, post: torch.Tensor, env_ids: np.ndarray, act_ids: np.ndarray, ctx_mat: torch.Tensor, y_mat: torch.Tensor) -> None:
    if len(env_ids) == 0: return
    device = post.device; B = len(env_ids); H = 73
    h_grid = torch.arange(H, device=device, dtype=torch.long).unsqueeze(0).expand(B, H)
    a_grid = torch.tensor(act_ids, device=device, dtype=torch.long).unsqueeze(1).expand(B, H)
    c_grid = ctx_mat.unsqueeze(1).expand(B, H, 25)
    mu, lv = model(h_grid.reshape(-1), a_grid.reshape(-1), c_grid.reshape(-1, 25))
    mu = mu.view(B, H, 12); lv = lv.view(B, H, 12)
    ll = -0.5 * float(model.beta_temp) * torch.sum(lv + ((y_mat.unsqueeze(1) - mu)**2) * torch.exp(-lv), dim=-1)
    idx_t = torch.tensor(env_ids, device=device, dtype=torch.long)
    lp = torch.log(torch.clamp(post[idx_t], min=1e-12)) + ll
    lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
    post[idx_t] = torch.exp(lp)


@torch.inference_mode()
def _select_2step_chunk(arena: ManifestBoundPhysXArena, model: HistoryConditionedEnsembleObsModel, post_sub: torch.Tensor, ctx_base_sub: torch.Tensor, rem_ticks_sub: np.ndarray, rem_imp_sub: np.ndarray, avail_lists: list[list[int]], crn_eps: torch.Tensor, fur_penalty: float = 0.25) -> np.ndarray:
    device = post_sub.device; B = post_sub.shape[0]; H = 73
    h_all = torch.arange(H, device=device, dtype=torch.long)
    tgt_all = torch.where(h_all == 72, 24, torch.where((h_all % 3) == 2, 24, h_all // 3))
    one_hot = torch.zeros((H, 25), device=device, dtype=torch.float32); one_hot.scatter_(1, tgt_all.unsqueeze(1), 1.0)

    def _ru(tp: torch.Tensor) -> torch.Tensor:
        p_lk = tp[..., 24:25]
        return torch.cat([tp[..., :24] - fur_penalty * p_lk, p_lk], dim=-1).max(dim=-1).values

    beta = float(model.beta_temp); log_p0 = torch.log(torch.clamp(post_sub, min=1e-12))
    u0 = _ru(posterior_to_target_probs(post_sub))
    h_grid = h_all.unsqueeze(0).expand(B, H).reshape(-1)

    act_ids = arena.active_action_ids; nA = len(act_ids)
    act_ticks = np.array([ACTIONS[a]["ticks"] for a in act_ids], dtype=np.int64)
    # Conservative Core-v4.2 impulse estimate (ZERO +0.30 overshoot slack -> zero clamped RigidLk!)
    act_imp_est = np.array([float(np.linalg.norm(ACTIONS[a]["g_des6"])) * ACTIONS[a]["ticks"] * CTRL_DT * 0.96 + 0.16 for a in act_ids], dtype=np.float64)
    act_cost = np.array([ACTIONS[a]["ticks"] * CTRL_DT + 0.012 * imp for a, imp in zip(act_ids, act_imp_est)], dtype=np.float64)
    unload_pos = act_ids.index(ACT_UNLOAD)

    u1_gain = torch.zeros((B, nA), device=device, dtype=torch.float32)
    mu_list, lv_list = [], []
    for ai_pos, a_id in enumerate(act_ids):
        ctx_a = ctx_base_sub.clone(); ctx_a[:, 24] = ACTIONS[a_id]["ticks"] / 12.0
        a_grid = torch.full((B * H,), a_id, device=device, dtype=torch.long)
        c_grid = ctx_a.unsqueeze(1).expand(B, H, 25).reshape(-1, 25)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, lv = model(h_grid, a_grid, c_grid)
        mu = mu.float().view(B, H, 12); lv = lv.float().view(B, H, 12)
        mu_list.append(mu); lv_list.append(lv); inv_v = torch.exp(-lv); std = torch.exp(0.5 * lv)
        eu = torch.zeros(B, device=device, dtype=torch.float32)
        for sgn in (+1.0, -1.0):
            y_s = mu + (sgn * 0.85 * std) * crn_eps; diff = y_s.unsqueeze(2) - mu.unsqueeze(1)
            ll = -0.5 * beta * torch.sum(lv.unsqueeze(1) + (diff * diff) * inv_v.unsqueeze(1), dim=-1)
            lp = log_p0.unsqueeze(1) + ll; lp = lp - torch.logsumexp(lp, dim=-1, keepdim=True)
            eu = eu + 0.5 * torch.sum(post_sub * _ru(torch.matmul(torch.exp(lp), one_hot)), dim=-1)
        u1_gain[:, ai_pos] = torch.clamp(eu - u0, min=0.0)

    mu_all = torch.stack(mu_list, dim=1); lv_all = torch.stack(lv_list, dim=1)
    u1_np = u1_gain.detach().cpu().numpy(); M1 = 4
    top4_pos = np.full((B, M1), unload_pos, dtype=np.int64); top4_valid = np.zeros((B, M1), dtype=bool)
    for b in range(B):
        feas = [pos for pos, a_id in enumerate(act_ids) if (a_id in avail_lists[b]) and (act_ticks[pos] <= rem_ticks_sub[b]) and (act_imp_est[pos] <= rem_imp_sub[b])]
        if not feas: continue
        for j, (_, pos) in enumerate(sorted(((u1_np[b, pos] / act_cost[pos], pos) for pos in feas), reverse=True)[:M1]):
            top4_pos[b, j] = pos; top4_valid[b, j] = True

    K2 = min(12, H)
    tp_w, tp_h = torch.topk(post_sub, k=K2, dim=1); tp_w = tp_w / torch.clamp(tp_w.sum(dim=1, keepdim=True), min=1e-9)
    top4_t = torch.tensor(top4_pos, device=device, dtype=torch.long)
    idx_g = top4_t.view(B, M1, 1, 1).expand(B, M1, H, 12)
    mu1 = torch.gather(mu_all, 1, idx_g); lv1 = torch.gather(lv_all, 1, idx_g); inv1 = torch.exp(-lv1)
    y1_k = torch.gather(mu1, 2, tp_h.view(B, 1, K2, 1).expand(B, M1, K2, 12))
    diff1 = y1_k.unsqueeze(3) - mu1.unsqueeze(2)
    ll1 = -0.5 * beta * torch.sum(lv1.unsqueeze(2) + (diff1 * diff1) * inv1.unsqueeze(2), dim=-1)
    lp1 = log_p0.view(B, 1, 1, H) + ll1; lp1 = lp1 - torch.logsumexp(lp1, dim=-1, keepdim=True)
    v_k2 = _ru(torch.matmul(torch.exp(lp1), one_hot))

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
    rem_t2 = torch.tensor(rem_ticks_sub, device=device, dtype=torch.int64).unsqueeze(1) - act_ticks_t[top4_t]
    rem_j2 = torch.tensor(rem_imp_sub, device=device, dtype=torch.float32).unsqueeze(1) - act_imp_t[top4_t]
    BMK = B * M1 * K2
    h2_flat = h_all.view(1, H).expand(BMK, H).reshape(-1); bmk_arange = torch.arange(BMK, device=device)
    tp_h_flat = tp_h.view(B, 1, K2).expand(B, M1, K2).reshape(BMK)

    for j2 in range(5):
        pos2_np = cand2_pos[:, j2]; pos2_t = torch.tensor(pos2_np, device=device, dtype=torch.long)
        a2_t = torch.tensor(act_ids_arr[pos2_np], device=device, dtype=torch.long)
        feas2 = (pos2_t.unsqueeze(1) != top4_t) & (act_ticks_t[pos2_t].unsqueeze(1) <= rem_t2) & (act_imp_t[pos2_t].unsqueeze(1) <= rem_j2)
        if j2 < M1:
            feas2 = feas2 & torch.tensor(top4_valid[:, j2], device=device, dtype=torch.bool).unsqueeze(1)
        if not torch.any(feas2): continue
        ctx2_j = ctx2_base.clone(); ctx2_j[..., 24] = (act_ticks_t[pos2_t].float() / 12.0).view(B, 1, 1)
        a2_flat = a2_t.view(B, 1, 1, 1).expand(B, M1, K2, H).reshape(-1)
        c2_flat = ctx2_j.view(BMK, 1, 25).expand(BMK, H, 25).reshape(-1, 25)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu2, lv2 = model(h2_flat, a2_flat, c2_flat)
        mu2 = mu2.float().view(BMK, H, 12); lv2 = lv2.float().view(BMK, H, 12); inv2 = torch.exp(-lv2)
        y2_k = mu2[bmk_arange, tp_h_flat]; diff2 = y2_k.unsqueeze(1) - mu2
        ll2 = -0.5 * beta * torch.sum(lv2 + (diff2 * diff2) * inv2, dim=-1)
        lp2 = lp1.view(BMK, H) + ll2; lp2 = lp2 - torch.logsumexp(lp2, dim=-1, keepdim=True)
        u_after2 = _ru(torch.matmul(torch.exp(lp2), one_hot)).view(B, M1, K2) - 0.015 * act_cost_t[pos2_t].view(B, 1, 1)
        v_k2 = torch.where(feas2.unsqueeze(2), torch.maximum(v_k2, u_after2), v_k2)

    val1 = torch.sum(tp_w.unsqueeze(1) * v_k2, dim=-1) - 0.025 * act_cost_t[top4_t]
    val1 = torch.where(torch.tensor(top4_valid, device=device, dtype=torch.bool), val1, torch.full_like(val1, -1e9))
    best_m1 = torch.argmax(val1, dim=1).detach().cpu().numpy()
    return np.array([act_ids[top4_pos[b, best_m1[b]]] if top4_valid[b, best_m1[b]] else ACT_UNLOAD for b in range(B)], dtype=np.int64)


def select_2step_actions_chunked(arena, model, post_sub, ctx_base_sub, rem_ticks_sub, rem_imp_sub, avail_lists, crn_eps, chunk_size: int = 300) -> np.ndarray:
    B = post_sub.shape[0]
    if B <= chunk_size:
        return _select_2step_chunk(arena, model, post_sub, ctx_base_sub, rem_ticks_sub, rem_imp_sub, avail_lists, crn_eps)
    outs = []
    for st in range(0, B, chunk_size):
        ed = min(B, st + chunk_size)
        outs.append(_select_2step_chunk(arena, model, post_sub[st:ed], ctx_base_sub[st:ed], rem_ticks_sub[st:ed], rem_imp_sub[st:ed], avail_lists[st:ed], crn_eps))
    return np.concatenate(outs, axis=0)


def _seed_from_key(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)


def sample_fixed_regime_params_by_uid(
    arena: ManifestBoundPhysXArena,
    split: str,
    fixed_regime: int,
    view_idx: int,
    mu_rail: float,
    eval_seed: int,
    max_ticks: int = 40,
) -> dict[str, np.ndarray]:
    """Astra P0-A: Strictly isolated per-(eval_seed, split, asset_uid, view, regime, stream) physics & sensor noise!

    - Zero noise-stream reuse across val_fur / test_id / test_ood even when N=1,200 is identical.
    - Shared identically across ALL policies and ALL 3 training seeds on the exact same scene.
    """
    N = arena.n_envs
    regime = np.full(N, fixed_regime, dtype=np.int64)
    f_stiction = np.zeros(N); b_visc = np.zeros(N); k_latch = np.zeros(N)
    k_wrist = np.zeros(N); k_handle = np.zeros(N); masses = np.zeros(N); tare_np = np.zeros((N, 6))
    ft_noise_all = np.zeros((max_ticks, N, 6), dtype=np.float32)
    dl_noise_all = np.zeros((max_ticks, N, 3), dtype=np.float32)
    dr_noise_all = np.zeros((max_ticks, N, 3), dtype=np.float32)
    for i, a in enumerate(arena.assets):
        uid = a["asset_uid"]
        r_phys = np.random.default_rng(_seed_from_key(f"{eval_seed}|{split}|{uid}|v{view_idx}|r{fixed_regime}|phys"))
        if fixed_regime == 0:
            f_stiction[i] = r_phys.uniform(3.5, 9.0); b_visc[i] = r_phys.uniform(12.0, 45.0)
        elif fixed_regime == 1:
            if r_phys.random() < 0.5:
                f_stiction[i] = r_phys.uniform(16.5, 22.0); b_visc[i] = r_phys.uniform(45.0, 95.0)
            else:
                f_stiction[i] = r_phys.uniform(5.0, 10.5); b_visc[i] = r_phys.uniform(240.0, 420.0)
        elif fixed_regime == 2:
            f_stiction[i] = 1.0; b_visc[i] = 18.0; k_latch[i] = r_phys.uniform(1500.0, 3200.0)
        else:
            f_stiction[i] = 100.0; b_visc[i] = 100.0
        k_wrist[i] = r_phys.uniform(1600.0, 3200.0); k_handle[i] = r_phys.uniform(18000.0, 35000.0)
        masses[i] = r_phys.uniform(0.8, 3.5); tare_np[i] = r_phys.normal(0.0, 0.20, size=6)

        r_ft = np.random.default_rng(_seed_from_key(f"{eval_seed}|{split}|{uid}|v{view_idx}|r{fixed_regime}|ft"))
        r_dl = np.random.default_rng(_seed_from_key(f"{eval_seed}|{split}|{uid}|v{view_idx}|r{fixed_regime}|dl"))
        r_dr = np.random.default_rng(_seed_from_key(f"{eval_seed}|{split}|{uid}|v{view_idx}|r{fixed_regime}|dr"))
        ft_noise_all[:, i, :] = r_ft.normal(0.0, 0.30, size=(max_ticks, 6)).astype(np.float32)
        dl_noise_all[:, i, :] = r_dl.normal(0.0, 0.00035, size=(max_ticks, 3)).astype(np.float32)
        dr_noise_all[:, i, :] = r_dr.normal(0.0, math.radians(0.45) * L_CHAR, size=(max_ticks, 3)).astype(np.float32)

    target_gt = np.where(regime >= 2, 24, arena.env_tcp_mode)
    return {
        "regime": regime, "f_stiction": f_stiction, "b_visc": b_visc, "k_latch": k_latch,
        "k_wrist": k_wrist, "k_handle": k_handle, "masses": masses, "mu_rail": mu_rail,
        "target_gt": target_gt, "tare_np": tare_np,
        "ft_noise_all": ft_noise_all, "dl_noise_all": dl_noise_all, "dr_noise_all": dr_noise_all,
    }


def run_closed_loop_with_prior(
    arena: ManifestBoundPhysXArena,
    model: HistoryConditionedEnsembleObsModel,
    params: dict[str, np.ndarray],
    q_vis_np: np.ndarray,
    q_emp_t: torch.Tensor,
    T_max_ticks: int,
    J_max_Ns: float,
    planner_crn_seed: int,
    planner_chunk: int = 300,
    stop_thresh: float = 0.96,
) -> dict:
    N = arena.n_envs
    ft_noise_all = params["ft_noise_all"]
    dl_noise_all = params["dl_noise_all"]
    dr_noise_all = params["dr_noise_all"]
    # Planner CRN strictly independent of hidden regime r (Astra P0-A!)
    crn_g = torch.Generator(device=arena.device).manual_seed(int(planner_crn_seed) & 0x7FFFFFFF)
    crn_eps = torch.randn((1, 73, 12), generator=crn_g, device=arena.device)

    arena.reset_episode(params, params["tare_np"])
    post = visual_prior_to_b3(torch.tensor(q_vis_np, device=arena.device, dtype=torch.float32), q_emp_t)

    done = np.zeros(N, dtype=bool); tot_ticks = np.zeros(N, dtype=np.int64); tot_imp_gen = np.zeros(N, dtype=np.float64)
    pk_f_max = np.zeros(N); pk_t_max = np.zeros(N); pk_w_max = np.zeros(N)
    rem_imp_t = torch.full((N,), float(J_max_Ns), device=arena.device, dtype=torch.float32)

    cur_act = np.full(N, -1, dtype=np.int64); ticks_left = np.zeros(N, dtype=np.int64); ticks_done = np.zeros(N, dtype=np.int64)
    act_clamped = np.zeros(N, dtype=bool)
    d_st = torch.zeros((N, 6), device=arena.device); v_st = torch.zeros((N, 6), device=arena.device)
    g_st = torch.zeros((N, 6), device=arena.device); q_st = torch.zeros((N, 6), device=arena.device)
    tried_static = [set() for _ in range(N)]

    for t in range(T_max_ticks + 1):
        d_cur, v_cur = arena.measure_noisy_state(dl_noise_all[t], dr_noise_all[t])
        g_cur = arena.g_prev_meas.clone(); q_cur = arena.q_cmd6.clone()
        rem_t_np = T_max_ticks - tot_ticks; rem_j_np = rem_imp_t.detach().cpu().numpy()

        fin_ids = np.where((~done) & (cur_act >= 0) & ((ticks_left == 0) | (t == T_max_ticks) | (rem_j_np <= 0.02) | act_clamped))[0]
        if len(fin_ids) > 0:
            # Core-v4.2 smoking-gun fix: NEVER update B3 on budget-clamped/truncated actions!
            valid_upd = np.array([i for i in fin_ids if (ticks_left[i] == 0) and (not act_clamped[i])], dtype=np.int64)
            clamped_fin = np.array([i for i in fin_ids if not ((ticks_left[i] == 0) and (not act_clamped[i]))], dtype=np.int64)
            if len(valid_upd) > 0:
                vu_t = torch.tensor(valid_upd, device=arena.device, dtype=torch.long)
                dt_t = torch.tensor(ticks_done[valid_upd].astype(np.float32) / 12.0, device=arena.device).unsqueeze(1)
                ctx_fin = torch.cat([d_st[vu_t]*100.0, v_st[vu_t]*10.0, g_st[vu_t]/24.0, q_st[vu_t]*100.0, dt_t], dim=1)
                y_fin = torch.cat([(d_cur[vu_t] - d_st[vu_t])*100.0, g_cur[vu_t]/24.0], dim=1)
                bayesian_update_subset(model, post, valid_upd, cur_act[valid_upd], ctx_fin, y_fin)
                max_tp_fin = posterior_to_target_probs(post[vu_t]).max(dim=1).values.detach().cpu().numpy()
                d_n = torch.linalg.norm(d_cur[vu_t], dim=1).detach().cpu().numpy()
                for idx_k, i in enumerate(valid_upd):
                    if cur_act[i] != ACT_UNLOAD and float(d_n[idx_k]) < 0.0028:
                        tried_static[i].add(int(cur_act[i]))
                        if 12 <= cur_act[i] < 24: tried_static[i].add(int(cur_act[i]) - 12)
                    cur_act[i] = -1; ticks_done[i] = 0
                    if max_tp_fin[idx_k] >= stop_thresh or t == T_max_ticks or rem_j_np[i] <= 0.05:
                        done[i] = True
            for i in clamped_fin:
                cur_act[i] = -1; ticks_done[i] = 0; act_clamped[i] = False; done[i] = True
        if t == T_max_ticks: break

        ready_ids = np.where((~done) & (cur_act < 0))[0]
        if len(ready_ids) > 0:
            can_plan = [i for i in ready_ids if rem_t_np[i] >= 7 and rem_j_np[i] > 0.16]
            for i in ready_ids:
                if i not in can_plan: done[i] = True
            if can_plan:
                cp_arr = np.array(can_plan, dtype=np.int64); cp_t = torch.tensor(cp_arr, device=arena.device, dtype=torch.long)
                d_n = torch.linalg.norm(d_cur[cp_t], dim=1).detach().cpu().numpy(); g_n = torch.linalg.norm(g_cur[cp_t], dim=1).detach().cpu().numpy()
                avail_l = []
                for idx_k, i in enumerate(can_plan):
                    allow_u = (float(d_n[idx_k]) >= 0.0025) or (float(g_n[idx_k]) >= 6.0)
                    c_i = [a for a in arena.active_action_ids if (a not in tried_static[i]) and (a != ACT_UNLOAD or allow_u)]
                    avail_l.append(c_i if c_i else [ACT_UNLOAD])
                ctx_sub = torch.cat([d_cur[cp_t]*100.0, v_cur[cp_t]*10.0, g_cur[cp_t]/24.0, q_cur[cp_t]*100.0, torch.ones((len(can_plan), 1), device=arena.device)], dim=1)
                next_a = select_2step_actions_chunked(arena, model, post[cp_t], ctx_sub, rem_t_np[cp_arr], rem_j_np[cp_arr], avail_l, crn_eps, chunk_size=planner_chunk)
                started = []
                for idx_k, i in enumerate(can_plan):
                    a_pick = int(next_a[idx_k])
                    if ACTIONS[a_pick]["ticks"] > rem_t_np[i]:
                        done[i] = True; continue
                    cur_act[i] = a_pick; ticks_left[i] = ACTIONS[a_pick]["ticks"]; ticks_done[i] = 0; started.append(i)
                if started:
                    st_t = torch.tensor(started, device=arena.device, dtype=torch.long)
                    d_st[st_t] = d_cur[st_t]; v_st[st_t] = v_cur[st_t]; g_st[st_t] = g_cur[st_t]; q_st[st_t] = q_cur[st_t]

        step_act_np = (~done) & (cur_act >= 0)
        if not np.any(step_act_np): break
        step_act_t = torch.tensor(step_act_np, device=arena.device, dtype=torch.bool)
        safe_act = np.where(cur_act >= 0, cur_act, ACT_UNLOAD)
        ramp_t = torch.clamp(torch.tensor((ticks_done + 1).astype(np.float32) / 3.0, device=arena.device), max=1.0).unsqueeze(1)
        g_tgt_t = arena.actions_g_des_t[torch.tensor(safe_act, device=arena.device, dtype=torch.long)]
        g_des_t = torch.where(step_act_t[:, None], (1.0 - ramp_t) * g_st + ramp_t * g_tgt_t, torch.zeros_like(g_st))
        st = arena.step_control_tick_strict(g_des_t, step_act_t, rem_imp_t, torch.tensor(ft_noise_all[t], device=arena.device))
        ig = st["imp_gen"].detach().cpu().numpy()
        rem_imp_t = torch.clamp(rem_imp_t - torch.where(step_act_t, st["imp_gen"], torch.zeros_like(st["imp_gen"])), min=0.0)
        tot_ticks += step_act_np.astype(np.int64); tot_imp_gen += np.where(step_act_np, ig, 0.0)
        pk_f_max = np.maximum(pk_f_max, np.where(step_act_np, st["peak_f"].detach().cpu().numpy(), 0.0))
        pk_t_max = np.maximum(pk_t_max, np.where(step_act_np, st["peak_t"].detach().cpu().numpy(), 0.0))
        pk_w_max = np.maximum(pk_w_max, np.where(step_act_np, st["peak_w"].detach().cpu().numpy(), 0.0))
        act_clamped = act_clamped | (step_act_np & st["imp_exhausted"].detach().cpu().numpy())
        ticks_left = np.where(step_act_np, ticks_left - 1, ticks_left); ticks_done = np.where(step_act_np, ticks_done + 1, ticks_done)

    tp_final = posterior_to_target_probs(post).detach().cpu().numpy()
    pred_target = np.argmax(tp_final, axis=1)
    safe_ok = (pk_f_max < F_SAFE) & (pk_t_max < T_SAFE) & (pk_w_max < W_SAFE_NORM)
    budget_viol = (tot_ticks > T_max_ticks) | (tot_imp_gen > J_max_Ns + 1e-3)
    return {
        "tp_final": tp_final.astype(np.float32), "pred_target": pred_target.astype(np.int64),
        "safe_ok": safe_ok, "budget_viol": budget_viol,
        "success": safe_ok & (~budget_viol) & (pred_target == params["target_gt"]),
        "ticks": tot_ticks.astype(np.int16), "imp_gen": tot_imp_gen.astype(np.float32),
    }


def bijective_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """TRUE bijective derangement: every index moves to a DISTINCT target AND exact bijection preserves marginal!"""
    assert n >= 2
    base = np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == base):
            assert len(set(p.tolist())) == n
            return p


def build_analytical_camera_bayes_table() -> np.ndarray:
    """Astra Sec. 2(e): Exact analytical P(true_tcp_mode | camera_octant) with ZERO training!"""
    dirs12 = np.zeros((12, 6), dtype=np.float64)
    for i in range(6):
        dirs12[2 * i, i] = +1.0; dirs12[2 * i + 1, i] = -1.0

    def _map_lm(lm: int, r: int) -> int:
        R = CUBIC_ROTS[r]
        if lm < 6: return int(np.argmax(dirs12[:6, :3] @ (R @ dirs12[lm, :3])))
        if lm < 12: return 6 + int(np.argmax(dirs12[6:12, 3:6] @ (R @ dirs12[lm, 3:6])))
        return 12 + r * 2 + (0 if lm == 12 else 1)

    # Exact population local-mode prior averaged over 5 families (1/5 each)
    p_loc = {
        0: 0.2 * 0.5, 1: 0.2 * 0.5,
        2: 0.2 * (0.5 + 5.0 / 18.0),
        3: 0.2 * (0.5 + 1.0 / 3.0 + 1.0 / 3.0),
        4: 0.2 * (1.0 / 3.0), 6: 0.2 * (1.0 / 3.0),
        8: 0.2 * (1.0 / 3.0), 9: 0.2 * (1.0 / 3.0),
        12: 0.2 * (13.0 / 36.0), 13: 0.2 * (13.0 / 36.0),
    }
    assert abs(sum(p_loc.values()) - 1.0) < 1e-12
    table = np.zeros((8, 24), dtype=np.float64)
    for o in range(8):
        s = np.array([1.0 if (o & 4) else -1.0, 1.0 if (o & 2) else -1.0, 1.0 if (o & 1) else -1.0])
        compat_r = [r for r in range(6) if float(np.dot(s, CUBIC_ROTS[r] @ np.array([0.0, 1.0, 0.0]))) > 0.0]
        assert len(compat_r) == 3
        for r in compat_r:
            for lm, pr in p_loc.items():
                table[o, _map_lm(lm, r)] += (1.0 / 3.0) * pr
    # Verify exact analytical MI matches Astra's 0.1242 nats!
    pm = table.mean(axis=0)
    h_m = -float(np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0))))
    h_m_given_o = -float(np.mean(np.sum(table * np.log(np.clip(table, 1e-12, 1.0)), axis=1)))
    mi = h_m - h_m_given_o
    assert abs(mi - 0.1242) < 0.002, f"Unexpected analytical Camera_Bayes MI={mi:.5f}"
    print(f"[CAMERA_BAYES ANALYTICAL CHECK PASS] H(m)={h_m:.4f}, H(m|oct)={h_m_given_o:.4f}, MI={mi:.5f} nats", flush=True)
    return table.astype(np.float32)


def conditional_octant_derangement(probs_n_v: np.ndarray, octants_n_v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Astra Sec. 2(e): True bijective derangement WITHIN each camera octant across DISTINCT assets!"""
    n_a, V, C = probs_n_v.shape
    out = np.zeros_like(probs_n_v)
    flat_p = probs_n_v.reshape(-1, C)
    flat_o = octants_n_v.reshape(-1)
    flat_a = np.repeat(np.arange(n_a), V)
    out_flat = np.zeros_like(flat_p)
    for o in range(8):
        idxs = np.where(flat_o == o)[0]
        if len(idxs) < 2:
            out_flat[idxs] = flat_p[idxs]; continue
        a_sub = flat_a[idxs]
        # Rejection-sampled cross-asset bijection within octant o
        for _ in range(5000):
            perm = rng.permutation(len(idxs))
            if not np.any(a_sub[perm] == a_sub):
                out_flat[idxs] = flat_p[idxs[perm]]
                break
        else:
            raise RuntimeError(f"Failed cross-asset derangement in octant {o}")
    out = out_flat.reshape(n_a, V, C)
    assert np.allclose(out.mean(axis=(0, 1)), probs_n_v.mean(axis=(0, 1)), atol=1e-6), "Cond derangement marginal drift!"
    return out


def main():
    t0 = time.monotonic()
    device = torch.device("cuda:0")
    data_dir = Path(args.data_dir); preds_dir = Path(args.preds_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.b3_ckpt, map_location=device, weights_only=False)
    model = HistoryConditionedEnsembleObsModel(n_ens=5, y_dim=12).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.beta_temp = float(ckpt["beta_temp"]); model.eval()
    print(f"[FROZEN V4.2 B3 LOADED] {args.b3_ckpt} | beta={model.beta_temp} | train_seed={args.seed} | eval_seed={args.eval_seed}", flush=True)

    all_splits = ["train", "val_select", "val_temp", "val_fur", "test_id", "test_ood"]
    hashes_exp = [json.loads((data_dir / f"{s}_manifest.json").read_text())["manifest_hash"] for s in all_splits]
    mf = json.loads((data_dir / f"{args.split}_manifest.json").read_text())
    assets = mf["assets"]; n_a = len(assets); V = int(mf["views_per_asset"])

    cam_oct_flat = np.load(data_dir / args.split / "cam_octant.npy")
    cam_oct_nv = cam_oct_flat.reshape(n_a, V)

    tr_labels = np.load(data_dir / "train/true_tcp_mode.npy")
    q_emp_np = np.bincount(tr_labels, minlength=24).astype(np.float32); q_emp_np /= q_emp_np.sum()
    q_emp_t = torch.tensor(q_emp_np, device=device, dtype=torch.float32)

    print(f"[MANIFEST ARENA | {args.split}] Building {n_a} exact mechanisms (V={V})...", flush=True)
    arena = ManifestBoundPhysXArena(assets, device, seed=args.eval_seed)

    key_map = {"val_fur": ("probs_val_fur", "val_fur_asset_uids", "val_fur_view_uids"),
               "test_id": ("probs_id", "id_asset_uids", "id_view_uids"),
               "test_ood": ("probs_ood", "ood_asset_uids", "ood_view_uids")}
    pk, ak, vk = key_map[args.split]

    learned_models = ["camera_only", "rgb_scratch", "dinov2_rgb", "depth_2d", "xyz_image", "pointnet2_xyz", "rgbd_fusion", "rgbd_xyz_fusion", "rgbd_late_fusion"]
    if args.include_diagnostics:
        learned_models += ["pointnet2_full_frustum", "dinov2_rgb_masked"]

    priors: dict[str, np.ndarray] = {}
    if not args.skip_static_controls:
        priors["Blind_Emp"] = np.broadcast_to(q_emp_np[None, None, :], (n_a, V, 24)).copy()
        cb_table = build_analytical_camera_bayes_table()
        priors["Camera_Bayes"] = cb_table[cam_oct_nv].copy()

    for mn in learned_models:
        pfile = preds_dir / f"preds_{mn}_seed{args.seed}.npz"
        if not pfile.exists(): pfile = preds_dir / mn / f"preds_{mn}_seed{args.seed}.npz"
        if not pfile.exists():
            print(f"  [SKIP MISSING PREDICTIONS] {pfile}", flush=True)
            continue
        d = np.load(pfile, allow_pickle=False)
        assert [str(x) for x in d["manifest_hashes"]] == hashes_exp, f"Manifest hash mismatch for {mn}!"
        probs = d[pk]; a_uids = d[ak]; v_uids = d[vk]
        imap = {(str(a_uids[k]), int(str(v_uids[k]).rsplit("_v", 1)[1])): probs[k] for k in range(len(a_uids))}
        arr = np.zeros((n_a, V, 24), dtype=np.float32)
        for i, a in enumerate(assets):
            for vi in range(V): arr[i, vi] = imap[(a["asset_uid"], vi)]
        priors[mn] = arr

    # Astra Sec. 2(e): Direct negative controls of PointNet++ (global & within-camera-octant conditional derangement!)
    if "pointnet2_xyz" in priors:
        rng_sh1 = np.random.default_rng(_seed_from_key(f"{args.eval_seed}|{args.split}|s{args.seed}|shuf_pn2"))
        perm = bijective_derangement(n_a, rng_sh1)
        priors["Shuffled_PN2"] = priors["pointnet2_xyz"][perm].copy()
        assert np.allclose(priors["Shuffled_PN2"].mean(axis=(0, 1)), priors["pointnet2_xyz"].mean(axis=(0, 1)), atol=1e-6)
        rng_sh2 = np.random.default_rng(_seed_from_key(f"{args.eval_seed}|{args.split}|s{args.seed}|shuf_pn2_cond"))
        priors["Shuffled_PN2_Cond"] = conditional_octant_derangement(priors["pointnet2_xyz"], cam_oct_nv, rng_sh2)

    if not args.skip_static_controls:
        priors["Oracle_Geo"] = np.repeat(np.array([a["compatible_mode_dist_tcp"] for a in assets], dtype=np.float32)[:, None, :], V, axis=1)

    if args.priors != "ALL":
        wanted = [x.strip() for x in args.priors.split(",") if x.strip()]
        prior_names = [p for p in wanted if p in priors]
    else:
        prior_names = list(priors.keys())

    budget_specs = [("B_Tight_450ms", 27, 7.5), ("B_Main_650ms", 39, 10.5)]
    regimes_to_run = [2, 3] if args.split == "val_fur" else [0, 1, 2, 3]

    params_map = {
        (vi, r): sample_fixed_regime_params_by_uid(arena, args.split, r, vi, args.mu_rail, args.eval_seed, max_ticks=40)
        for vi in range(V) for r in regimes_to_run
    }

    dump: dict[str, np.ndarray] = {
        "split": np.array([args.split]), "manifest_hash": np.array([mf["manifest_hash"]]),
        "train_seed": np.array([args.seed], dtype=np.int64),
        "eval_seed": np.array([args.eval_seed], dtype=np.int64),
        "asset_uids": np.array([a["asset_uid"] for a in assets]),
        "families": np.array([int(a["family"]) for a in assets], dtype=np.int64),
        "rot_ids": np.array([int(a["rot_id"]) for a in assets], dtype=np.int64),
        "ood_shifts": np.array([a["ood_shift"] for a in assets]),
        "cam_octants": cam_oct_nv.astype(np.int64),
        "regimes_run": np.array(regimes_to_run, dtype=np.int64),
        "prior_names": np.array(prior_names),
    }
    nR = len(regimes_to_run)
    for bn, t_max, j_max in budget_specs:
        print(f"\n--- Rollouts [{args.split} | {bn} | {n_a} assets x {V} views x {nR} regimes | train_s={args.seed} eval_s={args.eval_seed}] ---", flush=True)
        for pn in prior_names:
            tp_out = np.zeros((n_a, V, nR, 25), dtype=np.float32)
            gt_out = np.zeros((n_a, V, nR), dtype=np.int64)
            sf_out = np.zeros((n_a, V, nR), dtype=bool)
            bv_out = np.zeros((n_a, V, nR), dtype=bool)
            sc_out = np.zeros((n_a, V, nR), dtype=bool)
            tk_out = np.zeros((n_a, V, nR), dtype=np.int16)
            ig_out = np.zeros((n_a, V, nR), dtype=np.float32)

            for vi in range(V):
                planner_crn_seed = _seed_from_key(f"{args.eval_seed}|{args.split}|v{vi}|planner_crn")
                for ri, r in enumerate(regimes_to_run):
                    ev = run_closed_loop_with_prior(
                        arena, model, params_map[(vi, r)], priors[pn][:, vi], q_emp_t,
                        t_max, j_max, planner_crn_seed, planner_chunk=args.planner_chunk,
                    )
                    tp_out[:, vi, ri] = ev["tp_final"]; gt_out[:, vi, ri] = params_map[(vi, r)]["target_gt"]
                    sf_out[:, vi, ri] = ev["safe_ok"]; bv_out[:, vi, ri] = ev["budget_viol"]
                    sc_out[:, vi, ri] = ev["success"]; tk_out[:, vi, ri] = ev["ticks"]; ig_out[:, vi, ri] = ev["imp_gen"]

            dump[f"{bn}__{pn}__tp"] = tp_out; dump[f"{bn}__{pn}__gt"] = gt_out
            dump[f"{bn}__{pn}__safe"] = sf_out; dump[f"{bn}__{pn}__bviol"] = bv_out
            dump[f"{bn}__{pn}__succ"] = sc_out; dump[f"{bn}__{pn}__ticks"] = tk_out; dump[f"{bn}__{pn}__imp"] = ig_out
            print(f"  {pn:22s} | SafeID={100*sc_out.mean():5.1f}% | Safe={100*sf_out.mean():5.1f}% | BViol={100*bv_out.mean():4.1f}% | Time={tk_out.mean()*CTRL_DT*1000:5.1f}ms ({time.monotonic()-t0:.1f}s)", flush=True)

    out_npz = out_dir / f"rollouts_{args.split}_seed{args.seed}.npz"
    np.savez_compressed(out_npz, **dump)
    print(f"[ROLLOUT SPLIT DONE] {args.split} -> {out_npz} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
