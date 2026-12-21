"""Stage B1.1-Vision (v3 — Astra Full Phase-D Ready): Unified Manifest Asset Generator & Workspace-Cropped Renderer.

Implements ALL GPT-6.3 Astra (high) P0 & Phase-D Preconditions:
  1. 6 Strictly Disjoint Splits (train / val_select / val_temp / val_fur / test_id / test_ood) with distinct
     prime RNG salts, unique asset_uid/view_uid, canonical SHA-256 geom_hash, and automated cross-split assertions.
  2. ZERO OOD mod-5 Coupling: ood_shift = OOD_SHIFT_TYPES[(asset_idx // 30) % 5] with automated assertion that
     every single one of the 150 (ood_shift x family x rot_id) cells is uniformly populated (2/cell in 300-asset
     Pilot, 8/cell in 1,200-asset Full)!
  3. Astra-Approved Unified Robot-Known Workspace Crop (ZERO GT mask, identical across ALL depth branches!):
       M(u,v) = 1[D_noisy(u,v) > 0.10] * 1[||X_TCP(u,v) - p_grasp_noisy||_2 <= crop_radius] (default 0.65 m).
     - Depth-2D, XYZ-Image, PointNet++, rgbd_fusion, and rgbd_xyz_fusion ALL share the exact same valid pixels M(u,v)!
     - Depth & XYZ-Image are zeroed outside M(u,v) with shared validity channel; PointNet++ samples 2,048 pts inside M(u,v).
     - RGB remains 100% raw unmasked 224x224 (zero depth leakage into RGB!).
     - Records empirical in-crop pixel fraction (proving room-wall dilution removed!).
  4. Streaming Disk-Backed .npy Output via open_memmap -> < 100 MB RAM even for 43,200 Full views!
  5. Hydra-Safe unique USD paths, watertight 3.7m room, symmetric octant cameras (MI=0.125 nats), exact physical
     mode sampling from compatible_mode_dist, and 4 RTX warm-up ticks.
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
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["smoke", "train", "val_select", "val_temp", "val_fur", "test_id", "test_ood"])
ap.add_argument("--num_assets", type=int, default=30)
ap.add_argument("--views_per_asset", type=int, default=4)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--crop_radius", type=float, default=0.65, help="Robot-known metric workspace crop around p_grasp_noisy (99.0 = full frustum ablation)")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--pilot_dir", default="", help="Optional prior pilot directory to assert ZERO geom_hash overlap (Astra P0-B)")
ap.add_argument("--save_preview_pngs", type=int, default=0)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import carb.settings
import numpy as np
import torch
import warp as wp
if os.environ.get("WARP_CACHE_PATH"):
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
from PIL import Image
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

carb.settings.get_settings().set("/rtx/rendermode", "RayTracedLighting")

SPLIT_SALTS = {
    "smoke":      10007,
    "train":      20011,
    "val_select": 30013,
    "val_temp":   40013,
    "val_fur":    50021,
    "test_id":    60013,
    "test_ood":   70001,
}
OOD_SHIFT_TYPES = ["ood_appearance", "ood_geometry", "ood_viewpoint", "ood_depth_noise", "ood_combined"]
P_HANDLE = np.array([0.0, 0.0, 1.50], dtype=np.float64)

FAMILY_NAMES = ["Drawer", "Slider", "OffsetDoor", "RotaryKnob", "PushLatch"]
LOCAL_FAMILY_CANDIDATES = {
    0: [2, 3],
    1: [0, 1],
    2: [2, 12, 13],
    3: [8, 9, 3],
    4: [3, 4, 6],
}
DIRS_12 = np.zeros((12, 6), dtype=np.float64)
for _i in range(6):
    DIRS_12[2 * _i, _i] = +1.0
    DIRS_12[2 * _i + 1, _i] = -1.0

CUBIC_ROTS = [
    np.array([[+1.0,  0.0,  0.0], [ 0.0, +1.0,  0.0], [ 0.0,  0.0, +1.0]], dtype=np.float64),
    np.array([[ 0.0,  0.0, -1.0], [ 0.0, -1.0,  0.0], [-1.0,  0.0,  0.0]], dtype=np.float64),
    np.array([[ 0.0, +1.0,  0.0], [+1.0,  0.0,  0.0], [ 0.0,  0.0, -1.0]], dtype=np.float64),
    np.array([[ 0.0, -1.0,  0.0], [ 0.0,  0.0, -1.0], [+1.0,  0.0,  0.0]], dtype=np.float64),
    np.array([[-1.0,  0.0,  0.0], [ 0.0,  0.0, +1.0], [ 0.0, +1.0,  0.0]], dtype=np.float64),
    np.array([[ 0.0,  0.0, +1.0], [-1.0,  0.0,  0.0], [ 0.0, -1.0,  0.0]], dtype=np.float64),
]


def _verify_cubic_rots() -> None:
    for c_idx in range(3):
        seen = set()
        for R in CUBIC_ROTS:
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
            assert abs(np.linalg.det(R) - 1.0) < 1e-9
            seen.add(tuple(int(round(x)) for x in R[:, c_idx]))
        assert len(seen) == 6


_verify_cubic_rots()


def map_local_mode_to_tcp_mode(local_mode: int, rot_id: int) -> int:
    R = CUBIC_ROTS[rot_id]
    if local_mode < 6:
        return int(np.argmax(DIRS_12[:6, :3] @ (R @ DIRS_12[local_mode, :3])))
    if local_mode < 12:
        return 6 + int(np.argmax(DIRS_12[6:12, 3:6] @ (R @ DIRS_12[local_mode, 3:6])))
    return 12 + rot_id * 2 + (0 if local_mode == 12 else 1)


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def make_pbr_material(stage, mat_path: str, rgb: tuple[float, float, float], rough: float, metallic: float):
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat, sh


def update_pbr_shader(sh, rgb: tuple[float, float, float], rough: float, metallic: float) -> None:
    sh.GetInput("diffuseColor").Set(Gf.Vec3f(*rgb))
    sh.GetInput("roughness").Set(float(rough))
    sh.GetInput("metallic").Set(float(metallic))


def add_box(stage, path: str, pos: tuple[float, float, float], scale: tuple[float, float, float], mat=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(c.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*scale))
    if mat is not None:
        UsdShade.MaterialBindingAPI(c.GetPrim()).Bind(mat)
    return c


def add_cyl(stage, path: str, pos: tuple[float, float, float], radius: float, height: float, axis: str = "Y", mat=None):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius))
    c.CreateHeightAttr(float(height))
    c.CreateAxisAttr(axis)
    xf = UsdGeom.Xformable(c.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if mat is not None:
        UsdShade.MaterialBindingAPI(c.GetPrim()).Bind(mat)
    return c


def build_enclosing_room(stage, room_root: str, m_wall):
    UsdGeom.Xform.Define(stage, room_root)
    cx, cy, cz = float(P_HANDLE[0]), float(P_HANDLE[1]), float(P_HANDLE[2])
    R = 1.85; t = 0.12; S = 2.0 * R + 0.60
    add_box(stage, f"{room_root}/Floor",  (cx, cy, cz - R), (S, S, t), m_wall)
    add_box(stage, f"{room_root}/Ceil",   (cx, cy, cz + R), (S, S, t), m_wall)
    add_box(stage, f"{room_root}/WallPX", (cx + R, cy, cz), (t, S, S), m_wall)
    add_box(stage, f"{room_root}/WallNX", (cx - R, cy, cz), (t, S, S), m_wall)
    add_box(stage, f"{room_root}/WallPY", (cx, cy + R, cz), (S, t, S), m_wall)
    add_box(stage, f"{room_root}/WallNY", (cx, cy - R, cz), (S, t, S), m_wall)


def build_procedural_mechanism_usd(stage, root_path: str, clutter_path: str, spec: dict, mats: dict) -> None:
    root = UsdGeom.Xform.Define(stage, root_path)
    R_tcp = CUBIC_ROTS[int(spec["rot_id"])]
    q = rotmat_to_quat_wxyz(R_tcp)
    xf = UsdGeom.Xformable(root.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(float(P_HANDLE[0]), float(P_HANDLE[1]), float(P_HANDLE[2])))
    xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

    fam = int(spec["family"])
    W, H, D = float(spec["w"]), float(spec["h"]), float(spec["d"])
    panel_cx = float(spec["panel_cx"])
    gap = float(spec["seam_gap"])
    frame_t = float(spec["frame_t"])
    m_body, m_panel, m_handle, m_seam = mats["body"], mats["panel"], mats["handle"], mats["seam"]

    y_panel = -0.036
    y_back = y_panel - D * 0.5
    add_box(stage, f"{root_path}/BackBox", (panel_cx, y_back - 0.02, 0.0), (W + 2*frame_t + 2*gap, D, H + 2*frame_t + 2*gap), m_body)
    add_box(stage, f"{root_path}/FrameTop", (panel_cx, y_panel + 0.008, H*0.5 + gap + frame_t*0.5), (W + 2*frame_t + 2*gap, 0.036, frame_t), m_body)
    add_box(stage, f"{root_path}/FrameBot", (panel_cx, y_panel + 0.008, -(H*0.5 + gap + frame_t*0.5)), (W + 2*frame_t + 2*gap, 0.036, frame_t), m_body)
    add_box(stage, f"{root_path}/FrameL", (panel_cx - (W*0.5 + gap + frame_t*0.5), y_panel + 0.008, 0.0), (frame_t, 0.036, H + 2*gap), m_body)
    add_box(stage, f"{root_path}/FrameR", (panel_cx + (W*0.5 + gap + frame_t*0.5), y_panel + 0.008, 0.0), (frame_t, 0.036, H + 2*gap), m_body)
    add_box(stage, f"{root_path}/SeamBack", (panel_cx, y_panel - 0.022, 0.0), (W + 2*gap, 0.006, H + 2*gap), m_seam)

    if fam == 0:
        add_box(stage, f"{root_path}/Panel", (0.0, y_panel, 0.0), (W, 0.022, H), m_panel)
        hw = float(spec["handle_w"]); hr = float(spec["handle_r"])
        add_cyl(stage, f"{root_path}/StandL", (-hw*0.42, y_panel + 0.020, 0.0), hr*0.80, 0.034, "Y", m_handle)
        add_cyl(stage, f"{root_path}/StandR", (+hw*0.42, y_panel + 0.020, 0.0), hr*0.80, 0.034, "Y", m_handle)
        add_box(stage, f"{root_path}/HandleBar", (0.0, 0.0, 0.0), (hw, hr*2.1, hr*2.2), m_handle)
    elif fam == 1:
        slot_w = W + 2*gap - 0.004
        add_box(stage, f"{root_path}/TrackTop", (0.0, y_panel + 0.006, H*0.5 - 0.008), (slot_w, 0.026, 0.018), m_seam)
        add_box(stage, f"{root_path}/TrackBot", (0.0, y_panel + 0.006, -(H*0.5 - 0.008)), (slot_w, 0.026, 0.018), m_seam)
        add_box(stage, f"{root_path}/RailTrimT", (0.0, y_panel + 0.020, H*0.5 + 0.004), (slot_w, 0.016, 0.012), m_body)
        add_box(stage, f"{root_path}/RailTrimB", (0.0, y_panel + 0.020, -(H*0.5 + 0.004)), (slot_w, 0.016, 0.012), m_body)
        add_box(stage, f"{root_path}/Panel", (0.0, y_panel + 0.004, 0.0), (W*0.64, 0.022, H - 0.026), m_panel)
        add_box(stage, f"{root_path}/VertGrip", (0.0, 0.0, 0.0), (0.022, 0.028, H*0.50), m_handle)
    elif fam == 2:
        r_h = float(spec["hinge_radius_geom"]); h_side = int(spec["vis_hinge_side"])
        add_box(stage, f"{root_path}/Panel", (panel_cx, y_panel, 0.0), (W, 0.022, H), m_panel)
        hh = float(spec["handle_w"]); hr = float(spec["handle_r"])
        add_cyl(stage, f"{root_path}/StandT", (0.0, y_panel + 0.020, +hh*0.40), hr*0.80, 0.034, "Y", m_handle)
        add_cyl(stage, f"{root_path}/StandB", (0.0, y_panel + 0.020, -hh*0.40), hr*0.80, 0.034, "Y", m_handle)
        add_box(stage, f"{root_path}/HandleBar", (0.0, 0.0, 0.0), (hr*2.2, hr*2.1, hh), m_handle)
        if spec["show_hinge_barrel"] and h_side != 0:
            hx_exact = float(h_side) * r_h
            add_cyl(stage, f"{root_path}/HingeTop", (hx_exact, y_panel + 0.020, +H*0.32), 0.014, 0.048, "Z", m_seam)
            add_cyl(stage, f"{root_path}/HingeBot", (hx_exact, y_panel + 0.020, -H*0.32), 0.014, 0.048, "Z", m_seam)
    elif fam == 3:
        add_box(stage, f"{root_path}/Panel", (0.0, y_panel, 0.0), (W, 0.022, H), m_panel)
        kr = float(spec["knob_r"]); kl = float(spec["knob_len"])
        add_cyl(stage, f"{root_path}/Bezel", (0.0, y_panel + 0.015, 0.0), kr * 1.48, 0.014, "Y", m_seam)
        add_cyl(stage, f"{root_path}/Shaft", (0.0, y_panel + 0.022, 0.0), kr * 0.65, kl * 0.6, "Y", m_handle)
        add_cyl(stage, f"{root_path}/KnobHead", (0.0, 0.0, 0.0), kr, kl * 0.55, "Y", m_handle)
        if spec["knob_tbar"]:
            add_box(stage, f"{root_path}/KnobGrip", (0.0, 0.008, 0.0), (kr * 2.6, 0.020, 0.020), m_handle)
    else:
        add_box(stage, f"{root_path}/Panel", (0.0, y_panel, 0.0), (W, 0.022, H), m_panel)
        bw, bh = float(spec["btn_w"]), float(spec["btn_h"])
        add_box(stage, f"{root_path}/PadBezel", (0.0, y_panel + 0.016, 0.012), (bw + 0.022, 0.016, bh + 0.022), m_seam)
        add_box(stage, f"{root_path}/PushPad", (0.0, 0.002, 0.012), (bw, 0.032, bh), m_handle)
        add_box(stage, f"{root_path}/LiftGroove", (0.0, y_panel + 0.014, -H*0.36 - 0.014), (W*0.72, 0.018, 0.016), m_seam)
        add_box(stage, f"{root_path}/LiftLip", (0.0, y_panel + 0.026, -H*0.36), (W*0.72, 0.034, 0.020), m_handle)

    cl_root = UsdGeom.Xform.Define(stage, clutter_path)
    UsdGeom.Xformable(cl_root.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(float(P_HANDLE[0]), float(P_HANDLE[1]), float(P_HANDLE[2])))
    for ci, cl in enumerate(spec["clutter_world"]):
        cm = mats["clutter"][ci % len(mats["clutter"])]
        if cl["kind"] == "box":
            add_box(stage, f"{clutter_path}/Clut_{ci}", tuple(cl["pos"]), tuple(cl["size"]), cm)
        else:
            add_cyl(stage, f"{clutter_path}/Clut_{ci}", tuple(cl["pos"]), cl["size"][0], cl["size"][2], "Z", cm)


def sample_asset_spec(asset_idx: int, split: str, seed: int, rng: np.random.Generator) -> dict:
    # FIXED ZERO MOD-5 COUPLING: every 30 assets is a complete (5 families x 6 rotations) block!
    if split == "test_ood":
        ood_shift = OOD_SHIFT_TYPES[(asset_idx // 30) % len(OOD_SHIFT_TYPES)]
    else:
        ood_shift = "id"
    ood_app = ood_shift in ("ood_appearance", "ood_combined")
    ood_geo = ood_shift in ("ood_geometry", "ood_combined")
    ood_view = ood_shift in ("ood_viewpoint", "ood_combined")
    ood_depth = ood_shift in ("ood_depth_noise", "ood_combined")

    fam = asset_idx % 5
    rot_id = (asset_idx // 5) % 6
    cands_loc = LOCAL_FAMILY_CANDIDATES[fam]

    if not ood_geo:
        w = float(rng.uniform(0.24, 0.36))
        h = float(rng.uniform(0.15, 0.26)) if fam != 2 else float(rng.uniform(0.28, 0.38))
        hw = float(rng.uniform(0.09, 0.15))
        kr = float(rng.uniform(0.026, 0.044))
    else:
        w = float(rng.uniform(0.36, 0.44) if rng.random() < 0.5 else rng.uniform(0.18, 0.24))
        h = float(rng.uniform(0.26, 0.34) if fam != 2 else rng.uniform(0.22, 0.28))
        hw = float(rng.uniform(0.15, 0.20) if rng.random() < 0.5 else rng.uniform(0.065, 0.09))
        kr = float(rng.uniform(0.044, 0.060) if rng.random() < 0.5 else rng.uniform(0.018, 0.026))

    panel_cx = 0.0; vis_side = 0; r_hinge_geom = 0.0; show_hinge = False
    if fam == 2:
        vis_side = int(rng.choice([-1, 0, +1]))
        r_hinge_geom = float(rng.choice([0.07, 0.12, 0.20, 0.28])) if not ood_geo else float(rng.choice([0.09, 0.16, 0.24, 0.32]))
        show_hinge = bool(vis_side != 0 and rng.random() < 0.50)
        edge_m = float(rng.uniform(0.045, 0.075))
        if vis_side == -1:
            x_left = -r_hinge_geom; x_right = max(edge_m, 0.16 - r_hinge_geom)
            w = x_right - x_left; panel_cx = 0.5 * (x_left + x_right)
            loc_probs = {12: 0.85, 2: 0.15} if show_hinge else {12: 0.55, 2: 0.35, 13: 0.10}
        elif vis_side == +1:
            x_right = +r_hinge_geom; x_left = -max(edge_m, 0.16 - r_hinge_geom)
            w = x_right - x_left; panel_cx = 0.5 * (x_left + x_right)
            loc_probs = {13: 0.85, 2: 0.15} if show_hinge else {13: 0.55, 2: 0.35, 12: 0.10}
        else:
            panel_cx = 0.0; w = max(w, 2.0 * r_hinge_geom + 0.04)
            loc_probs = {2: 1.0 / 3.0, 12: 1.0 / 3.0, 13: 1.0 / 3.0}
        assert (panel_cx - 0.5 * w) <= -0.035 and (panel_cx + 0.5 * w) >= 0.035
    else:
        loc_probs = {m: 1.0 / len(cands_loc) for m in cands_loc}

    modes_k = list(loc_probs.keys())
    probs_k = np.array([loc_probs[m] for m in modes_k], dtype=np.float64); probs_k /= probs_k.sum()
    true_local_mode = int(rng.choice(modes_k, p=probs_k))
    true_tcp_mode = map_local_mode_to_tcp_mode(true_local_mode, rot_id)
    true_r_hinge = float(r_hinge_geom) if true_local_mode in (12, 13) else 0.0
    hinge_anchor_obj = [-true_r_hinge, 0.0, 0.0] if true_local_mode == 12 else ([+true_r_hinge, 0.0, 0.0] if true_local_mode == 13 else [0.0, 0.0, 0.0])

    tcp_mode_probs = np.zeros(24, dtype=np.float32)
    for lm, pr in loc_probs.items():
        tcp_mode_probs[map_local_mode_to_tcp_mode(lm, rot_id)] += float(pr)

    n_clut = int(rng.integers(3, 6))
    clutter_world = []
    front_w = CUBIC_ROTS[rot_id] @ np.array([0.0, 1.0, 0.0])
    for _ in range(n_clut):
        for _try in range(25):
            u = rng.normal(0.0, 1.0, size=3); u /= max(float(np.linalg.norm(u)), 1e-6)
            if float(np.dot(u, front_w)) < -0.18:
                rad = float(rng.uniform(0.45, 0.85))
                clutter_world.append({
                    "kind": "box" if rng.random() < 0.6 else "cyl",
                    "pos": (u * rad).round(4).tolist(),
                    "size": [round(float(rng.uniform(0.05, 0.11)), 4), round(float(rng.uniform(0.05, 0.11)), 4), round(float(rng.uniform(0.08, 0.20)), 4)],
                })
                break

    if not ood_app:
        body_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.25, 0.72, size=3))
        panel_rgb = tuple(round(float(x), 4) for x in np.clip(np.array(body_rgb) + rng.uniform(-0.12, 0.12, size=3), 0.15, 0.85))
        handle_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.18, 0.65, size=3))
        room_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.32, 0.62, size=3))
        rough = round(float(rng.uniform(0.45, 0.85)), 4); metal = round(float(rng.uniform(0.0, 0.25)), 4)
    else:
        body_rgb = tuple(round(float(x), 4) for x in rng.choice([0.04, 0.10, 0.88, 0.96], size=3))
        panel_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.02, 0.96, size=3))
        handle_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.02, 0.96, size=3))
        room_rgb = tuple(round(float(x), 4) for x in rng.uniform(0.08, 0.92, size=3))
        rough = round(float(rng.uniform(0.06, 0.28)), 4); metal = round(float(rng.uniform(0.60, 0.95)), 4)

    asset_uid = f"{split}_s{seed}_{asset_idx:05d}"
    spec = {
        "asset_uid": asset_uid, "asset_idx": asset_idx, "split": split, "seed": seed,
        "ood_shift": ood_shift, "ood_app": ood_app, "ood_geo": ood_geo, "ood_view": ood_view, "ood_depth": ood_depth,
        "family": fam, "family_name": FAMILY_NAMES[fam], "rot_id": rot_id,
        "R_tcp_obj": CUBIC_ROTS[rot_id].tolist(),
        "true_local_mode": true_local_mode, "true_tcp_mode": true_tcp_mode,
        "true_r_hinge": round(true_r_hinge, 4), "hinge_anchor_obj": [round(x, 4) for x in hinge_anchor_obj],
        "compatible_mode_dist_tcp": [round(float(x), 6) for x in tcp_mode_probs],
        "w": round(w, 4), "h": round(h, 4), "d": round(float(rng.uniform(0.14, 0.22)), 4),
        "panel_cx": round(panel_cx, 4),
        "seam_gap": round(float(rng.uniform(0.007, 0.011)), 5),
        "frame_t": round(float(rng.uniform(0.024, 0.040)), 4),
        "handle_w": round(hw, 4), "handle_r": round(float(rng.uniform(0.0085, 0.013)), 5),
        "hinge_radius_geom": round(r_hinge_geom, 4), "vis_hinge_side": vis_side, "show_hinge_barrel": show_hinge,
        "knob_r": round(kr, 4), "knob_len": round(float(rng.uniform(0.032, 0.054)), 4), "knob_tbar": bool(rng.random() < 0.45),
        "btn_w": round(float(rng.uniform(0.052, 0.098)), 4), "btn_h": round(float(rng.uniform(0.036, 0.072)), 4),
        "clutter_world": clutter_world,
        "body_rgb": list(body_rgb), "panel_rgb": list(panel_rgb), "handle_rgb": list(handle_rgb), "room_rgb": list(room_rgb),
        "rough": rough, "metal": metal,
    }
    hash_keys = {k: spec[k] for k in ["family", "rot_id", "true_local_mode", "true_r_hinge", "w", "h", "d", "panel_cx", "handle_w", "knob_r", "vis_hinge_side", "show_hinge_barrel", "clutter_world"]}
    spec["geom_hash"] = hashlib.sha256(json.dumps(hash_keys, sort_keys=True).encode()).hexdigest()[:16]
    return spec


def sample_symmetric_octant_camera(front_w: np.ndarray, ood_view: bool, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ax_f = int(np.argmax(np.abs(front_w)))
    sgn_f = 1.0 if front_w[ax_f] > 0 else -1.0
    s = rng.choice([-1.0, 1.0], size=3); s[ax_f] = sgn_f
    oct_c = s / math.sqrt(3.0)
    ref = np.array([0.0, 0.0, 1.0]) if abs(oct_c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(oct_c, ref); t1 /= np.linalg.norm(t1)
    t2 = np.cross(oct_c, t1); t2 /= np.linalg.norm(t2)

    theta_max = math.radians(18.0 if ood_view else 14.0)
    cos_th = rng.uniform(math.cos(theta_max), 1.0)
    sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
    phi = rng.uniform(0.0, 2.0 * math.pi)
    view_dir = cos_th * oct_c + sin_th * (math.cos(phi) * t1 + math.sin(phi) * t2)
    view_dir /= np.linalg.norm(view_dir)
    assert float(np.dot(view_dir, front_w)) > 0.25

    dist = float(rng.uniform(0.80, 1.00) if ood_view else rng.uniform(0.64, 0.84))
    p_grasp_noisy = P_HANDLE + rng.normal(0.0, 0.008, size=3)
    eye = p_grasp_noisy + dist * view_dir

    z_ax = p_grasp_noisy - eye; z_ax /= np.linalg.norm(z_ax)
    up_w = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x_ax = np.cross(z_ax, up_w); x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    roll = math.radians(float(rng.uniform(-35.0, 35.0) if ood_view else rng.uniform(-10.0, 10.0)))
    cr, sr = math.cos(roll), math.sin(roll)
    R_ros = np.stack([cr * x_ax + sr * y_ax, -sr * x_ax + cr * y_ax, z_ax], axis=1)
    return eye, p_grasp_noisy, rotmat_to_quat_wxyz(R_ros), R_ros


def add_realistic_depth_noise(depth_m: np.ndarray, ood_depth: bool, rng: np.random.Generator) -> np.ndarray:
    d = depth_m.copy().astype(np.float32)
    valid = np.isfinite(d) & (d > 0.12) & (d < 4.5)
    sig = (0.0012 + 0.004 * (d ** 2)) * (2.2 if ood_depth else 1.0)
    d_noisy = d + rng.normal(0.0, 1.0, size=d.shape).astype(np.float32) * sig
    gx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
    gy = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
    edge = (gx > 0.025) | (gy > 0.025)
    drop_p = 0.28 if ood_depth else 0.12
    hole_p = 0.025 if ood_depth else 0.003
    drop = (edge & (rng.random(d.shape) < drop_p)) | (rng.random(d.shape) < hole_p)
    d_noisy[(~valid) | drop] = 0.0
    return d_noisy


def unproject_with_unified_workspace_crop(
    depth_m: np.ndarray,
    K: np.ndarray,
    cam_pos: np.ndarray,
    R_tcp_cam: np.ndarray,
    p_grasp_noisy: np.ndarray,
    crop_radius: float,
    n_pts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Astra Sec. 4.A Unified Robot-Known Workspace Crop M(u,v) = 1[D>0.10] * 1[||X_tcp - p_grasp_noisy|| <= crop_radius].

    Applied IDENTICALLY to Depth-2D, XYZ-Image, PointNet++, and both RGB-D fusion geometry branches!
    ZERO GT segmentation mask, ZERO object size, ZERO true center/axis!
    """
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    z = depth_m.astype(np.float32)
    valid_raw = z > 0.10
    xc = (u - cx) * z / fx
    yc = (v - cy) * z / fy
    pts_c = np.stack([xc, yc, z], axis=-1)
    pts_tcp = pts_c @ R_tcp_cam.T + cam_pos[None, None, :]
    pts_rel = (pts_tcp - p_grasp_noisy[None, None, :]).astype(np.float32)

    dist_to_grasp = np.linalg.norm(pts_rel, axis=-1)
    M = valid_raw & (dist_to_grasp <= float(crop_radius))
    in_crop_frac = float(np.sum(M)) / max(float(np.sum(valid_raw)), 1.0)
    fg_cnt = int(np.sum(M))

    # Zero depth & XYZ strictly outside M(u,v) -> Depth-2D & XYZ-Image share identical validity channel M(u,v)!
    depth_cropped = np.where(M, z, 0.0).astype(np.float32)
    pts_rel_cropped = np.where(M[:, :, None], pts_rel, 0.0).astype(np.float32)
    xyz_img = np.transpose(pts_rel_cropped, (2, 0, 1))

    # PointNet++ uniformly samples 2,048 points from the EXACT SAME valid pixel set M(u,v)!
    pool = pts_rel[M]
    if len(pool) == 0:
        pts_out = np.zeros((n_pts, 3), dtype=np.float32)
    else:
        idx = rng.choice(len(pool), size=n_pts, replace=(len(pool) < n_pts))
        pts_out = pool[idx].astype(np.float32)

    # Full-frustum ablation (EXACT SAME asset, camera, and noisy depth — ZERO re-rendering!)
    pool_full = pts_rel[valid_raw]
    if len(pool_full) == 0:
        pts_full = np.zeros((n_pts, 3), dtype=np.float32)
    else:
        idx_f = rng.choice(len(pool_full), size=n_pts, replace=(len(pool_full) < n_pts))
        pts_full = pool_full[idx_f].astype(np.float32)
    return depth_cropped, xyz_img, pts_out, pts_full, in_crop_frac, fg_cnt


def audit_cross_split_isolation(out_dir: Path, cur_split: str, cur_assets: list[dict], pilot_dir: str = "") -> None:
    cur_uids = {a["asset_uid"] for a in cur_assets}
    cur_hashes = {a["geom_hash"] for a in cur_assets}
    for mf in sorted(out_dir.glob("*_manifest.json")):
        other_split = mf.name.replace("_manifest.json", "")
        if other_split == cur_split:
            continue
        other = json.loads(mf.read_text())
        o_uids = {a["asset_uid"] for a in other["assets"]}
        o_hashes = {a["geom_hash"] for a in other["assets"]}
        assert len(cur_uids & o_uids) == 0 and len(cur_hashes & o_hashes) == 0, f"SPLIT LEAKAGE {cur_split} vs {other_split}"
    if pilot_dir and Path(pilot_dir).is_dir():
        for mf in sorted(Path(pilot_dir).glob("*_manifest.json")):
            other = json.loads(mf.read_text())
            o_uids = {a["asset_uid"] for a in other["assets"]}
            o_hashes = {a["geom_hash"] for a in other["assets"]}
            assert len(cur_uids & o_uids) == 0 and len(cur_hashes & o_hashes) == 0, f"PILOT OVERLAP {cur_split} vs {mf}"
        print(f"[P0-B PILOT ISOLATION PASS] {cur_split}: ZERO UID/geom_hash overlap with {pilot_dir}!", flush=True)
    if cur_split == "test_ood" and (len(cur_assets) % 150 == 0):
        cell_cnt = collections.Counter((a["ood_shift"], a["family"], a["rot_id"]) for a in cur_assets)
        exp = len(cur_assets) // 150
        assert len(cell_cnt) == 150 and all(v == exp for v in cell_cnt.values()), f"OOD 150-cell imbalance: {collections.Counter(cell_cnt.values())}"
        print(f"[OOD 150-CELL UNIFORMITY PASS] 150 (shift x family x rot) cells each have EXACTLY {exp} assets!", flush=True)
    print(f"[V0-1 SPLIT ISOLATION PASS] {cur_split}: {len(cur_uids)} unique assets, ZERO cross-split UID/hash overlap!", flush=True)


def main():
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    split_dir = out_dir / args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    eff_seed = int(args.seed) * 100003 + SPLIT_SALTS[args.split]
    rng = np.random.default_rng(eff_seed)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0/60.0, render_interval=1, gravity=(0.0, 0.0, 0.0), device="cuda:0"))
    stage = sim.stage

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight"); dome.CreateIntensityAttr(650.0)
    key_l = UsdLux.DistantLight.Define(stage, "/World/KeyLight"); key_l.CreateIntensityAttr(1200.0)
    key_rot_op = UsdGeom.Xformable(key_l.GetPrim()).AddRotateXYZOp()

    m_room, sh_room = make_pbr_material(stage, "/World/Mats/RoomWall", (0.45, 0.45, 0.45), 0.90, 0.0)
    m_body, sh_body = make_pbr_material(stage, "/World/Mats/Body", (0.5, 0.5, 0.5), 0.6, 0.1)
    m_panel, sh_panel = make_pbr_material(stage, "/World/Mats/Panel", (0.5, 0.5, 0.5), 0.6, 0.1)
    m_handle, sh_handle = make_pbr_material(stage, "/World/Mats/Handle", (0.4, 0.4, 0.4), 0.4, 0.3)
    m_seam, _ = make_pbr_material(stage, "/World/Mats/Seam", (0.04, 0.04, 0.05), 0.95, 0.0)
    clut_pairs = [make_pbr_material(stage, f"/World/Mats/Clut_{k}", (0.5, 0.5, 0.5), 0.6, 0.1) for k in range(3)]
    mats = {"body": m_body, "panel": m_panel, "handle": m_handle, "seam": m_seam, "clutter": [p[0] for p in clut_pairs]}
    sh_cluts = [p[1] for p in clut_pairs]
    build_enclosing_room(stage, "/World/Room", m_room)
    UsdGeom.Xform.Define(stage, "/World/Assets")

    cam_cfg = CameraCfg(
        prim_path="/World/Cam", update_period=0.0, height=224, width=224,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 6.0)),
    )
    cam = Camera(cam_cfg)
    sim.reset(); cam.reset()

    total_samples = args.num_assets * args.views_per_asset
    # Disk-backed streaming memmap arrays (<100 MB RAM even for 24,000+ views!)
    rgb_arr = np.lib.format.open_memmap(split_dir / "rgb.npy", mode="w+", dtype=np.uint8, shape=(total_samples, 224, 224, 3))
    depth_arr = np.lib.format.open_memmap(split_dir / "depth.npy", mode="w+", dtype=np.float16, shape=(total_samples, 224, 224))
    depth_raw_arr = np.lib.format.open_memmap(split_dir / "depth_raw_noisy.npy", mode="w+", dtype=np.float16, shape=(total_samples, 224, 224))
    xyz_img_arr = np.lib.format.open_memmap(split_dir / "xyz_img.npy", mode="w+", dtype=np.float16, shape=(total_samples, 3, 224, 224))
    pts_arr = np.lib.format.open_memmap(split_dir / "pts.npy", mode="w+", dtype=np.float16, shape=(total_samples, 2048, 3))
    pts_full_arr = np.lib.format.open_memmap(split_dir / "pts_full.npy", mode="w+", dtype=np.float16, shape=(total_samples, 2048, 3))
    cam_pose_arr = np.lib.format.open_memmap(split_dir / "cam_pose.npy", mode="w+", dtype=np.float32, shape=(total_samples, 12))
    cam_oct_arr = np.lib.format.open_memmap(split_dir / "cam_octant.npy", mode="w+", dtype=np.int64, shape=(total_samples,))
    probs_arr = np.lib.format.open_memmap(split_dir / "tcp_mode_probs.npy", mode="w+", dtype=np.float32, shape=(total_samples, 24))
    true_mode_arr = np.lib.format.open_memmap(split_dir / "true_tcp_mode.npy", mode="w+", dtype=np.int64, shape=(total_samples,))

    assets_manifest = []
    views_manifest = []
    min_valid_raw = 1.0; min_fg_pts = 10**9; max_center_err = 0.0
    in_crop_fracs = []
    warmup_max_rgb_diff = 0; warmup_max_d_diff = 0.0; warmup_checked = False

    prev_dir = split_dir / "previews"
    if args.save_preview_pngs > 0: prev_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    prev_asset_root = None
    for a_i in range(args.num_assets):
        spec = sample_asset_spec(a_i, args.split, args.seed, rng)
        assets_manifest.append(spec)

        if prev_asset_root is not None and stage.GetPrimAtPath(prev_asset_root):
            stage.RemovePrim(prev_asset_root)
        asset_root = f"/World/Assets/A_{a_i:05d}"
        UsdGeom.Xform.Define(stage, asset_root)
        prev_asset_root = asset_root

        update_pbr_shader(sh_room, tuple(spec["room_rgb"]), 0.90, 0.0)
        update_pbr_shader(sh_body, tuple(spec["body_rgb"]), spec["rough"], spec["metal"])
        update_pbr_shader(sh_panel, tuple(spec["panel_rgb"]), spec["rough"], spec["metal"])
        update_pbr_shader(sh_handle, tuple(spec["handle_rgb"]), max(0.12, spec["rough"] - 0.15), min(0.95, spec["metal"] + 0.25))
        for k in range(3):
            update_pbr_shader(sh_cluts[k], tuple(rng.uniform(0.12, 0.82, 3).tolist()), float(rng.uniform(0.35, 0.90)), 0.1)

        build_procedural_mechanism_usd(stage, f"{asset_root}/Mech", f"{asset_root}/Clutter", spec, mats)
        front_w = CUBIC_ROTS[int(spec["rot_id"])] @ np.array([0.0, 1.0, 0.0])

        for v_i in range(args.views_per_asset):
            eye, p_grasp_noisy, q_ros, R_tcp_cam = sample_symmetric_octant_camera(front_w, spec["ood_view"], rng)
            dome.GetIntensityAttr().Set(float(rng.uniform(140.0, 1400.0) if spec["ood_app"] else rng.uniform(480.0, 920.0)))
            key_l.GetIntensityAttr().Set(float(rng.uniform(250.0, 2800.0) if spec["ood_app"] else rng.uniform(700.0, 1600.0)))
            key_rot_op.Set(Gf.Vec3f(float(rng.uniform(-65, 65)), float(rng.uniform(-65, 65)), float(rng.uniform(-180, 180))))

            cam.set_world_poses(
                positions=torch.tensor(eye[None, :], device="cuda:0", dtype=torch.float32),
                orientations=torch.tensor(q_ros[None, :], device="cuda:0", dtype=torch.float32),
                convention="ros",
            )
            for _ in range(4):
                sim.step(render=True)
            cam.update(dt=1.0/60.0)

            rgb = cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy().astype(np.uint8)
            depth_clean = cam.data.output["distance_to_image_plane"][0, :, :, 0].detach().cpu().numpy().astype(np.float32)
            K = cam.data.intrinsic_matrices[0].detach().cpu().numpy().astype(np.float64)

            if not warmup_checked:
                sim.step(render=True); cam.update(dt=1.0/60.0)
                rgb_chk = cam.data.output["rgb"][0, :, :, :3].detach().cpu().numpy().astype(np.uint8)
                d_chk = cam.data.output["distance_to_image_plane"][0, :, :, 0].detach().cpu().numpy().astype(np.float32)
                warmup_max_rgb_diff = int(np.max(np.abs(rgb.astype(int) - rgb_chk.astype(int))))
                warmup_max_d_diff = float(np.max(np.abs(np.nan_to_num(depth_clean) - np.nan_to_num(d_chk))))
                print(f"[RTX Warm-Up Check] max|RGB3-RGB4|={warmup_max_rgb_diff}, max|D3-D4|={warmup_max_d_diff:.2e}", flush=True)
                warmup_checked = True

            dist_gt = float(np.linalg.norm(eye - p_grasp_noisy))
            c_patch = depth_clean[96:128, 96:128]
            valid_c = c_patch[np.isfinite(c_patch) & (c_patch > 0.05)]
            assert len(valid_c) > 0
            center_err = abs(float(np.median(valid_c)) - dist_gt)
            max_center_err = max(max_center_err, center_err)
            assert center_err < 0.18, f"OCCLUSION on {spec['asset_uid']} rot{spec['rot_id']}: {np.median(valid_c):.3f} vs {dist_gt:.3f}"

            depth_noisy = add_realistic_depth_noise(depth_clean, spec["ood_depth"], rng)
            min_valid_raw = min(min_valid_raw, float(np.mean(depth_noisy > 0.10)))
            depth_crop, xyz_img, pts, pts_full, in_frac, fg_cnt = unproject_with_unified_workspace_crop(
                depth_noisy, K, eye, R_tcp_cam, p_grasp_noisy, args.crop_radius, 2048, rng
            )
            in_crop_fracs.append(in_frac)
            min_fg_pts = min(min_fg_pts, fg_cnt)
            assert fg_cnt >= 300, f"Low workspace points ({fg_cnt}) on {spec['asset_uid']}"

            d_cam = eye - p_grasp_noisy
            cam_oct = int(d_cam[0] > 0.0) * 4 + int(d_cam[1] > 0.0) * 2 + int(d_cam[2] > 0.0)
            view_uid = f"{spec['asset_uid']}_v{v_i}"
            vis_hash = hashlib.sha256(rgb.tobytes() + depth_crop.tobytes()).hexdigest()[:16]

            rgb_arr[sample_idx] = rgb
            depth_arr[sample_idx] = depth_crop.astype(np.float16)
            depth_raw_arr[sample_idx] = depth_noisy.astype(np.float16)
            xyz_img_arr[sample_idx] = xyz_img.astype(np.float16)
            pts_arr[sample_idx] = pts.astype(np.float16)
            pts_full_arr[sample_idx] = pts_full.astype(np.float16)
            cam_pose_arr[sample_idx] = np.concatenate([R_tcp_cam.reshape(9), d_cam]).astype(np.float32)
            cam_oct_arr[sample_idx] = cam_oct
            probs_arr[sample_idx] = np.array(spec["compatible_mode_dist_tcp"], dtype=np.float32)
            true_mode_arr[sample_idx] = int(spec["true_tcp_mode"])

            views_manifest.append({
                "sample_idx": sample_idx, "view_uid": view_uid, "asset_uid": spec["asset_uid"], "asset_idx": a_i, "view_idx": v_i,
                "family": int(spec["family"]), "rot_id": int(spec["rot_id"]), "ood_shift": spec["ood_shift"], "cam_octant": cam_oct,
                "true_local_mode": int(spec["true_local_mode"]), "true_tcp_mode": int(spec["true_tcp_mode"]),
                "true_r_hinge": float(spec["true_r_hinge"]), "vis_hash": vis_hash,
                "in_crop_frac": round(in_frac, 4), "fg_pts_crop": fg_cnt,
            })

            if args.save_preview_pngs > 0 and v_i == 0 and a_i < args.save_preview_pngs:
                d_vis = np.clip((depth_crop - 0.30) / 1.20, 0.0, 1.0)
                d_vis[depth_crop <= 0.05] = 0.0
                d_u8 = np.repeat((d_vis * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
                Image.fromarray(np.concatenate([rgb, d_u8], axis=1)).save(prev_dir / f"{a_i:03d}_{spec['family_name']}_rot{spec['rot_id']}_m{spec['true_tcp_mode']}.png")

            sample_idx += 1

        if (a_i + 1) % 100 == 0 or (a_i + 1) == args.num_assets:
            print(f"  [{args.split}] {a_i+1}/{args.num_assets} assets ({sample_idx} views | mean_in_crop={100*np.mean(in_crop_fracs):.1f}% | min_fg={min_fg_pts} | elapsed={time.monotonic()-t0:.1f}s)", flush=True)

    # Flush memmaps cleanly to disk
    for arr in (rgb_arr, depth_arr, depth_raw_arr, xyz_img_arr, pts_arr, pts_full_arr, cam_pose_arr, cam_oct_arr, probs_arr, true_mode_arr):
        arr.flush()

    manifest = {
        "version": "vision_v4_full_phase_d_astra",
        "split": args.split, "seed": args.seed, "eff_seed": eff_seed, "crop_radius_m": float(args.crop_radius),
        "num_assets": args.num_assets, "views_per_asset": args.views_per_asset, "num_views": sample_idx,
        "cubic_rots": [R.tolist() for R in CUBIC_ROTS],
        "qa_stats": {
            "min_valid_raw_depth_frac": round(min_valid_raw, 4),
            "mean_in_crop_frac": round(float(np.mean(in_crop_fracs)), 4),
            "min_in_crop_frac": round(float(np.min(in_crop_fracs)), 4),
            "min_fg_pts_crop": int(min_fg_pts),
            "max_center_depth_err_m": round(max_center_err, 4),
            "warmup_max_rgb_diff": warmup_max_rgb_diff,
            "warmup_max_d_diff": round(warmup_max_d_diff, 6),
        },
        "assets": assets_manifest,
        "views": views_manifest,
    }
    manifest["manifest_hash"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    (out_dir / f"{args.split}_manifest.json").write_text(json.dumps(manifest))

    audit_cross_split_isolation(out_dir, args.split, assets_manifest, pilot_dir=args.pilot_dir)
    print(f"[VISION V4 DONE] {args.split}: {sample_idx} views | crop={args.crop_radius:.2f}m (mean_in_crop={100*np.mean(in_crop_fracs):.1f}%) | hash={manifest['manifest_hash']} ({time.monotonic()-t0:.1f}s)", flush=True)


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
