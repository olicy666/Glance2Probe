"""Stage B1.1-Vision (v4 — Astra SAC Approved Full Phase-D Trainer, Symmetric Tuning & Leak-Free Late Fusion).

Implements ALL GPT-6.3 Astra (high) Fairness & Rigor Upgrades:
  1. Unified Nonlinear Visual-Pose Fusion Head across ALL visual models:
       Linear(dim, 512) -> LayerNorm(512) -> GELU -> Dropout(0.15) -> Linear(512, 24)
     Gives DINOv2 / RGB / Depth-2D / XYZ-Image full nonlinear visual-extrinsics interaction capacity!
  2. DINOv2 Pooling & Depth Options:
       --dino_blocks {2, 4}, --dino_pool {cls, cls_mean} (x_norm_clstoken + mean(x_norm_patchtokens))
  3. Differential Parameter-Group LRs & RGB Modality Dropout for Early RGB-D Fusion:
       enc_rgb.vit -> --dino_lr | enc_3d -> --pn2_lr / --resnet_lr | proj/pose/head -> --head_lr
       --rgb_mod_drop {0.0, 0.25} (per-sample RGB feature zeroing during training)
  4. Exact Same-Asset Diagnostic Modalities (1-seed or 3-seed):
       - pointnet2_full_frustum : loads pts_full.npy (exact full frustum, zero workspace crop!)
       - dinov2_rgb_masked      : depth-assisted RGB diagnostic (normalized RGB zeroed outside M(u,v), 3ch untouched!)
  5. Leak-Free Calibrated Late Fusion (--compute_late_fusion):
       q_late = lam * q_PN2 + (1 - lam) * q_DINO, lam in {0.0, 0.05, ..., 1.0} chosen STRICTLY on val_select
       using raw logits (zero val_temp leakage!), then scalar temperature calibrated on val_temp!
  6. FP32 PointNet++ FPS & Ball-Query precision + epoch-by-epoch val_select convergence curves.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

FAMILY_NAMES = ["Drawer", "Slider", "OffsetDoor", "RotaryKnob", "PushLatch"]
OOD_SHIFT_TYPES = ["ood_appearance", "ood_geometry", "ood_viewpoint", "ood_depth_noise", "ood_combined"]

MODEL_NEEDS = {
    "camera_only":            set(),
    "rgb_scratch":            {"rgb"},
    "dinov2_rgb":             {"rgb"},
    "dinov2_rgb_masked":      {"rgb", "depth"},
    "depth_2d":               {"depth"},
    "xyz_image":              {"depth", "xyz_img"},
    "pointnet2_xyz":          {"pts"},
    "pointnet2_full_frustum": {"pts_full"},
    "rgbd_fusion":            {"rgb", "pts"},
    "rgbd_xyz_fusion":        {"rgb", "depth", "xyz_img"},
}


class ModalitySelectiveDataset(Dataset):
    def __init__(self, split_dir: Path, needed_mods: set[str], augment: bool = False):
        self.needed = set(needed_mods)
        self.augment = augment
        self.cam_pose = np.load(split_dir / "cam_pose.npy")
        self.true_mode = np.load(split_dir / "true_tcp_mode.npy")
        self.bayes_probs = np.load(split_dir / "tcp_mode_probs.npy")
        self.rgb = np.load(split_dir / "rgb.npy", mmap_mode="r") if "rgb" in self.needed else None
        self.depth = np.load(split_dir / "depth.npy", mmap_mode="r") if "depth" in self.needed else None
        self.xyz_img = np.load(split_dir / "xyz_img.npy", mmap_mode="r") if "xyz_img" in self.needed else None
        self.pts = np.load(split_dir / "pts.npy", mmap_mode="r") if "pts" in self.needed else None
        self.pts_full = np.load(split_dir / "pts_full.npy", mmap_mode="r") if "pts_full" in self.needed else None

    def __len__(self) -> int:
        return len(self.true_mode)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "cam_pose": torch.from_numpy(self.cam_pose[idx].copy()),
            "label": torch.tensor(int(self.true_mode[idx]), dtype=torch.long),
            "bayes_target": torch.from_numpy(self.bayes_probs[idx].copy()),
        }
        valid_m = None
        if self.depth is not None:
            depth = torch.from_numpy(np.array(self.depth[idx], dtype=np.float32)).unsqueeze(0)
            valid_m = (depth > 0.05).float()  # Exact shared workspace mask M(u,v)!
            out["depth"] = torch.cat([torch.clamp(depth / 1.5, 0.0, 2.0), valid_m], dim=0)
            out["valid_m"] = valid_m
            if self.xyz_img is not None:
                xyz_img = torch.from_numpy(np.array(self.xyz_img[idx], dtype=np.float32))
                out["xyz_img"] = torch.cat([torch.clamp(xyz_img / 0.65, -2.0, 2.0), valid_m], dim=0)

        if self.rgb is not None:
            rgb = torch.from_numpy(np.array(self.rgb[idx], copy=True)).permute(2, 0, 1).float() / 255.0
            if self.augment:
                rgb = torch.clamp(rgb * (0.85 + 0.30 * torch.rand(1).item()) + (torch.rand(1).item() - 0.5) * 0.08, 0.0, 1.0)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            out["rgb"] = (rgb - mean) / std

        if self.pts is not None:
            pts = torch.from_numpy(np.array(self.pts[idx], dtype=np.float32))
            if self.augment:
                pts = pts + torch.randn_like(pts) * 0.002
            out["pts"] = pts

        if self.pts_full is not None:
            pts_f = torch.from_numpy(np.array(self.pts_full[idx], dtype=np.float32))
            if self.augment:
                pts_f = pts_f + torch.randn_like(pts_f) * 0.002
            out["pts_full"] = pts_f

        return out


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, npoint: int, deterministic: bool = False) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        xyz = xyz.float()
        B, N, _ = xyz.shape
        device = xyz.device
        centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
        distance = torch.full((B, N), 1e10, dtype=torch.float32, device=device)
        farthest = torch.argmin(torch.sum(xyz * xyz, dim=-1), dim=-1) if deterministic else torch.randint(0, N, (B,), dtype=torch.long, device=device)
        batch_idx = torch.arange(B, dtype=torch.long, device=device)
        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[batch_idx, farthest, :].view(B, 1, 3)
            dist = torch.sum((xyz - centroid) ** 2, dim=-1)
            distance = torch.minimum(distance, dist)
            farthest = torch.max(distance, dim=-1)[1]
        return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    B = points.shape[0]
    view_shape = list(idx.shape); view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape); repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=points.device).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, idx, :]


@torch.no_grad()
def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        xyz = xyz.float(); new_xyz = new_xyz.float()
        B, N, _ = xyz.shape
        sqrdists = torch.cdist(new_xyz, xyz, p=2.0).pow(2)
        dists_k, idx_k = torch.topk(sqrdists, k=min(nsample, N), dim=-1, largest=False)
        return torch.where(dists_k > (radius * radius), idx_k[:, :, 0:1].expand_as(idx_k), idx_k)


class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint: int, radius: float, nsample: int, in_ch: int, mlp_chs: list[int]):
        super().__init__()
        self.npoint = npoint; self.radius = radius; self.nsample = nsample
        layers = []; last_ch = in_ch + 3
        for out_ch in mlp_chs:
            layers.extend([nn.Conv2d(last_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)])
            last_ch = out_ch
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        fps_idx = farthest_point_sample(xyz, self.npoint, deterministic=(not self.training))
        new_xyz = index_points(xyz, fps_idx)
        grp_idx = query_ball_point(self.radius, self.nsample, xyz, new_xyz)
        grp_xyz = index_points(xyz, grp_idx) - new_xyz.unsqueeze(2)
        new_feat = torch.cat([grp_xyz, index_points(feat, grp_idx)], dim=-1) if feat is not None else grp_xyz
        new_feat = self.mlp(new_feat.permute(0, 3, 2, 1).contiguous()).max(dim=2)[0].transpose(1, 2).contiguous()
        return new_xyz, new_feat


class PointNet2Encoder(nn.Module):
    """3-stage SSG PointNet++ (2048 -> 512 -> 128 -> 32)."""

    def __init__(self, out_dim: int = 256, full_frustum: bool = False):
        super().__init__()
        # Slightly larger receptive radii for full-frustum room-scale clouds if full_frustum=True, else 0.65m radii
        r1, r2, r3 = (0.08, 0.22, 0.55) if full_frustum else (0.04, 0.09, 0.20)
        self.sa1 = PointNetSetAbstraction(512, r1, 24, 0, [64, 64, 128])
        self.sa2 = PointNetSetAbstraction(128, r2, 24, 128, [128, 128, 256])
        self.sa3 = PointNetSetAbstraction(32, r3, 16, 256, [256, 256, 512])
        self.proj = nn.Sequential(nn.Linear(512, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        xyz1, f1 = self.sa1(pts, None)
        xyz2, f2 = self.sa2(xyz1, f1)
        _, f3 = self.sa3(xyz2, f2)
        return self.proj(f3.max(dim=1)[0])


class ResNetBackbone(nn.Module):
    def __init__(self, in_ch: int, out_dim: int = 256):
        super().__init__()
        m = tvm.resnet18(weights=None)
        if in_ch != 3:
            m.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Identity()
        self.net = m
        self.proj = nn.Sequential(nn.Linear(512, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.net(x))


class DINOv2RGBEncoder(nn.Module):
    def __init__(self, out_dim: int = 256, unfreeze_last_n: int = 2, pool_mode: str = "cls_mean"):
        super().__init__()
        assert pool_mode in ("cls", "cls_mean")
        self.pool_mode = pool_mode
        repo = Path(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main"))
        ckpt = Path(os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth"))
        if not repo.exists() or not ckpt.exists():
            raise RuntimeError(f"STRICT DINOv2 CHECK FAILED: missing {repo} or {ckpt}")
        self.vit = torch.hub.load(str(repo), "dinov2_vitl14_reg", source="local", pretrained=False)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        self.vit.load_state_dict(sd, strict=True)
        self.backbone_id = f"dinov2_vitl14_reg4_b{unfreeze_last_n}_{pool_mode}"
        for p in self.vit.parameters():
            p.requires_grad = False
        for blk in self.vit.blocks[-unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.vit.norm.parameters():
            p.requires_grad = True
        in_d = 2048 if pool_mode == "cls_mean" else 1024
        self.proj = nn.Sequential(nn.Linear(in_d, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        feats = self.vit.forward_features(rgb)
        if self.pool_mode == "cls_mean":
            z = torch.cat([feats["x_norm_clstoken"], feats["x_norm_patchtokens"].mean(dim=1)], dim=-1)
        else:
            z = feats["x_norm_clstoken"]
        return self.proj(z)


class VisionPriorModel(nn.Module):
    """Unified nonlinear visual-pose fusion architecture (Astra SAC Sec. 2)."""

    def __init__(
        self,
        model_type: str,
        num_modes: int = 24,
        dino_blocks: int = 2,
        dino_pool: str = "cls_mean",
        rgb_mod_drop: float = 0.0,
    ):
        super().__init__()
        self.model_type = model_type
        self.rgb_mod_drop = float(rgb_mod_drop)
        self.pose_mlp = nn.Sequential(nn.Linear(12, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())

        if model_type == "camera_only":
            self.backbone_id = "camera_only"; dim = 64
        elif model_type == "rgb_scratch":
            self.enc = ResNetBackbone(3, 256); self.backbone_id = "resnet18_scratch_rgb+pose_mlp"; dim = 320
        elif model_type == "dinov2_rgb":
            self.enc = DINOv2RGBEncoder(256, dino_blocks, dino_pool)
            self.backbone_id = f"{self.enc.backbone_id}+pose_mlp"; dim = 320
        elif model_type == "dinov2_rgb_masked":
            self.enc = DINOv2RGBEncoder(256, dino_blocks, dino_pool)
            self.backbone_id = f"depth_assisted_masked_{self.enc.backbone_id}+pose_mlp"; dim = 320
        elif model_type == "depth_2d":
            self.enc = ResNetBackbone(2, 256); self.backbone_id = "resnet18_depth2d_crop+pose_mlp"; dim = 320
        elif model_type == "xyz_image":
            self.enc = ResNetBackbone(4, 256); self.backbone_id = "resnet18_xyzimg_crop+pose_mlp"; dim = 320
        elif model_type == "pointnet2_xyz":
            self.enc = PointNet2Encoder(256, full_frustum=False); self.backbone_id = "pointnet2_ssg_crop+pose_mlp"; dim = 320
        elif model_type == "pointnet2_full_frustum":
            self.enc = PointNet2Encoder(256, full_frustum=True); self.backbone_id = "pointnet2_ssg_fullfrustum+pose_mlp"; dim = 320
        elif model_type == "rgbd_fusion":
            self.enc_rgb = DINOv2RGBEncoder(256, dino_blocks, dino_pool)
            self.enc_3d = PointNet2Encoder(256, full_frustum=False)
            self.backbone_id = f"{self.enc_rgb.backbone_id}+pointnet2_crop+pose_mlp"; dim = 576
        elif model_type == "rgbd_xyz_fusion":
            self.enc_rgb = DINOv2RGBEncoder(256, dino_blocks, dino_pool)
            self.enc_3d = ResNetBackbone(4, 256)
            self.backbone_id = f"{self.enc_rgb.backbone_id}+xyzimg_crop+pose_mlp"; dim = 576
        else:
            raise ValueError(model_type)

        # Unified nonlinear visual-extrinsics fusion head (Astra Sec. 2: enables R_tcp_cam x image feature interaction!)
        hid = 128 if model_type == "camera_only" else 512
        self.head = nn.Sequential(
            nn.Linear(dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hid, num_modes),
        )

    def build_param_groups(self, dino_lr: float, resnet_lr: float, pn2_lr: float, head_lr: float) -> list[dict]:
        """Differential parameter-group LRs so scratch 3D/2D branches are NEVER starved by DINOv2 fine-tune LR."""
        mt = self.model_type
        if mt == "camera_only":
            return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": head_lr}]
        if mt in ("rgb_scratch", "depth_2d", "xyz_image"):
            return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": resnet_lr}]
        if mt in ("pointnet2_xyz", "pointnet2_full_frustum"):
            return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": pn2_lr}]
        if mt in ("dinov2_rgb", "dinov2_rgb_masked"):
            return [
                {"params": [p for p in self.enc.vit.parameters() if p.requires_grad], "lr": dino_lr},
                {"params": list(self.enc.proj.parameters()) + list(self.pose_mlp.parameters()) + list(self.head.parameters()), "lr": head_lr},
            ]
        if mt == "rgbd_fusion":
            return [
                {"params": [p for p in self.enc_rgb.vit.parameters() if p.requires_grad], "lr": dino_lr},
                {"params": list(self.enc_3d.parameters()), "lr": pn2_lr},
                {"params": list(self.enc_rgb.proj.parameters()) + list(self.pose_mlp.parameters()) + list(self.head.parameters()), "lr": head_lr},
            ]
        if mt == "rgbd_xyz_fusion":
            return [
                {"params": [p for p in self.enc_rgb.vit.parameters() if p.requires_grad], "lr": dino_lr},
                {"params": list(self.enc_3d.parameters()), "lr": resnet_lr},
                {"params": list(self.enc_rgb.proj.parameters()) + list(self.pose_mlp.parameters()) + list(self.head.parameters()), "lr": head_lr},
            ]
        raise ValueError(mt)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        zp = self.pose_mlp(batch["cam_pose"])
        mt = self.model_type
        if mt == "camera_only":
            z = zp
        elif mt in ("rgb_scratch", "dinov2_rgb"):
            z = torch.cat([self.enc(batch["rgb"]), zp], dim=-1)
        elif mt == "dinov2_rgb_masked":
            # Astra Sec. 2(b): zero normalized RGB strictly outside M(u,v), preserving 3ch & ViT patch embedding!
            rgb_m = batch["rgb"] * batch["valid_m"]
            z = torch.cat([self.enc(rgb_m), zp], dim=-1)
        elif mt == "depth_2d":
            z = torch.cat([self.enc(batch["depth"]), zp], dim=-1)
        elif mt == "xyz_image":
            z = torch.cat([self.enc(batch["xyz_img"]), zp], dim=-1)
        elif mt == "pointnet2_xyz":
            z = torch.cat([self.enc(batch["pts"]), zp], dim=-1)
        elif mt == "pointnet2_full_frustum":
            z = torch.cat([self.enc(batch["pts_full"]), zp], dim=-1)
        elif mt == "rgbd_fusion":
            z_rgb = self.enc_rgb(batch["rgb"])
            if self.training and self.rgb_mod_drop > 0.0:
                keep = (torch.rand((z_rgb.shape[0], 1), device=z_rgb.device) >= self.rgb_mod_drop).to(z_rgb.dtype)
                z_rgb = z_rgb * keep
            z = torch.cat([z_rgb, self.enc_3d(batch["pts"]), zp], dim=-1)
        else:  # rgbd_xyz_fusion
            z_rgb = self.enc_rgb(batch["rgb"])
            if self.training and self.rgb_mod_drop > 0.0:
                keep = (torch.rand((z_rgb.shape[0], 1), device=z_rgb.device) >= self.rgb_mod_drop).to(z_rgb.dtype)
                z_rgb = z_rgb * keep
            z = torch.cat([z_rgb, self.enc_3d(batch["xyz_img"]), zp], dim=-1)
        return self.head(z)


@torch.no_grad()
def evaluate_comprehensive(logits: torch.Tensor, labels: torch.Tensor, bayes_targets: torch.Tensor, views_meta: list[dict], temp: float = 1.0) -> dict:
    probs = F.softmax(logits / temp, dim=-1)
    log_p = F.log_softmax(logits / temp, dim=-1)
    N = len(labels); idx_n = torch.arange(N)

    true_nll = float(-log_p[idx_n, labels].mean().item())
    y_oh = F.one_hot(labels, num_classes=24).float()
    brier = float(((probs - y_oh) ** 2).sum(dim=-1).mean().item())
    top1 = float((probs.argmax(dim=-1) == labels).float().mean().item())
    top3_idx = torch.topk(probs, k=3, dim=-1).indices
    top3_rec = float((top3_idx == labels.unsqueeze(1)).any(dim=-1).float().mean().item())

    soft_nll = float(-(bayes_targets * log_p).sum(dim=-1).mean().item())
    bayes_ent = float(-(bayes_targets * torch.log(torch.clamp(bayes_targets, min=1e-12))).sum(dim=-1).mean().item())
    kl_to_bayes = max(0.0, soft_nll - bayes_ent)
    top3_mass = float(torch.gather(bayes_targets, 1, top3_idx).sum(dim=-1).mean().item())

    conf, pred = probs.max(dim=-1)
    corr = (pred == labels).float().numpy(); conf_np = conf.numpy()
    edges = np.linspace(0.0, 1.0, 16); ece = 0.0
    for b in range(15):
        m = (conf_np > edges[b]) & (conf_np <= edges[b + 1]) if b > 0 else (conf_np >= 0.0) & (conf_np <= edges[1])
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf_np[m])))

    fams = np.array([v["family"] for v in views_meta])
    rots = np.array([v["rot_id"] for v in views_meta])
    shifts = [v["ood_shift"] for v in views_meta]
    nll_i = (-log_p[idx_n, labels]).numpy()
    hit3_i = (top3_idx == labels.unsqueeze(1)).any(dim=-1).float().numpy()

    by_fam = {FAMILY_NAMES[f]: {"true_nll": round(float(nll_i[fams == f].mean()), 4), "top3_rec": round(float(hit3_i[fams == f].mean()), 4)} for f in range(5) if np.any(fams == f)}
    by_rot = {f"rot{r}": {"true_nll": round(float(nll_i[rots == r].mean()), 4), "top3_rec": round(float(hit3_i[rots == r].mean()), 4)} for r in range(6) if np.any(rots == r)}
    by_shift = {}
    for sh in OOD_SHIFT_TYPES:
        m = np.array([s == sh for s in shifts], dtype=bool)
        if np.any(m):
            by_shift[sh] = {"n": int(np.sum(m)), "true_nll": round(float(nll_i[m].mean()), 4), "top3_rec": round(float(hit3_i[m].mean()), 4)}

    return {
        "true_nll": round(true_nll, 4), "soft_bayes_nll": round(soft_nll, 4), "kl_to_bayes": round(kl_to_bayes, 4),
        "brier": round(brier, 4), "ece15": round(ece, 4), "top1_acc": round(top1, 4),
        "top3_true_recall": round(top3_rec, 4), "top3_bayes_mass": round(top3_mass, 4),
        "by_family": by_fam, "by_rot": by_rot, "by_ood_shift": by_shift,
    }


def calibrate_temperature_hard(logits_cal: torch.Tensor, labels_cal: torch.Tensor) -> float:
    idx_n = torch.arange(len(labels_cal))
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.35, 3.50, 64):
        nll = float(-F.log_softmax(logits_cal / float(t), dim=-1)[idx_n, labels_cal].mean().item())
        if nll < best_nll:
            best_nll = nll; best_t = float(t)
    return round(best_t, 3)


def compute_calibrated_late_fusion(data_dir: Path, out_dir: Path, seed: int, mfs: dict, hashes: dict, splits: list[str]) -> dict:
    """Astra Sec. 2(a): Leak-free late fusion q_late = lam * q_PN2 + (1 - lam) * q_DINO.

    1. Choose lam in {0.00, 0.05, ..., 1.00} (endpoints INCLUDED!) strictly on val_select raw-logit NLL.
    2. Calibrate final scalar temperature T_late STRICTLY on val_temp NLL.
    3. Export preds_rgbd_late_fusion_seed{seed}.npz for closed-loop rollouts.
    """
    p_pn2 = np.load(out_dir / f"preds_pointnet2_xyz_seed{seed}.npz", allow_pickle=False)
    p_din = np.load(out_dir / f"preds_dinov2_rgb_seed{seed}.npz", allow_pickle=False)
    assert np.array_equal(p_pn2["manifest_hashes"], p_din["manifest_hashes"])

    y_sel = torch.from_numpy(np.load(data_dir / "val_select/true_tcp_mode.npy"))
    y_tmp = torch.from_numpy(np.load(data_dir / "val_temp/true_tcp_mode.npy"))
    b_tmp = torch.from_numpy(np.load(data_dir / "val_temp/tcp_mode_probs.npy"))
    y_id = torch.from_numpy(np.load(data_dir / "test_id/true_tcp_mode.npy"))
    b_id = torch.from_numpy(np.load(data_dir / "test_id/tcp_mode_probs.npy"))
    y_ood = torch.from_numpy(np.load(data_dir / "test_ood/true_tcp_mode.npy"))
    b_ood = torch.from_numpy(np.load(data_dir / "test_ood/tcp_mode_probs.npy"))

    def _mix_log(l_a: np.ndarray, l_b: np.ndarray, lam: float) -> torch.Tensor:
        qa = F.softmax(torch.from_numpy(l_a).float(), dim=-1)
        qb = F.softmax(torch.from_numpy(l_b).float(), dim=-1)
        qm = torch.clamp(lam * qa + (1.0 - lam) * qb, min=1e-7)
        return torch.log(qm)

    # 1. Select lam strictly on val_select (endpoints 0.0 and 1.0 explicitly included!)
    best_lam, best_sel_nll = 1.0, 1e9
    lam_grid = [round(x, 2) for x in np.linspace(0.0, 1.0, 21)]
    idx_s = torch.arange(len(y_sel))
    for lam in lam_grid:
        ll = F.log_softmax(_mix_log(p_pn2["logits_val_select"], p_din["logits_val_select"], lam), dim=-1)
        nll = float(-ll[idx_s, y_sel].mean().item())
        if nll < best_sel_nll:
            best_sel_nll = nll; best_lam = lam

    # 2. Final scalar temperature calibration strictly on val_temp
    l_tmp = _mix_log(p_pn2["logits_val_temp"], p_din["logits_val_temp"], best_lam)
    temp = calibrate_temperature_hard(l_tmp, y_tmp)
    l_fur = _mix_log(p_pn2["logits_val_fur"], p_din["logits_val_fur"], best_lam)
    l_id = _mix_log(p_pn2["logits_id"], p_din["logits_id"], best_lam)
    l_ood = _mix_log(p_pn2["logits_ood"], p_din["logits_ood"], best_lam)

    m_tmp = evaluate_comprehensive(l_tmp, y_tmp, b_tmp, mfs["val_temp"]["views"], temp)
    m_id = evaluate_comprehensive(l_id, y_id, b_id, mfs["test_id"]["views"], temp)
    m_ood = evaluate_comprehensive(l_ood, y_ood, b_ood, mfs["test_ood"]["views"], temp)

    np.savez_compressed(
        out_dir / f"preds_rgbd_late_fusion_seed{seed}.npz",
        logits_val_select=_mix_log(p_pn2["logits_val_select"], p_din["logits_val_select"], best_lam).numpy().astype(np.float32),
        logits_val_temp=l_tmp.numpy().astype(np.float32),
        logits_val_fur=l_fur.numpy().astype(np.float32),
        logits_id=l_id.numpy().astype(np.float32),
        logits_ood=l_ood.numpy().astype(np.float32),
        probs_val_fur=F.softmax(l_fur / temp, dim=-1).numpy().astype(np.float32),
        probs_id=F.softmax(l_id / temp, dim=-1).numpy().astype(np.float32),
        probs_ood=F.softmax(l_ood / temp, dim=-1).numpy().astype(np.float32),
        val_fur_asset_uids=p_pn2["val_fur_asset_uids"],
        val_fur_view_uids=p_pn2["val_fur_view_uids"],
        id_asset_uids=p_pn2["id_asset_uids"],
        id_view_uids=p_pn2["id_view_uids"],
        ood_asset_uids=p_pn2["ood_asset_uids"],
        ood_view_uids=p_pn2["ood_view_uids"],
        manifest_hashes=np.array([hashes[s] for s in splits]),
        model_type=np.array(["rgbd_late_fusion"]),
        backbone_id=np.array([f"late_fusion_lam{best_lam:.2f}_pn2_dinov2"]),
        frame=np.array(["tcp"]), temp=np.array([temp], dtype=np.float32),
        lam_pn2=np.array([best_lam], dtype=np.float32),
    )
    print(
        f"[rgbd_late_fusion| lam_PN2={best_lam:.2f} T={temp:.2f}] val_sel_NLL={best_sel_nll:.4f} | "
        f"ID: NLL={m_id['true_nll']:.3f} R@3={100*m_id['top3_true_recall']:.1f}% | "
        f"OOD: NLL={m_ood['true_nll']:.3f} R@3={100*m_ood['top3_true_recall']:.1f}%",
        flush=True,
    )
    return {
        "backbone_id": f"late_fusion_lam{best_lam:.2f}_pn2_dinov2", "frame": "tcp",
        "lam_pn2": best_lam, "temp": temp, "best_val_select_nll": round(best_sel_nll, 4),
        "val_temp": m_tmp, "test_id": m_id, "test_ood": m_ood,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--models", default="camera_only,rgb_scratch,dinov2_rgb,depth_2d,xyz_image,pointnet2_xyz,rgbd_fusion,rgbd_xyz_fusion")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dino_blocks", type=int, default=2)
    ap.add_argument("--dino_pool", default="cls_mean", choices=["cls", "cls_mean"])
    ap.add_argument("--dino_lr", type=float, default=1e-4)
    ap.add_argument("--resnet_lr", type=float, default=1e-3)
    ap.add_argument("--pn2_lr", type=float, default=1e-3)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--rgb_mod_drop", type=float, default=0.0)
    ap.add_argument("--early_stop_patience_epochs", type=int, default=0, help="Stop if val_select NLL has not improved for >=N epochs (keeps T_max=epochs schedule identical!)")
    ap.add_argument("--compute_late_fusion", action="store_true")
    ap.add_argument("--summary_name", default="")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    data_dir = Path(args.data_dir); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "val_select", "val_temp", "val_fur", "test_id", "test_ood"]
    mfs = {s: json.loads((data_dir / f"{s}_manifest.json").read_text()) for s in splits}
    hashes = {s: mfs[s]["manifest_hash"] for s in splits}
    assert len(set(hashes.values())) == len(splits), f"Duplicate manifest hashes: {hashes}"

    tr_labels = np.load(data_dir / "train/true_tcp_mode.npy")
    emp_p = np.bincount(tr_labels, minlength=24).astype(np.float64)
    emp_p = (emp_p + 1e-3) / np.sum(emp_p + 1e-3)
    emp_logp = np.log(emp_p)
    id_labels = np.load(data_dir / "test_id/true_tcp_mode.npy")
    ood_labels = np.load(data_dir / "test_ood/true_tcp_mode.npy")
    print(f"[Empirical Prior Baseline] ID true_NLL={-emp_logp[id_labels].mean():.4f} | OOD true_NLL={-emp_logp[ood_labels].mean():.4f}", flush=True)

    @torch.no_grad()
    def _collect(model: nn.Module, dl: DataLoader) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model.eval(); ls, ys, bs = [], [], []
        for batch in dl:
            b_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ls.append(model(b_gpu).float().cpu())
            ys.append(batch["label"]); bs.append(batch["bayes_target"])
        return torch.cat(ls, dim=0), torch.cat(ys, dim=0), torch.cat(bs, dim=0)

    results = {}
    model_list = [s.strip() for s in args.models.split(",") if s.strip()]
    for m_name in model_list:
        t0 = time.monotonic()
        m_seed = int(args.seed) + int(hashlib.sha256(m_name.encode()).hexdigest()[:8], 16) % 100000
        torch.manual_seed(m_seed); torch.cuda.manual_seed_all(m_seed); np.random.seed(m_seed)

        mods = MODEL_NEEDS[m_name]
        ds = {s: ModalitySelectiveDataset(data_dir / s, mods, augment=(s == "train")) for s in splits}
        g_dl = torch.Generator().manual_seed(m_seed)
        dl_tr = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, generator=g_dl)
        dl_sel = DataLoader(ds["val_select"], batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
        dl_tmp = DataLoader(ds["val_temp"], batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
        dl_fur = DataLoader(ds["val_fur"], batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
        dl_id = DataLoader(ds["test_id"], batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
        dl_ood = DataLoader(ds["test_ood"], batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

        model = VisionPriorModel(
            m_name, num_modes=24, dino_blocks=args.dino_blocks, dino_pool=args.dino_pool, rgb_mod_drop=args.rgb_mod_drop
        ).to(device)
        pgs = model.build_param_groups(args.dino_lr, args.resnet_lr, args.pn2_lr, args.head_lr)
        opt = torch.optim.AdamW(pgs, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        best_sel_nll = 1e9; best_ep = 0; best_state = None
        val_curve = {}
        for ep in range(args.epochs):
            model.train()
            for batch in dl_tr:
                b_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(b_gpu), b_gpu["label"])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
                opt.step()
            sched.step()
            if (ep + 1) % 2 == 0 or (ep + 1) == args.epochs:
                l_sel, y_sel, _ = _collect(model, dl_sel)
                snll = float(F.cross_entropy(l_sel, y_sel).item())
                val_curve[str(ep + 1)] = round(snll, 4)
                if snll < best_sel_nll:
                    best_sel_nll = snll; best_ep = ep + 1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                elif args.early_stop_patience_epochs > 0 and ((ep + 1) - best_ep) >= args.early_stop_patience_epochs:
                    print(f"  [EARLY STOP {m_name}] ep={ep+1} (best_ep={best_ep}, best_selNLL={best_sel_nll:.4f})", flush=True)
                    break

        model.load_state_dict(best_state)
        l_sel, _, _ = _collect(model, dl_sel)
        l_tmp, y_tmp, b_tmp = _collect(model, dl_tmp)
        temp = calibrate_temperature_hard(l_tmp, y_tmp)
        l_fur, _, _ = _collect(model, dl_fur)
        l_id, y_id, b_id = _collect(model, dl_id)
        l_ood, y_ood, b_ood = _collect(model, dl_ood)

        m_tmp = evaluate_comprehensive(l_tmp, y_tmp, b_tmp, mfs["val_temp"]["views"], temp)
        m_id = evaluate_comprehensive(l_id, y_id, b_id, mfs["test_id"]["views"], temp)
        m_ood = evaluate_comprehensive(l_ood, y_ood, b_ood, mfs["test_ood"]["views"], temp)

        results[m_name] = {
            "backbone_id": model.backbone_id, "frame": "tcp", "model_seed": m_seed,
            "hparams": {
                "dino_blocks": args.dino_blocks, "dino_pool": args.dino_pool,
                "dino_lr": args.dino_lr, "resnet_lr": args.resnet_lr, "pn2_lr": args.pn2_lr,
                "head_lr": args.head_lr, "rgb_mod_drop": args.rgb_mod_drop, "batch_size": args.batch_size,
            },
            "temp": temp, "best_ep": best_ep, "best_val_select_nll": round(best_sel_nll, 4),
            "val_select_curve": val_curve,
            "val_temp": m_tmp, "test_id": m_id, "test_ood": m_ood,
            "train_s": round(time.monotonic() - t0, 1),
        }

        np.savez_compressed(
            out_dir / f"preds_{m_name}_seed{args.seed}.npz",
            logits_val_select=l_sel.numpy().astype(np.float32),
            logits_val_temp=l_tmp.numpy().astype(np.float32),
            logits_val_fur=l_fur.numpy().astype(np.float32),
            logits_id=l_id.numpy().astype(np.float32),
            logits_ood=l_ood.numpy().astype(np.float32),
            probs_val_fur=F.softmax(l_fur / temp, dim=-1).numpy().astype(np.float32),
            probs_id=F.softmax(l_id / temp, dim=-1).numpy().astype(np.float32),
            probs_ood=F.softmax(l_ood / temp, dim=-1).numpy().astype(np.float32),
            val_fur_asset_uids=np.array([v["asset_uid"] for v in mfs["val_fur"]["views"]]),
            val_fur_view_uids=np.array([v["view_uid"] for v in mfs["val_fur"]["views"]]),
            id_asset_uids=np.array([v["asset_uid"] for v in mfs["test_id"]["views"]]),
            id_view_uids=np.array([v["view_uid"] for v in mfs["test_id"]["views"]]),
            ood_asset_uids=np.array([v["asset_uid"] for v in mfs["test_ood"]["views"]]),
            ood_view_uids=np.array([v["view_uid"] for v in mfs["test_ood"]["views"]]),
            manifest_hashes=np.array([hashes[s] for s in splits]),
            model_type=np.array([m_name]), backbone_id=np.array([model.backbone_id]),
            frame=np.array(["tcp"]), temp=np.array([temp], dtype=np.float32),
        )
        torch.save({"state_dict": best_state, "model_type": m_name, "backbone_id": model.backbone_id, "hparams": results[m_name]["hparams"], "temp": temp, "seed": args.seed}, out_dir / f"ckpt_{m_name}_seed{args.seed}.pt")
        print(
            f"[{m_name:22s} | ep={best_ep:2d} | selNLL={best_sel_nll:.3f} | T={temp:.2f}] "
            f"ID: NLL={m_id['true_nll']:.3f} KL={m_id['kl_to_bayes']:.3f} R@3={100*m_id['top3_true_recall']:.1f}% | "
            f"OOD: NLL={m_ood['true_nll']:.3f} KL={m_ood['kl_to_bayes']:.3f} R@3={100*m_ood['top3_true_recall']:.1f}% ({results[m_name]['train_s']}s)",
            flush=True,
        )

    if args.compute_late_fusion:
        results["rgbd_late_fusion"] = compute_calibrated_late_fusion(data_dir, out_dir, args.seed, mfs, hashes, splits)

    sname = args.summary_name if args.summary_name else f"vision_summary_seed{args.seed}.json"
    summary_out = {
        "version": "vision_v4_astra_nonlinear_fusion",
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "manifest_hashes": hashes,
        "empirical_prior_nll": {"test_id": round(float(-emp_logp[id_labels].mean()), 4), "test_ood": round(float(-emp_logp[ood_labels].mean()), 4)},
        "models": results,
    }
    (out_dir / sname).write_text(json.dumps(summary_out, indent=2))
    print(f"[VISION V4 TRAINING DONE] Saved -> {out_dir / sname}", flush=True)


if __name__ == "__main__":
    main()
