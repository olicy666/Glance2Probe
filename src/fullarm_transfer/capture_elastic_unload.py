from __future__ import annotations
import json, os, sys, time, traceback
from pathlib import Path
os.environ.setdefault("ACCEPT_EULA", "Y")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
import numpy as np, torch

WS = Path("/media/hznu-303/sde/xfy/roborookie_ws/bicontact_v2/active_b1")
sys.path.insert(0, str(WS)); sys.path.insert(0, "/media/hznu-303/sde/xfy/roborookie_ws")
sys.argv = [sys.argv[0], "--b3_ckpt", "x", "--vision_dir", "x", "--data_dir", "x", "--out_dir", "x"]
import run_arx_x5_fullarm_verification as arx_mod
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from pxr import UsdGeom

OUT_DIR = WS / "studio_renders"; OUT_DIR.mkdir(parents=True, exist_ok=True)
ArmIK, make_x5_planner, solve_tip = arx_mod.ArmIK, arx_mod.make_x5_planner, arx_mod.solve_tip

def main():
    t0 = time.monotonic()
    device = torch.device("cuda:0")
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=arx_mod.PHYS_DT, render_interval=1, gravity=(0.0, 0.0, -9.81), device="cuda:0"))
    stage = sim.stage
    mount0 = arx_mod.get_mount_config(0)
    arm = Articulation(arx_mod.make_real_x5_cfg("/World/ARX_X5", mount0["base_pos"], mount0["base_rot"]))
    UsdGeom.Xform.Define(stage, "/World/Mechs")
    sim.reset(); arm.reset()
    ik = ArmIK(arm)
    comp = arx_mod.CausalGravityWrenchCompensator(arm, dt=arx_mod.PHYS_DT)
    planner = make_x5_planner(base_height=arx_mod.TABLE_Z, assets_dir=arx_mod.ASSETS_DIR)

    spec_door = {
        "family": 2, "rot_id": 0, "w": 0.24, "h": 0.25, "d": 0.16,
        "panel_cx": -0.045, "frame_t": 0.028, "seam_gap": 0.007,
        "handle_w": 0.125, "handle_r": 0.011, "hinge_radius_geom": 0.13,
        "vis_hinge_side": -1, "show_hinge_barrel": True,
        "knob_r": 0.028, "knob_len": 0.044, "knob_tbar": True, "btn_w": 0.078, "btn_h": 0.052,
        "body_rgb": (0.7, 0.7, 0.7), "panel_rgb": (0.9, 0.9, 0.9), "handle_rgb": (0.2, 0.4, 0.6),
        "rough": 0.5, "metal": 0.1, "true_local_mode": 12, "true_tcp_mode": 12,
        "true_r_hinge": 0.13, "hinge_anchor_obj": [-0.13, -0.036, 0.0],
    }

    bp0 = torch.tensor(list(mount0["base_pos"]) + list(mount0["base_rot"]), device=device, dtype=torch.float32).unsqueeze(0)
    arm.write_root_pose_to_sim(bp0)
    j_init = arm.data.default_joint_pos.clone(); j_init[0, ik.arm_ids] = torch.tensor(arx_mod.REST_Q, device=device); j_init[0, ik.grip_ids] = 0.044
    arm.write_joint_state_to_sim(j_init, torch.zeros_like(j_init))
    for _ in range(4): sim.step(render=False); arm.update(arx_mod.PHYS_DT)

    p_h = np.array(mount0["handle_pos"], dtype=np.float64)
    q_gt = torch.tensor(mount0["grasp_q"], device=device, dtype=torch.float32)
    q_pre = solve_tip(planner, ik, torch.tensor(p_h + 0.065 * mount0["approach_dir"], device=device, dtype=torch.float32), q_gt)
    q_grp = solve_tip(planner, ik, torch.tensor(p_h, device=device, dtype=torch.float32), q_gt)
    assert q_pre is not None and q_grp is not None
    print(f"[IK READY {time.monotonic()-t0:.1f}s]", flush=True)

    td_a = [a for a in arx_mod.ACTIONS if a["name"] == "TD_0_L"][0]
    g_load = np.array(td_a["g_des"], dtype=np.float64)
    traces = {"t_ms": [round(i * 1000.0 / 60.0, 2) for i in range(18)], "arx_elastic": [], "arx_free": [], "source_elastic": [], "source_free": []}

    for idx, (reg_id, tag_a, tag_s, sd) in enumerate([
        (2, "arx_elastic", "source_elastic", 77001),
        (2, "arx_elastic", "source_elastic", 77002),
        (2, "arx_elastic", "source_elastic", 77003),
        (2, "arx_elastic", "source_elastic", 77004),
        (2, "arx_elastic", "source_elastic", 77005),
        (0, "arx_free",    "source_free",    77001),
        (0, "arx_free",    "source_free",    77002),
        (0, "arx_free",    "source_free",    77003),
    ]):
        mp = f"/World/Mechs/D_{idx}"
        dyn_rng = np.random.default_rng(sd)
        info = arx_mod.build_articulated_mechanism_usd(stage, mp, spec_door, mount0["handle_pos"], regime=reg_id, dyn_rng=dyn_rng)
        sim.reset(); arm.reset()
        arm.write_joint_stiffness_to_sim(torch.full((1, len(ik.arm_ids)), 1200.0, device=device), joint_ids=ik.arm_ids)
        arm.write_joint_damping_to_sim(torch.full((1, len(ik.arm_ids)), 85.0, device=device), joint_ids=ik.arm_ids)
        arm.write_root_pose_to_sim(bp0)
        arm.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))
        arm.write_joint_state_to_sim(j_init, torch.zeros_like(j_init))
        for _ in range(4): sim.step(render=False); arm.update(arx_mod.PHYS_DT)

        qc = arm.data.joint_pos[0, ik.arm_ids].clone()
        for s in range(1, 21):
            ik.hold_joint_target((1.0 - s/20.0)*qc + (s/20.0)*q_pre, 0.044); arm.write_data_to_sim()
            for _ in range(arx_mod.SUBSTEPS): sim.step(render=False); arm.update(arx_mod.PHYS_DT)
        qc = arm.data.joint_pos[0, ik.arm_ids].clone()
        for s in range(1, 16):
            ik.hold_joint_target((1.0 - s/15.0)*qc + (s/15.0)*q_grp, 0.044); arm.write_data_to_sim()
            for _ in range(arx_mod.SUBSTEPS): sim.step(render=False); arm.update(arx_mod.PHYS_DT)
        qh = arm.data.joint_pos[0, ik.arm_ids].clone()
        for s in range(16):
            ik.hold_joint_target(qh, 0.008); arm.write_data_to_sim()
            for _ in range(arx_mod.SUBSTEPS): sim.step(render=False); arm.update(arx_mod.PHYS_DT)

        arm.write_joint_stiffness_to_sim(torch.zeros((1, len(ik.arm_ids)), device=device), joint_ids=ik.arm_ids)
        arm.write_joint_damping_to_sim(torch.full((1, len(ik.arm_ids)), 0.25, device=device), joint_ids=ik.arm_ids)
        for s in range(10):
            tau_g = arm.root_physx_view.get_gravity_compensation_forces()[:, ik.arm_ids]
            ik.hold_joint_target(arm.data.joint_pos[0, ik.arm_ids], 0.008)
            arm.set_joint_effort_target(tau_g, joint_ids=ik.arm_ids); arm.write_data_to_sim()
            for _ in range(arx_mod.SUBSTEPS): sim.step(render=False); arm.update(arx_mod.PHYS_DT)

        p_tcp0, _, _ = ik.tip_pose_w()
        p0_np = p_tcp0.detach().cpu().numpy().astype(np.float64)
        disp_mm = [0.0]
        w_prev = np.zeros(6, dtype=np.float64)
        for tick in range(17):
            is_load = tick < 10
            g_cmd = (min(1.0, (tick + 1) / 3.0) * g_load) if is_load else np.zeros(6, dtype=np.float64)
            w_cmd = np.concatenate([g_cmd[:3], g_cmd[3:] * arx_mod.L_CHAR])
            w_apply = w_prev.copy(); w_prev = w_cmd.copy()
            for sb in range(arx_mod.SUBSTEPS):
                p_now, _, _ = ik.tip_pose_w()
                p_com6 = arm.data.body_com_pos_w[0, comp.l6]
                r_vec = p_now - p_com6
                rx = torch.zeros((3, 3), device=device, dtype=torch.float32)
                rx[0,1]=-r_vec[2]; rx[0,2]=r_vec[1]; rx[1,0]=r_vec[2]; rx[1,2]=-r_vec[0]; rx[2,0]=-r_vec[1]; rx[2,1]=r_vec[0]
                J_l6 = arm.root_physx_view.get_jacobians()[0, ik.jac_idx, :, :][:, ik.arm_ids]
                J_tip = J_l6.clone(); J_tip[:3, :] = J_l6[:3, :] - rx @ J_l6[3:, :]
                v_tcp_6 = J_tip @ arm.data.joint_vel[0, ik.arm_ids]
                b_lin = 24.0 if is_load else 0.0
                b_rot = 0.08 if is_load else 0.0
                w_damp = torch.cat([-b_lin * v_tcp_6[:3], -b_rot * v_tcp_6[3:]], dim=0)
                w_t = torch.tensor(w_apply, device=device, dtype=torch.float32)
                tau_g = arm.root_physx_view.get_gravity_compensation_forces()[:, ik.arm_ids]
                tau_cmd = torch.clamp((J_tip.T @ (w_t + w_damp)).unsqueeze(0) + tau_g, -35.0, 35.0)
                ik.hold_joint_target(arm.data.joint_pos[0, ik.arm_ids], 0.008)
                arm.set_joint_effort_target(tau_cmd, joint_ids=ik.arm_ids); arm.write_data_to_sim()
                sim.step(render=False); arm.update(arx_mod.PHYS_DT)
            p_now, _, _ = ik.tip_pose_w()
            disp_mm.append(float(np.linalg.norm(p_now.detach().cpu().numpy() - p0_np) * 1000.0))

        # Matched lightweight Source Core-v4.2 1-DoF elastic/free response (m=1.0 kg, exact k_eff)
        r_h = float(spec_door["true_r_hinge"])
        F_tang = 11.0 + 2.1 / r_h
        k_eff = float(info.get("k_eff", 2200.0)) if reg_id == 2 else 0.0
        b_eff = 20.0 if reg_id == 2 else 28.0
        fc_eff = 1.0 if reg_id == 2 else 6.0
        x_s, v_s, src_mm = 0.0, 0.0, [0.0]
        for tick in range(17):
            f_in = (min(1.0, (tick + 1) / 3.0) * F_tang) if tick < 10 else 0.0
            for _ in range(4):
                f_net = f_in - k_eff * x_s - b_eff * v_s
                if abs(v_s) < 1e-4 and abs(f_net) <= fc_eff:
                    v_s = 0.0
                else:
                    f_c = -fc_eff * np.sign(v_s if abs(v_s) >= 1e-4 else f_net)
                    v_s += (f_net + f_c) * (1.0 / 240.0)
                    x_s = float(np.clip(x_s + v_s * (1.0 / 240.0), -0.025, 0.060))
            src_mm.append(abs(x_s) * 1000.0)

        traces[tag_a].append([round(z, 3) for z in disp_mm])
        traces[tag_s].append([round(z, 3) for z in src_mm])
        stage.RemovePrim(mp)
        print(f"[TRACE {idx+1}/8] reg={reg_id} | ARX peak={max(disp_mm):.1f}mm end={disp_mm[-1]:.1f}mm | SRC peak={max(src_mm):.1f}mm end={src_mm[-1]:.1f}mm ({time.monotonic()-t0:.1f}s)", flush=True)

    (OUT_DIR / "arx_vs_source_elastic_traces.json").write_text(json.dumps(traces, indent=2))
    print(f"[TRACES SAVED in {time.monotonic()-t0:.1f}s]", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
