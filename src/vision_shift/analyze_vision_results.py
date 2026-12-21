"""Stage B1.1-Vision (v4 — Astra SAC Approved Exact Step-Function AURRC, Stratified OOD Bootstrap, & Multi-Seed Aggregator).

Implements ALL GPT-6.3 Astra (high) Statistical & Reporting Mandates:
  1. Startup exact float64 conformal unit tests (0.9999991/0.9999993/1.0/ties/JSON roundtrip/abstain).
  2. P0-C Unified Exact Step-Function AURRC@5% Integrator: BOTH main frontier AND paired bootstrap CIs call the
     EXACT SAME O(N log N) exact piecewise-constant step integral (zero grid discrepancy!).
  3. Budget compliance (~budget_viol) strictly enforced inside ALL SafeID, conformal UR, and AURRC calculations.
  4. Nominal 1% conformal risk control on independent val_fur assets (1-draw-per-asset + strict any-view asset-max),
     reporting actual tFUR, raw error counts (k_err / n_locked), AND Wilson 95% CI (never claiming guaranteed test<=1%!).
  5. Joint Calibration+Test Bootstrap CIs (refitting tau inside every draw) + Stratified 150-Cell Bootstrap for OOD!
  6. Multi-seed (--seeds 2026,2027,2028) reporting: per-seed full results + 3-seed mean/SD + pooled paired CIs +
     automatic reuse of seed-independent static controls (Blind_Emp, Camera_Bayes, Oracle_Geo) from primary seed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CTRL_DT = 1.0 / 60.0
OOD_SHIFT_TYPES = ["ood_appearance", "ood_geometry", "ood_viewpoint", "ood_depth_noise", "ood_combined"]
FAMILY_NAMES = ["Drawer", "Slider", "OffsetDoor", "RotaryKnob", "PushLatch"]


def _unlock_scores_f64(tp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp64 = np.asarray(tp, dtype=np.float64)
    p_u = np.max(tp64[..., :24], axis=-1)
    m_u = np.argmax(tp64[..., :24], axis=-1)
    p_lk = tp64[..., 24]
    return np.where(p_u > p_lk, p_u, 0.0).astype(np.float64), m_u


def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def fit_conformal_from_scores(s_lk: np.ndarray, alpha: float) -> dict:
    """Exact full-float64 split-conformal order-statistic threshold (ZERO rounding!)."""
    s_lk = np.asarray(s_lk, dtype=np.float64)
    n_lk = len(s_lk)
    abstain_tau = 2.0
    uniq_s = np.unique(s_lk[s_lk >= 0.50])
    cands = [0.50] + [math.nextafter(float(v), math.inf) for v in uniq_s] + [abstain_tau]
    tau = abstain_tau; cfur = 0.0; k_cal = 0
    for c in cands:
        k = int(np.sum(s_lk >= c))
        if (k + 1.0) / (n_lk + 1.0) <= alpha:
            tau = float(c); cfur = float(k / max(n_lk, 1)); k_cal = k; break
    return {
        "tau": float(tau), "threshold_feasible": bool(tau <= 1.0),
        "n_cal_assets": int(n_lk), "cal_errors": int(k_cal), "cal_fur": float(cfur),
    }


def exact_step_aurrc(s_lk: np.ndarray, s_un: np.ndarray, ok_un: np.ndarray, max_fur: float = 0.05) -> tuple[float, dict[float, float]]:
    """Astra P0-C: Exact piecewise-constant step-function integral of Risk-Recall Frontier on [0, max_fur].

    ZERO grid discretization error; identical code path used for BOTH point estimates AND bootstrap CIs!
    """
    s_lk_desc = np.sort(np.asarray(s_lk, dtype=np.float64).ravel())[::-1]
    n_lk = len(s_lk_desc)
    n_un = int(np.asarray(s_un).size)
    s_un_ok = np.sort(np.asarray(s_un, dtype=np.float64).ravel()[np.asarray(ok_un, dtype=bool).ravel()])
    n_ok = len(s_un_ok)

    if n_lk == 0 or n_un == 0:
        return 0.0, {}

    k_max = int(math.floor(max_fur * n_lk + 1e-12))
    ks = np.arange(0, k_max + 1, dtype=np.int64)
    taus = np.where(ks < n_lk, np.nextafter(s_lk_desc[np.minimum(ks, n_lk - 1)], np.inf), 0.50)
    taus = np.maximum(taus, 0.50)
    # Count ok unlocked episodes with score >= tau_k via binary search
    idx = np.searchsorted(s_un_ok, taus, side="left")
    recs = (n_ok - idx) / float(n_un)

    # Exact integral over [k/n_lk, min((k+1)/n_lk, max_fur)]
    left = ks / float(n_lk)
    right = np.minimum((ks + 1) / float(n_lk), max_fur)
    widths = np.maximum(0.0, right - left)
    aurrc = float(np.sum(recs * widths) / max_fur)

    # Matched-risk recall at standard FUR levels
    matched = {}
    for f in (0.0, 0.002, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050):
        kf = int(math.floor(f * n_lk + 1e-12))
        if kf <= k_max:
            matched[f] = float(recs[kf])
        else:
            tau_f = max(0.50, float(np.nextafter(s_lk_desc[kf], np.inf))) if kf < n_lk else 0.50
            matched[f] = float((n_ok - int(np.searchsorted(s_un_ok, tau_f, side="left"))) / float(n_un))
    return aurrc, matched


def run_conformal_and_aurrc_unit_tests() -> None:
    n = 1200
    for val in [np.float32(0.9999991), np.float32(0.9999993), np.float32(1.0)]:
        s = np.zeros(n, dtype=np.float64); s[:101] = float(val); s[:100] = 1.0
        cal = fit_conformal_from_scores(s, 0.01)
        cal_rt = json.loads(json.dumps(cal))
        assert cal_rt["tau"] == cal["tau"]
        assert (not cal["threshold_feasible"]) and float(np.mean(s >= cal_rt["tau"])) == 0.0
    s2 = np.zeros(n, dtype=np.float64); s2[:11] = float(np.float32(0.9999993)); s2[11:22] = float(np.float32(0.9999991))
    cal2 = fit_conformal_from_scores(s2, 0.01)
    cal2_rt = json.loads(json.dumps(cal2))
    assert cal2["threshold_feasible"] and abs(float(np.mean(s2 >= cal2_rt["tau"])) - cal2["cal_fur"]) < 1e-12
    # Exact step AURRC unit test: perfect separation => AURRC@5% == 1.0 exactly!
    s_lk = np.full(200, 0.60, dtype=np.float64)
    s_un = np.full(200, 0.90, dtype=np.float64)
    ok_un = np.ones(200, dtype=bool)
    a_perf, m_perf = exact_step_aurrc(s_lk, s_un, ok_un, 0.05)
    assert abs(a_perf - 1.0) < 1e-12 and abs(m_perf[0.010] - 1.0) < 1e-12
    # All-tied 1.0 locked scores => zero feasible recall at FUR=0..5% => AURRC == 0.0
    a_zero, _ = exact_step_aurrc(np.ones(200), s_un, ok_un, 0.05)
    assert abs(a_zero - 0.0) < 1e-12
    print("[ANALYZE V4 CONFORMAL + EXACT-STEP AURRC UNIT TESTS PASS]", flush=True)


def eval_at_tau(scores: np.ndarray, m_u: np.ndarray, gt: np.ndarray, safe_ok: np.ndarray, bviol: np.ndarray, tau: float) -> dict:
    """Astra P0-C: Strictly enforces safe_ok & (~bviol) AND reports raw FUR counts + Wilson 95% CI!"""
    pred_u = scores >= float(tau)
    pred = np.where(pred_u, m_u, 24)
    lk = (gt == 24); un = ~lk
    ok_exec = safe_ok & (~bviol)
    k_fur = int(np.sum((pred != 24)[lk])) if np.any(lk) else 0
    n_lk = int(np.sum(lk))
    return {
        "test_fur": float(k_fur / max(n_lk, 1)),
        "fur_errors": k_fur, "n_locked": n_lk,
        "test_fur_wilson95": wilson_ci95(k_fur, n_lk),
        "unlk_rec": float(np.mean((ok_exec & (pred == gt))[un])) if np.any(un) else 0.0,
        "unlock_coverage": float(np.mean(pred_u)),
        "acc": float(np.mean(ok_exec & (pred == gt))),
    }


def compute_risk_recall_frontier(scores: np.ndarray, m_u: np.ndarray, gt: np.ndarray, safe_ok: np.ndarray, bviol: np.ndarray) -> dict:
    lk = (gt == 24); un = ~lk
    ok_un = safe_ok[un] & (~bviol[un]) & (m_u[un] == gt[un])
    aurrc_5, matched = exact_step_aurrc(scores[lk], scores[un], ok_un, max_fur=0.05)
    plot_f = [0.0, 0.002, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.040, 0.050]
    return {
        "aurrc_at_5pct": round(aurrc_5, 4),
        "matched_ur_0_5pct": round(matched[0.005], 4),
        "matched_ur_1_0pct": round(matched[0.010], 4),
        "matched_ur_2_0pct": round(matched[0.020], 4),
        "matched_ur_5_0pct": round(matched[0.050], 4),
        "frontier_fur": plot_f,
        "frontier_ur": [round(matched[f], 4) for f in plot_f],
    }


def make_stratified_boot_indices(n: int, strata: list[np.ndarray] | None, n_boot: int, seed: int) -> np.ndarray:
    """Simple asset bootstrap if strata is None; stratified design-cell bootstrap for OOD (Astra Sec. 3!)."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    cols = []
    for cell_idx in strata:
        m = len(cell_idx)
        pick = rng.integers(0, m, size=(n_boot, m))
        cols.append(cell_idx[pick])
    return np.concatenate(cols, axis=1)


def build_ood_strata(d_ood: np.lib.npyio.NpzFile) -> list[np.ndarray]:
    shifts = [str(x) for x in d_ood["ood_shifts"]]
    fams = d_ood["families"]; rots = d_ood["rot_ids"]
    buckets: dict[tuple, list[int]] = collections.defaultdict(list)
    for i in range(len(shifts)):
        buckets[(shifts[i], int(fams[i]), int(rots[i]))].append(i)
    return [np.array(v, dtype=np.int64) for _, v in sorted(buckets.items())]


def asset_clustered_ci(asset_means: np.ndarray, strata: list[np.ndarray] | None = None, n_boot: int = 4000, seed: int = 42) -> list[float]:
    idx = make_stratified_boot_indices(len(asset_means), strata, n_boot, seed)
    ms = np.mean(asset_means[idx], axis=1)
    return [round(float(np.mean(asset_means)), 4), round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]


def joint_calib_test_ur_diff_ci(
    cal_a: np.ndarray, cal_b: np.ndarray,
    sc_a: np.ndarray, mu_a: np.ndarray, sf_a: np.ndarray, bv_a: np.ndarray, gt_a: np.ndarray,
    sc_b: np.ndarray, mu_b: np.ndarray, sf_b: np.ndarray, bv_b: np.ndarray, gt_b: np.ndarray,
    strata: list[np.ndarray] | None = None, alpha: float = 0.01, n_boot: int = 2000, seed: int = 42,
) -> dict:
    """Astra Sec. 3 Joint Calibration+Test Bootstrap (stratified on OOD cells; includes ~bviol!)."""
    n_cal = len(cal_a); n_tst = sc_a.shape[0]
    un_mask = (gt_a[0] != 24)
    assert np.all((gt_a != 24) == un_mask[None, :, :]) and np.all((gt_b != 24) == un_mask[None, :, :])
    sa_u = sc_a[:, un_mask]; ok_a = sf_a[:, un_mask] & (~bv_a[:, un_mask]) & (mu_a[:, un_mask] == gt_a[:, un_mask])
    sb_u = sc_b[:, un_mask]; ok_b = sf_b[:, un_mask] & (~bv_b[:, un_mask]) & (mu_b[:, un_mask] == gt_b[:, un_mask])

    ta0 = fit_conformal_from_scores(cal_a, alpha)["tau"]
    tb0 = fit_conformal_from_scores(cal_b, alpha)["tau"]
    pt_a = float(np.mean(ok_a & (sa_u >= ta0)))
    pt_b = float(np.mean(ok_b & (sb_u >= tb0)))

    rng_c = np.random.default_rng(seed + 11)
    t_idx = make_stratified_boot_indices(n_tst, strata, n_boot, seed + 23)
    diffs = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ci = rng_c.integers(0, n_cal, size=n_cal)
        ti = t_idx[b]
        ta = fit_conformal_from_scores(cal_a[ci], alpha)["tau"]
        tb = fit_conformal_from_scores(cal_b[ci], alpha)["tau"]
        ua = float(np.mean(ok_a[ti] & (sa_u[ti] >= ta)))
        ub = float(np.mean(ok_b[ti] & (sb_u[ti] >= tb)))
        diffs[b] = ua - ub
    return {
        "ur_a": round(pt_a, 4), "ur_b": round(pt_b, 4),
        "diff_pp_joint_ci": [round(100*(pt_a - pt_b), 2), round(100*float(np.percentile(diffs, 2.5)), 2), round(100*float(np.percentile(diffs, 97.5)), 2)],
    }


def paired_aurrc5_diff_ci(
    sc_a: np.ndarray, mu_a: np.ndarray, sf_a: np.ndarray, bv_a: np.ndarray, gt_a: np.ndarray,
    sc_b: np.ndarray, mu_b: np.ndarray, sf_b: np.ndarray, bv_b: np.ndarray, gt_b: np.ndarray,
    strata: list[np.ndarray] | None = None, n_boot: int = 1000, seed: int = 42,
) -> list[float]:
    """Paired bootstrap 95% CI using the EXACT SAME exact_step_aurrc integrator (Astra P0-C!)."""
    n_tst = sc_a.shape[0]
    un_mask = (gt_a[0] != 24); lk_mask = ~un_mask
    la, ua, oka = sc_a[:, lk_mask], sc_a[:, un_mask], sf_a[:, un_mask] & (~bv_a[:, un_mask]) & (mu_a[:, un_mask] == gt_a[:, un_mask])
    lb, ub, okb = sc_b[:, lk_mask], sc_b[:, un_mask], sf_b[:, un_mask] & (~bv_b[:, un_mask]) & (mu_b[:, un_mask] == gt_b[:, un_mask])
    pt = exact_step_aurrc(la, ua, oka, 0.05)[0] - exact_step_aurrc(lb, ub, okb, 0.05)[0]
    t_idx = make_stratified_boot_indices(n_tst, strata, n_boot, seed + 37)
    diffs = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ti = t_idx[b]
        diffs[b] = exact_step_aurrc(la[ti], ua[ti], oka[ti], 0.05)[0] - exact_step_aurrc(lb[ti], ub[ti], okb[ti], 0.05)[0]
    return [round(100*pt, 2), round(100*float(np.percentile(diffs, 2.5)), 2), round(100*float(np.percentile(diffs, 97.5)), 2)]


def select_single_draw_per_val_fur_asset(scores_vf: np.ndarray, asset_uids: list[str]) -> np.ndarray:
    """Exchangeable 1-draw-per-asset: deterministic hash selects 1 view & 1 locked regime per asset."""
    n_a, V, nR = scores_vf.shape
    out = np.zeros(n_a, dtype=np.float64)
    for i, uid in enumerate(asset_uids):
        h = int(hashlib.sha256(f"vf_draw|{uid}".encode()).hexdigest()[:8], 16)
        vi = h % V; ri = (h // V) % nR
        out[i] = float(scores_vf[i, vi, ri])
    return out


def load_split_merged(rdir: Path, split: str, seed: int, static_seed: int) -> dict[str, np.ndarray]:
    """Load split arrays for `seed`, merging static controls from `static_seed` if skipped on `seed`."""
    cur = dict(np.load(rdir / f"rollouts_{split}_seed{seed}.npz", allow_pickle=False))
    if seed != static_seed:
        ref_path = rdir / f"rollouts_{split}_seed{static_seed}.npz"
        if ref_path.exists():
            ref = np.load(ref_path, allow_pickle=False)
            assert np.array_equal(cur["asset_uids"], ref["asset_uids"])
            cur_p = [str(x) for x in cur["prior_names"]]
            for pn in ["Blind_Emp", "Camera_Bayes", "Oracle_Geo"]:
                if pn not in cur_p and pn in [str(x) for x in ref["prior_names"]]:
                    for bn in ["B_Tight_450ms", "B_Main_650ms"]:
                        for suf in ("tp", "gt", "safe", "bviol", "succ", "ticks", "imp"):
                            k = f"{bn}__{pn}__{suf}"
                            if k in ref:
                                cur[k] = ref[k]
                    cur_p.append(pn)
            cur["prior_names"] = np.array(cur_p)
    return cur


def analyze_single_seed(rdir: Path, seed: int, static_seed: int) -> tuple[dict, dict]:
    d_vf = load_split_merged(rdir, "val_fur", seed, static_seed)
    d_id = load_split_merged(rdir, "test_id", seed, static_seed)
    d_ood = load_split_merged(rdir, "test_ood", seed, static_seed)

    # Canonical display ordering
    preferred_order = [
        "Blind_Emp", "Camera_Bayes", "camera_only", "rgb_scratch", "dinov2_rgb", "dinov2_rgb_masked",
        "depth_2d", "xyz_image", "pointnet2_full_frustum", "pointnet2_xyz",
        "rgbd_fusion", "rgbd_xyz_fusion", "rgbd_late_fusion",
        "Shuffled_PN2", "Shuffled_PN2_Cond", "Oracle_Geo",
    ]
    avail = set(str(x) for x in d_id["prior_names"])
    prior_names = [p for p in preferred_order if p in avail] + [p for p in sorted(avail) if p not in preferred_order]

    vf_uids = [str(x) for x in d_vf["asset_uids"]]
    ood_shifts = [str(x) for x in d_ood["ood_shifts"]]
    ood_strata = build_ood_strata(d_ood)
    budgets = ["B_Tight_450ms", "B_Main_650ms"]

    report = {
        "seed": seed,
        "n_val_fur_assets": len(vf_uids),
        "n_test_id_assets": len(d_id["asset_uids"]),
        "n_test_ood_assets": len(d_ood["asset_uids"]),
        "n_ood_strata": len(ood_strata),
        "budgets": {},
    }
    raw_asset_means: dict[str, dict[str, dict[str, np.ndarray]]] = {bn: {"id": {}, "ood": {}} for bn in budgets}

    for bn in budgets:
        print(f"\n{'='*158}\nVISION V4 ANALYSIS | seed={seed} | {bn} | val_fur={len(vf_uids)} | ID={len(d_id['asset_uids'])} | OOD={len(d_ood['asset_uids'])} ({len(ood_strata)} strata)\n{'='*158}")
        print(f"  {'Prior':22s} | {'ID SafeID [CI]':>20s} | {'ID nom1% UR (tFUR,k)':>21s} | {'ID AURRC5':>9s} | {'OOD SafeID [CI]':>20s} | {'OOD nom1% UR (tFUR,k)':>21s} | {'OOD AURRC5':>10s}")

        b_res = {}; cal1_scores = {}; id_cache = {}; ood_cache = {}
        for pn in prior_names:
            vf_sc, _ = _unlock_scores_f64(d_vf[f"{bn}__{pn}__tp"])
            s_indep = select_single_draw_per_val_fur_asset(vf_sc, vf_uids)
            s_max = np.max(vf_sc, axis=(1, 2))
            cal1_scores[pn] = s_indep
            cal1 = fit_conformal_from_scores(s_indep, 0.01)
            cal5 = fit_conformal_from_scores(s_indep, 0.05)
            cal1_av = fit_conformal_from_scores(s_max, 0.01)

            res_pn = {"val_fur_cal1": cal1, "val_fur_cal5": cal5, "val_fur_cal1_anyview": cal1_av}
            for tag, d_sp, cache, strata in [("id", d_id, id_cache, None), ("ood", d_ood, ood_cache, ood_strata)]:
                tp = d_sp[f"{bn}__{pn}__tp"]; gt = d_sp[f"{bn}__{pn}__gt"]
                sf = d_sp[f"{bn}__{pn}__safe"]; bv = d_sp[f"{bn}__{pn}__bviol"]
                sc_ok = d_sp[f"{bn}__{pn}__succ"]; tk = d_sp[f"{bn}__{pn}__ticks"]; ig = d_sp[f"{bn}__{pn}__imp"]
                scores, m_u = _unlock_scores_f64(tp)
                a_means = sc_ok.mean(axis=(1, 2))
                cache[pn] = (scores, m_u, sf, bv, gt, a_means)
                raw_asset_means[bn][tag][pn] = a_means

                ci = asset_clustered_ci(a_means, strata=strata)
                rc1 = eval_at_tau(scores, m_u, gt, sf, bv, cal1["tau"])
                rc5 = eval_at_tau(scores, m_u, gt, sf, bv, cal5["tau"])
                rc1_av = eval_at_tau(scores, m_u, gt, sf, bv, cal1_av["tau"])
                lk_any = np.any((scores[:, :, 2:] >= cal1_av["tau"]), axis=(1, 2))
                k_any = int(np.sum(lk_any)); n_any = int(len(lk_any))
                rc1_av["test_anyview_asset_fur"] = round(float(k_any / max(n_any, 1)), 4)
                rc1_av["test_anyview_errors"] = k_any
                rc1_av["test_anyview_wilson95"] = wilson_ci95(k_any, n_any)
                frontier = compute_risk_recall_frontier(scores, m_u, gt, sf, bv)

                entry = {
                    "success": ci[0], "ci95_asset": [ci[1], ci[2]],
                    "safe_rate": round(float(np.mean(sf)), 4), "bviol_rate": round(float(np.mean(bv)), 4),
                    "mean_time_ms": round(float(np.mean(tk) * CTRL_DT * 1000.0), 1),
                    "mean_imp_Ns": round(float(np.mean(ig)), 3),
                    "risk_ctrl_nom1pct": {**rc1, "tau": cal1["tau"], "feasible": cal1["threshold_feasible"], "cal_errors": cal1["cal_errors"], "cal_fur": round(cal1["cal_fur"], 4)},
                    "risk_ctrl_nom5pct": {**rc5, "tau": cal5["tau"], "feasible": cal5["threshold_feasible"]},
                    "risk_ctrl_nom1pct_anyview": {**rc1_av, "tau": cal1_av["tau"], "feasible": cal1_av["threshold_feasible"]},
                    "risk_recall_frontier": frontier,
                }
                if tag == "ood":
                    entry["by_ood_shift"] = {}
                    for sh in OOD_SHIFT_TYPES:
                        m = np.array([x == sh for x in ood_shifts], dtype=bool)
                        if np.any(m):
                            sci = asset_clustered_ci(a_means[m], strata=None)
                            entry["by_ood_shift"][sh] = {"success": sci[0], "ci95_asset": [sci[1], sci[2]], "n_assets": int(np.sum(m))}
                res_pn[tag] = entry

            b_res[pn] = res_pn
            ri = res_pn["id"]; ro = res_pn["ood"]
            r1i = ri["risk_ctrl_nom1pct"]; r1o = ro["risk_ctrl_nom1pct"]
            print(
                f"  {pn:22s} | {100*ri['success']:5.1f}% [{100*ri['ci95_asset'][0]:4.1f},{100*ri['ci95_asset'][1]:4.1f}] | "
                f"{100*r1i['unlk_rec']:5.1f}% ({100*r1i['test_fur']:4.2f}%,{r1i['fur_errors']:2d}) | {100*ri['risk_recall_frontier']['aurrc_at_5pct']:8.1f}% | "
                f"{100*ro['success']:5.1f}% [{100*ro['ci95_asset'][0]:4.1f},{100*ro['ci95_asset'][1]:4.1f}] | "
                f"{100*r1o['unlk_rec']:5.1f}% ({100*r1o['test_fur']:4.2f}%,{r1o['fur_errors']:2d}) | {100*ro['risk_recall_frontier']['aurrc_at_5pct']:9.1f}%"
            )

        pair_specs = [
            ("PointNet2_vs_DINOv2", "pointnet2_xyz", "dinov2_rgb"),
            ("PointNet2_vs_Blind", "pointnet2_xyz", "Blind_Emp"),
            ("PointNet2_vs_CamBayes", "pointnet2_xyz", "Camera_Bayes"),
            ("PointNet2_vs_CamOnly", "pointnet2_xyz", "camera_only"),
            ("PointNet2_vs_ShufPN2", "pointnet2_xyz", "Shuffled_PN2"),
            ("PointNet2_vs_ShufCond", "pointnet2_xyz", "Shuffled_PN2_Cond"),
            ("PointNet2_vs_XYZImg", "pointnet2_xyz", "xyz_image"),
            ("PointNet2_vs_RGBD_PN2", "pointnet2_xyz", "rgbd_fusion"),
            ("PointNet2_vs_RGBD_Late", "pointnet2_xyz", "rgbd_late_fusion"),
            ("RGBD_PN2_vs_DINOv2", "rgbd_fusion", "dinov2_rgb"),
            ("RGBD_Late_vs_DINOv2", "rgbd_late_fusion", "dinov2_rgb"),
            ("RGBD_XYZ_vs_DINOv2", "rgbd_xyz_fusion", "dinov2_rgb"),
            ("DINOv2_vs_Blind", "dinov2_rgb", "Blind_Emp"),
            ("DINOv2_vs_CamBayes", "dinov2_rgb", "Camera_Bayes"),
            ("CameraBayes_vs_Blind", "Camera_Bayes", "Blind_Emp"),
            ("CameraOnly_vs_Blind", "camera_only", "Blind_Emp"),
            ("Oracle_vs_PointNet2", "Oracle_Geo", "pointnet2_xyz"),
            ("PN2_vs_FullFrustum", "pointnet2_xyz", "pointnet2_full_frustum"),
            ("PN2_vs_MaskedDINOv2", "pointnet2_xyz", "dinov2_rgb_masked"),
            ("MaskedDINO_vs_DINOv2", "dinov2_rgb_masked", "dinov2_rgb"),
        ]
        contrasts = {}
        print("  >> Key Pre-Registered Contrasts (SafeID pp | Exact-Step AURRC@5% pp | Joint Calib+Test nom1% UR pp):")
        for tag, pa, pb in pair_specs:
            if pa not in id_cache or pb not in id_cache:
                continue
            id_d = asset_clustered_ci(id_cache[pa][5] - id_cache[pb][5], strata=None)
            ood_d = asset_clustered_ci(ood_cache[pa][5] - ood_cache[pb][5], strata=ood_strata)
            id_au = paired_aurrc5_diff_ci(*id_cache[pa][:5], *id_cache[pb][:5], strata=None)
            ood_au = paired_aurrc5_diff_ci(*ood_cache[pa][:5], *ood_cache[pb][:5], strata=ood_strata)
            id_ur = joint_calib_test_ur_diff_ci(cal1_scores[pa], cal1_scores[pb], *id_cache[pa][:5], *id_cache[pb][:5], strata=None, alpha=0.01)
            ood_ur = joint_calib_test_ur_diff_ci(cal1_scores[pa], cal1_scores[pb], *ood_cache[pa][:5], *ood_cache[pb][:5], strata=ood_strata, alpha=0.01)
            contrasts[tag] = {
                "id_safeid_pp": [round(100*x, 2) for x in id_d], "ood_safeid_pp": [round(100*x, 2) for x in ood_d],
                "id_aurrc5_pp": id_au, "ood_aurrc5_pp": ood_au,
                "id_ur1_joint": id_ur, "ood_ur1_joint": ood_ur,
            }
            print(
                f"     {tag:22s} | SafeID ID={100*id_d[0]:+5.2f}[{100*id_d[1]:+5.2f},{100*id_d[2]:+5.2f}] OOD={100*ood_d[0]:+5.2f}[{100*ood_d[1]:+5.2f},{100*ood_d[2]:+5.2f}] | "
                f"AURRC5 ID={id_au[0]:+5.2f}[{id_au[1]:+5.2f},{id_au[2]:+5.2f}] OOD={ood_au[0]:+5.2f}[{ood_au[1]:+5.2f},{ood_au[2]:+5.2f}] | "
                f"nom1%UR ID={id_ur['diff_pp_joint_ci'][0]:+5.1f}[{id_ur['diff_pp_joint_ci'][1]:+5.1f},{id_ur['diff_pp_joint_ci'][2]:+5.1f}] OOD={ood_ur['diff_pp_joint_ci'][0]:+5.1f}[{ood_ur['diff_pp_joint_ci'][1]:+5.1f},{ood_ur['diff_pp_joint_ci'][2]:+5.1f}]"
            )

        if bn == "B_Main_650ms":
            print("\n  >> 5-Way Unconfounded Factorized OOD Attribution (B_Main_650ms):")
            print(f"     {'Prior':22s} | {'App':>6s} | {'Geo':>6s} | {'View':>6s} | {'DNoise':>6s} | {'Comb':>6s}")
            for pn in prior_names:
                sh = b_res[pn]["ood"]["by_ood_shift"]
                print(f"     {pn:22s} | " + " | ".join(f"{100*sh[s]['success']:5.1f}%" for s in OOD_SHIFT_TYPES))

        report["budgets"][bn] = {"results": b_res, "contrasts": contrasts}

    return report, raw_asset_means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout_dir", required=True)
    ap.add_argument("--seeds", default="2026", help="Comma-separated training seeds (e.g. 2026 or 2026,2027,2028)")
    ap.add_argument("--static_seed", type=int, default=2026, help="Seed holding static controls (Blind_Emp, Camera_Bayes, Oracle_Geo)")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    run_conformal_and_aurrc_unit_tests()
    rdir = Path(args.rollout_dir)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    per_seed = {}
    asset_means_by_seed = {}
    for s in seeds:
        rep_s, am_s = analyze_single_seed(rdir, s, args.static_seed)
        per_seed[str(s)] = rep_s
        asset_means_by_seed[s] = am_s

    out_payload = {"version": "vision_v4_astra_sac", "seeds": seeds, "per_seed": per_seed}

    if len(seeds) >= 2:
        d_ood_ref = np.load(rdir / f"rollouts_test_ood_seed{seeds[0]}.npz", allow_pickle=False)
        ood_strata = build_ood_strata(d_ood_ref)
        agg = {}
        print(f"\n{'='*140}\nMULTI-SEED AGGREGATION ({len(seeds)} seeds: {seeds})\n{'='*140}")
        for bn in ["B_Tight_450ms", "B_Main_650ms"]:
            agg[bn] = {"models": {}, "paired_contrasts_pooled": {}}
            common_priors = sorted(set.intersection(*(set(per_seed[str(s)]["budgets"][bn]["results"].keys()) for s in seeds)))
            print(f"\n--- {bn} (Mean +/- SD across {len(seeds)} seeds) ---")
            for pn in common_priors:
                rec = {}
                for tag in ("id", "ood"):
                    vals_s = [per_seed[str(s)]["budgets"][bn]["results"][pn][tag]["success"] for s in seeds]
                    vals_ur = [per_seed[str(s)]["budgets"][bn]["results"][pn][tag]["risk_ctrl_nom1pct"]["unlk_rec"] for s in seeds]
                    vals_f = [per_seed[str(s)]["budgets"][bn]["results"][pn][tag]["risk_ctrl_nom1pct"]["test_fur"] for s in seeds]
                    vals_au = [per_seed[str(s)]["budgets"][bn]["results"][pn][tag]["risk_recall_frontier"]["aurrc_at_5pct"] for s in seeds]
                    rec[tag] = {
                        "safeid_mean": round(float(np.mean(vals_s)), 4), "safeid_sd": round(float(np.std(vals_s, ddof=1)), 4),
                        "nom1_ur_mean": round(float(np.mean(vals_ur)), 4), "nom1_ur_sd": round(float(np.std(vals_ur, ddof=1)), 4),
                        "nom1_tfur_mean": round(float(np.mean(vals_f)), 4), "nom1_tfur_max": round(float(np.max(vals_f)), 4),
                        "aurrc5_mean": round(float(np.mean(vals_au)), 4), "aurrc5_sd": round(float(np.std(vals_au, ddof=1)), 4),
                    }
                agg[bn]["models"][pn] = rec
                print(
                    f"  {pn:20s} | ID: SafeID={100*rec['id']['safeid_mean']:5.2f}±{100*rec['id']['safeid_sd']:4.2f}% UR1={100*rec['id']['nom1_ur_mean']:5.2f}±{100*rec['id']['nom1_ur_sd']:4.2f}% AURRC5={100*rec['id']['aurrc5_mean']:5.2f}% | "
                    f"OOD: SafeID={100*rec['ood']['safeid_mean']:5.2f}±{100*rec['ood']['safeid_sd']:4.2f}% UR1={100*rec['ood']['nom1_ur_mean']:5.2f}±{100*rec['ood']['nom1_ur_sd']:4.2f}% AURRC5={100*rec['ood']['aurrc5_mean']:5.2f}%"
                )
            for tag_c, pa, pb in [
                ("PointNet2_vs_DINOv2", "pointnet2_xyz", "dinov2_rgb"),
                ("PointNet2_vs_Blind", "pointnet2_xyz", "Blind_Emp"),
                ("PointNet2_vs_CamBayes", "pointnet2_xyz", "Camera_Bayes"),
                ("PointNet2_vs_ShufCond", "pointnet2_xyz", "Shuffled_PN2_Cond"),
                ("PointNet2_vs_RGBD_PN2", "pointnet2_xyz", "rgbd_fusion"),
                ("PointNet2_vs_RGBD_Late", "pointnet2_xyz", "rgbd_late_fusion"),
                ("RGBD_PN2_vs_DINOv2", "rgbd_fusion", "dinov2_rgb"),
                ("RGBD_Late_vs_DINOv2", "rgbd_late_fusion", "dinov2_rgb"),
                ("Oracle_vs_PointNet2", "Oracle_Geo", "pointnet2_xyz"),
            ]:
                if pa not in common_priors or pb not in common_priors:
                    continue
                d_id_pool = np.mean([asset_means_by_seed[s][bn]["id"][pa] - asset_means_by_seed[s][bn]["id"][pb] for s in seeds], axis=0)
                d_ood_pool = np.mean([asset_means_by_seed[s][bn]["ood"][pa] - asset_means_by_seed[s][bn]["ood"][pb] for s in seeds], axis=0)
                ci_id = [round(100*x, 2) for x in asset_clustered_ci(d_id_pool, strata=None)]
                ci_ood = [round(100*x, 2) for x in asset_clustered_ci(d_ood_pool, strata=ood_strata)]
                agg[bn]["paired_contrasts_pooled"][tag_c] = {"id_safeid_pp": ci_id, "ood_safeid_pp": ci_ood}
                print(f"  [POOLED 3-SEED] {tag_c:22s} | ID={ci_id[0]:+5.2f}[{ci_id[1]:+5.2f},{ci_id[2]:+5.2f}] | OOD={ci_ood[0]:+5.2f}[{ci_ood[1]:+5.2f},{ci_ood[2]:+5.2f}]")
        out_payload["multiseed_aggregate"] = agg

    out_p = Path(args.out_json); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2))
    print(f"\n[VISION V4 ANALYSIS SAVED] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
