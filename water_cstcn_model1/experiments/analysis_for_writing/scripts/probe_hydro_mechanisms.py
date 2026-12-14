"""Experiment 2: Internal hydrological mechanism probes on the locked main model
(checkpoints/12.checkpoint, 1.36M params) over all 3,207 test wells (2013-2022).
Pure inference (zero retraining):
  1. s_slow (128-d): cross-period well identity consistency (2013-2017 vs 2018-2022)
     + 5-fold CV linear probes predicting unobserved aquifer properties.
  2. branch_gate (11 x 12): horizon-wise physical specialization across fast vs slow wells.
  3. var_gate (5 x 15): meteorological channel specialization across elevation & depth regimes.
"""
import json
import sys
import time
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

from data_provider.data_loader import FEATURES, GroundwaterData, WindowDataset
from utils.tools import load_experiment_model, log

OUT_ROOT = PROJECT / "experiments" / "analysis_for_writing"
TAB_DIR = OUT_ROOT / "tables"
FIG_DIR = OUT_ROOT / "figures"
STATIC_CSV = PROJECT / "data" / "GEMS-GER" / "static" / "static_features_MW_1toMW_3207.csv"
MET_NAMES = FEATURES[:-1]  # 15 meteorological drivers


def compute_train_hydro_signatures(data):
    n_train = int(data.train_mask.sum())
    t = np.arange(n_train, dtype=np.float64)
    X_harm = np.column_stack([
        np.ones(n_train),
        np.cos(2 * np.pi * t / 52.0),
        np.sin(2 * np.pi * t / 52.0),
        np.cos(4 * np.pi * t / 52.0),
        np.sin(4 * np.pi * t / 52.0),
    ])
    XtX_inv_Xt = np.linalg.pinv(X_harm)
    acf12 = np.full(3207, np.nan, dtype=np.float64)
    seas_r2 = np.full(3207, np.nan, dtype=np.float64)
    for w in range(3207):
        y = data.gwl[w, :n_train].astype(np.float64)
        y0, y1 = y[:-12], y[12:]
        if y0.std() > 0 and y1.std() > 0:
            acf12[w] = np.corrcoef(y0, y1)[0, 1]
        yc = y - y.mean()
        denom = np.dot(yc, yc)
        if denom > 0:
            yhat = X_harm @ (XtX_inv_Xt @ y)
            seas_r2[w] = float(np.clip(1.0 - np.dot(y - yhat, y - yhat) / denom, 0.0, 1.0))
    return acf12, seas_r2


@torch.inference_mode()
def extract_internals(model, data, device, batch_size=512):
    """Exact forward extraction of s_slow, branch_gate (11x12), and var_gate (5x15) on all 510 test origins."""
    ds = WindowDataset(data, "test")
    origins = ds.origins
    n_origins = len(origins)  # 510
    first_tgt = data.dates[origins + 1]
    last_tgt = data.dates[origins + 12]
    early_mask = last_tgt <= np.datetime64("2017-12-31")
    late_mask = first_tgt >= np.datetime64("2018-01-01")
    early_idx = np.where(early_mask)[0]
    late_idx = np.where(late_mask)[0]

    s_full = np.empty((3207, 128), dtype=np.float64)
    s_early = np.empty((3207, 128), dtype=np.float64)
    s_late = np.empty((3207, 128), dtype=np.float64)
    bg_full = np.empty((3207, 11, 12), dtype=np.float64)
    vg_full = np.empty((3207, 5, 15), dtype=np.float64)  # 4 CFD scales [13,4,2,1] + 1 Fourier

    t0 = time.perf_counter()
    for w in range(3207):
        s_acc = np.empty((n_origins, 128), dtype=np.float32)
        bg_sum = np.zeros((11, 12), dtype=np.float64)
        vg_sum = np.zeros((5, 15), dtype=np.float64)

        for first in range(0, n_origins, batch_size):
            end = min(first + batch_size, n_origins)
            idx = w * n_origins + np.arange(first, end)
            x, _, _ = ds[idx]
            x = x.to(device)

            # Replicate exact forward up to s_slow, branch_gate, and var_gates
            last_gwl_z = x[:, -1:, -1:]
            x_norm, gwl_mean, gwl_std = model.revin.normalize(x)
            met_raw = x_norm[:, :, :-1]
            gwl_norm = x_norm[:, :, -1:]
            met_mean = met_raw.mean(dim=1, keepdim=True)
            met_std = torch.sqrt(met_raw.var(dim=1, keepdim=True, unbiased=False) + 1e-4)
            met_local = (met_raw - met_mean) / met_std
            met_anom = torch.tanh(met_mean.squeeze(1) / 2.0)

            s_local, _ = model.coupled_tcn(gwl_norm, met_local)
            mean_regime = torch.tanh(gwl_mean.squeeze(-1) / 2.0)
            last_regime = torch.tanh(last_gwl_z.squeeze(-1) / 2.0)
            storage_in = torch.cat([mean_regime, last_regime, met_anom], dim=-1)
            s_slow = model.slow_norm(s_local + model.storage_mlp(storage_in))

            gates = torch.sigmoid(model.branch_gate(s_slow)).view(x.shape[0], 11, 12)
            vg_list = [torch.sigmoid(blk.var_gate(s_slow)) for blk in model.scale_blocks]
            vg_list.append(torch.sigmoid(model.spectral_branch.met_var_gate(s_slow)))
            vg = torch.stack(vg_list, dim=1)  # (B, 5, 15)

            s_acc[first:end] = s_slow.cpu().numpy()
            bg_sum += gates.sum(dim=0).cpu().numpy().astype(np.float64)
            vg_sum += vg.sum(dim=0).cpu().numpy().astype(np.float64)

        s_full[w] = s_acc.mean(axis=0, dtype=np.float64)
        s_early[w] = s_acc[early_idx].mean(axis=0, dtype=np.float64)
        s_late[w] = s_acc[late_idx].mean(axis=0, dtype=np.float64)
        bg_full[w] = bg_sum / n_origins
        vg_full[w] = vg_sum / n_origins
        if (w + 1) % 800 == 0:
            log(f"Probe extraction: {w + 1}/3207 wells, elapsed={time.perf_counter() - t0:.1f}s")

    log(f"Probe extraction DONE in {time.perf_counter() - t0:.1f}s")
    return s_full, s_early, s_late, bg_full, vg_full


def evaluate_swell_probes(s_full, s_early, s_late, static_df, acf12, seas_r2):
    # 1. Cross-period identity consistency (2013-2017 vs 2018-2022)
    e_norm = s_early / np.linalg.norm(s_early, axis=1, keepdims=True)
    l_norm = s_late / np.linalg.norm(s_late, axis=1, keepdims=True)
    sim_mat = e_norm @ l_norm.T  # (3207, 3207)
    within_sim = np.diag(sim_mat)
    # Sample off-diagonal between-well similarities cleanly
    rng = np.random.default_rng(2024)
    off_i = rng.integers(0, 3207, size=50000)
    off_j = rng.integers(0, 3207, size=50000)
    keep = off_i != off_j
    between_sim = sim_mat[off_i[keep], off_j[keep]]

    ranks = (sim_mat >= within_sim[:, None]).sum(axis=1)  # 1 = exact top-1 match
    top1 = float(np.mean(ranks == 1) * 100.0)
    top10 = float(np.mean(ranks <= 10) * 100.0)
    top1pct = float(np.mean(ranks <= 32) * 100.0)
    med_rank = float(np.median(ranks))
    u_stat, u_p = stats.mannwhitneyu(within_sim, between_sim, alternative="greater")

    log(
        f"s_slow Identity Consistency (2013-17 vs 2018-22, no well_id): "
        f"within_cos_med={np.median(within_sim):.4f} vs between_cos_med={np.median(between_sim):.4f} "
        f"(MWU p={u_p:.2e}) | Top-1={top1:.1f}%, Top-10={top10:.1f}%, Top-1%={top1pct:.1f}%, MedRank={med_rank:.1f}/3207"
    )

    # 2. 5-fold CV linear probes from s_full -> real physical/hydrogeological properties
    probe_rows = [{
        "target": "CrossPeriod_Identity_Cosine",
        "task": "identity_consistency",
        "n_valid": 3207,
        "score_name": "median_within_vs_between",
        "score_value": float(np.median(within_sim)),
        "baseline_or_aux": float(np.median(between_sim)),
        "extra_note": f"Top1={top1:.1f}%,Top10={top10:.1f}%,Top1pct={top1pct:.1f}%,MedRank={med_rank:.1f}",
    }]

    reg_targets = [
        ("Memory_ACF12",        acf12),
        ("Seasonality_R2",      seas_r2),
        ("log1p_Well_Depth",    np.log1p(np.clip(pd.to_numeric(static_df["Depth"], errors="coerce").to_numpy(), 0, None))),
        ("Elevation_m",         pd.to_numeric(static_df["Elevation"], errors="coerce").to_numpy()),
        ("Recharge_GWN1000_GR", pd.to_numeric(static_df["GWN1000_GR"], errors="coerce").to_numpy()),
        ("Permeability_HUEK_K", pd.to_numeric(static_df["HUEK250_K"], errors="coerce").to_numpy()),
    ]
    kf = KFold(n_splits=5, shuffle=True, random_state=2024)
    for tname, y_raw in reg_targets:
        valid = np.isfinite(y_raw)
        X_v, y_v = s_full[valid], y_raw[valid]
        preds = np.empty_like(y_v)
        for tr, te in kf.split(X_v):
            pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
            pipe.fit(X_v[tr], y_v[tr])
            preds[te] = pipe.predict(X_v[te])
        r2 = float(r2_score(y_v, preds))
        rho, sp_p = stats.spearmanr(y_v, preds)
        probe_rows.append({
            "target": tname,
            "task": "regression_5fold_ridge",
            "n_valid": int(valid.sum()),
            "score_name": "CV_R2",
            "score_value": r2,
            "baseline_or_aux": float(rho),
            "extra_note": f"Spearman_r={rho:.4f},p={sp_p:.2e}",
        })

    # Binary classification probes: Confined vs Unconfined, Porous vs Non-Porous
    pre = static_df["PreState"].fillna("").astype(str).str.lower()
    aq = static_df["AquiferMed"].fillna("").astype(str)
    cls_targets = [
        ("Confined_vs_Unconfined", pre.isin(["confined", "unconfined"]).to_numpy(), pre.eq("confined").to_numpy().astype(int)),
        ("Porous_vs_NonPorous",    aq.ne("").to_numpy(), aq.eq("Porous").to_numpy().astype(int)),
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2024)
    for tname, valid, y_bin in cls_targets:
        X_v, y_v = s_full[valid], y_bin[valid]
        probs = np.empty(len(y_v), dtype=np.float64)
        for tr, te in skf.split(X_v, y_v):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
            pipe.fit(X_v[tr], y_v[tr])
            probs[te] = pipe.predict_proba(X_v[te])[:, 1]
        auc = float(roc_auc_score(y_v, probs))
        probe_rows.append({
            "target": tname,
            "task": "classification_5fold_logreg",
            "n_valid": int(valid.sum()),
            "score_name": "CV_ROC_AUC",
            "score_value": auc,
            "baseline_or_aux": 0.5,
            "extra_note": f"pos_rate={y_v.mean():.3f}",
        })

    df_probe = pd.DataFrame(probe_rows)
    df_probe.to_csv(TAB_DIR / "probe_swell_identity_and_attributes.csv", index=False)
    log("\n=== TABLE 4: s_slow IDENTITY CONSISTENCY & HYDROGEOLOGICAL LINEAR PROBES ===")
    log("\n" + df_probe.to_string(index=False))
    return df_probe, within_sim, between_sim


def evaluate_gates(bg_full, vg_full, static_df, acf12):
    # 11 components order in FirstPrinciplesHydroNet:
    # mem: [scale13(0), scale4(1), scale2(2), scale1(3), spec_mem(4)]
    # met: [scale13(5), scale4(6), scale2(7), scale1(8), spec_met(9)]
    # tcn: [delta_tcn(10)]
    q1_a, q2_a = np.nanpercentile(acf12, [33.3, 66.7])
    fast_mask = acf12 <= q1_a
    slow_mask = acf12 >= q2_a

    # Group into 4 clean physical families + individual channels
    families = {
        "TCN_Impulse":        [10],
        "Fine_CFD_1w2w":      [2, 3, 7, 8],
        "Coarse_CFD_4w13w":   [0, 1, 5, 6],
        "Pure_Fourier_K2":    [4, 9],
    }
    bg_rows = []
    for fam, idxs in families.items():
        fam_vals = bg_full[:, idxs, :].mean(axis=1)  # (3207, 12)
        for h in range(12):
            v_fast = fam_vals[fast_mask, h]
            v_slow = fam_vals[slow_mask, h]
            _, p_val = stats.mannwhitneyu(v_fast, v_slow, alternative="two-sided")
            bg_rows.append({
                "branch_family": fam,
                "lead_week": h + 1,
                "all_mean": float(fam_vals[:, h].mean()),
                "fast_wells_mean": float(v_fast.mean()),
                "slow_wells_mean": float(v_slow.mean()),
                "diff_slow_minus_fast": float(v_slow.mean() - v_fast.mean()),
                "mwu_p_value": float(p_val),
            })
    df_bg = pd.DataFrame(bg_rows)
    df_bg.to_csv(TAB_DIR / "probe_branch_gate_by_regime.csv", index=False)
    log("\n=== TABLE 5: branch_gate MEAN WEIGHTS AT LEAD 1 vs LEAD 12 (Fast vs Slow Wells) ===")
    log("\n" + df_bg[df_bg["lead_week"].isin([1, 6, 12])].to_string(index=False))

    # var_gate averaged across the 5 exogenous pathways (4 CFD + Fourier): (3207, 15)
    vg_mean = vg_full.mean(axis=1)  # (3207, 15)
    elev = pd.to_numeric(static_df["Elevation"], errors="coerce").to_numpy()
    depth = pd.to_numeric(static_df["Depth"], errors="coerce").to_numpy()
    e_lo, e_hi = np.nanpercentile(elev, [20, 80])
    d_lo, d_hi = np.nanpercentile(depth, [25, 75])
    high_elev = elev >= e_hi
    low_elev = elev <= e_lo
    shallow = depth <= d_lo
    deep = depth >= d_hi

    vg_rows = []
    for j, cname in enumerate(MET_NAMES):
        v = vg_mean[:, j]
        _, p_el = stats.mannwhitneyu(v[high_elev], v[low_elev], alternative="two-sided")
        _, p_dp = stats.mannwhitneyu(v[shallow], v[deep], alternative="two-sided")
        vg_rows.append({
            "met_variable": cname,
            "all_mean_gate": float(v.mean()),
            "high_elev_top20": float(v[high_elev].mean()),
            "low_elev_bot20": float(v[low_elev].mean()),
            "diff_high_minus_low_elev": float(v[high_elev].mean() - v[low_elev].mean()),
            "elev_mwu_p": float(p_el),
            "shallow_bot25": float(v[shallow].mean()),
            "deep_top25": float(v[deep].mean()),
            "diff_shallow_minus_deep": float(v[shallow].mean() - v[deep].mean()),
            "depth_mwu_p": float(p_dp),
        })
    df_vg = pd.DataFrame(vg_rows)
    df_vg.to_csv(TAB_DIR / "probe_var_gate_by_elevation_and_depth.csv", index=False)
    log("\n=== TABLE 6: var_gate METEOROLOGICAL CHANNEL SPECIALIZATION (Elevation & Depth) ===")
    log("\n" + df_vg.to_string(index=False))
    return df_bg, df_vg


def make_probe_figures(df_probe, within_sim, between_sim, df_bg, df_vg):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

    # ---- Figure 3: s_slow cross-period identity + hydrogeological probes ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    bins = np.linspace(-0.2, 1.0, 50)
    ax1.hist(between_sim, bins=bins, density=True, alpha=0.55, color="#64748b", label=f"Between-Well (Med={np.median(between_sim):.3f})")
    ax1.hist(within_sim, bins=bins, density=True, alpha=0.72, color="#0f766e", label=f"Same-Well Cross-Period (Med={np.median(within_sim):.3f})")
    ax1.axvline(np.median(between_sim), color="#334155", ls="--", lw=1.4)
    ax1.axvline(np.median(within_sim), color="#065f46", ls="--", lw=1.4)
    ax1.set_xlabel("Cosine Similarity of Learned Aquifer State $s_{\\mathrm{well}}$ (2013–2017 vs. 2018–2022)")
    ax1.set_ylabel("Density")
    ax1.set_title("(a) Unsupervised Well-Identity Persistence (No well_id Input)")
    ax1.legend(frameon=True, facecolor="white", loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.3)

    sub_p = df_probe[df_probe["task"] != "identity_consistency"].copy()
    labels_map = {
        "Memory_ACF12": "Memory (ACF-12w) [R²]",
        "Seasonality_R2": "Seasonality Strength [R²]",
        "log1p_Well_Depth": "log(Well Depth) [R²]",
        "Elevation_m": "Elevation [R²]",
        "Recharge_GWN1000_GR": "Mean Recharge [R²]",
        "Permeability_HUEK_K": "Permeability Class [R²]",
        "Confined_vs_Unconfined": "Confined vs. Unconfined [AUC]",
        "Porous_vs_NonPorous": "Porous vs. Non-Porous [AUC]",
    }
    sub_p["pretty"] = sub_p["target"].map(labels_map)
    colors = ["#0f766e" if t == "regression_5fold_ridge" else "#2563eb" for t in sub_p["task"]]
    y_pos = np.arange(len(sub_p))
    bars = ax2.barh(y_pos, sub_p["score_value"], color=colors, alpha=0.88)
    for bar, val in zip(bars, sub_p["score_value"]):
        ax2.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sub_p["pretty"])
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.05)
    ax2.set_xlabel("5-Fold Cross-Validated Linear Probe Score (R² or ROC-AUC)")
    ax2.set_title("(b) Unobserved Hydrogeological Properties Encoded in $s_{\\mathrm{well}}$")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_swell_identity_and_probes.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: branch_gate Lead 1..12 specialization + var_gate elevation contrast ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    fam_colors = {
        "TCN_Impulse": "#dc2626",
        "Fine_CFD_1w2w": "#d97706",
        "Coarse_CFD_4w13w": "#2563eb",
        "Pure_Fourier_K2": "#0f766e",
    }
    fam_pretty = {
        "TCN_Impulse": "TCN Impulse",
        "Fine_CFD_1w2w": "Fine CFD (1w, 2w)",
        "Coarse_CFD_4w13w": "Coarse CFD (4w, 13w)",
        "Pure_Fourier_K2": "Pure Fourier (K=2)",
    }
    for fam, col in fam_colors.items():
        d = df_bg[df_bg["branch_family"] == fam].sort_values("lead_week")
        ax1.plot(d["lead_week"], d["fast_wells_mean"], color=col, lw=2.0, ls="-", marker="o", ms=3.5, label=f"{fam_pretty[fam]} (Fast)")
        ax1.plot(d["lead_week"], d["slow_wells_mean"], color=col, lw=2.0, ls="--", marker="^", ms=3.5, alpha=0.8, label=f"{fam_pretty[fam]} (Slow)")
    ax1.set_xticks(range(1, 13))
    ax1.set_xlabel("Forecast Lead Time (Weeks)")
    ax1.set_ylabel("Mean Branch Gate Weight (Sigmoid)")
    ax1.set_title("(a) Branch Gate Specialization: Fast vs. Slow-Memory Wells")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(ncol=2, fontsize=7.5, frameon=True, facecolor="white", loc="best")

    # Panel (b): var_gate elevation contrast (High Elev Top 20% - Low Elev Bot 20%)
    df_s = df_vg.sort_values("diff_high_minus_low_elev")
    yv = np.arange(len(df_s))
    cols_v = ["#2563eb" if x > 0 else "#ea580c" for x in df_s["diff_high_minus_low_elev"]]
    ax2.barh(yv, df_s["diff_high_minus_low_elev"], color=cols_v, alpha=0.88)
    ax2.axvline(0.0, color="#334155", lw=1.0)
    ax2.set_yticks(yv)
    ax2.set_yticklabels(df_s["met_variable"], fontsize=8.5)
    ax2.set_xlabel("Δ var_gate Weight (High-Elevation Top 20% − Lowland Bottom 20%)")
    ax2.set_title("(b) Meteorological Variable Gate Shift with Elevation")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_gate_physical_specialization.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    started = time.perf_counter()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"EXP2_START device={device}")
    data = GroundwaterData(log)
    acf12, seas_r2 = compute_train_hydro_signatures(data)

    static_df = pd.read_csv(STATIC_CSV).set_index("MW_ID").loc[data.ids].reset_index()

    ckpt = torch.load(PROJECT / "checkpoints/12.checkpoint", map_location="cpu", weights_only=False)
    cfg = types.SimpleNamespace(**ckpt["model_config"])
    model, _ = load_experiment_model(PROJECT / "models", cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()

    s_full, s_early, s_late, bg_full, vg_full = extract_internals(model, data, device, batch_size=512)
    df_probe, within_sim, between_sim = evaluate_swell_probes(s_full, s_early, s_late, static_df, acf12, seas_r2)
    df_bg, df_vg = evaluate_gates(bg_full, vg_full, static_df, acf12)
    make_probe_figures(df_probe, within_sim, between_sim, df_bg, df_vg)
    log(json.dumps({"status": "EXP2_COMPLETE", "total_seconds": time.perf_counter() - started}))


if __name__ == "__main__":
    main()
