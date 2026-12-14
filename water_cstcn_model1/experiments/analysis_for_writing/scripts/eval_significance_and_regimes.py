"""Experiment 1: Statistical significance tests, 2018-2022 extreme drought regime split,
Lead-1..12 decay curves, and post-hoc hydrogeological/spatial breakdown on GEMS-GER Test
(2013-2022, 3,207 wells). Pure inference on existing best checkpoints (zero retraining).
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
import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

from baseline.utils.tools import build_model as build_baseline_model
from data_provider.data_loader import GroundwaterData, WindowDataset
from utils.metrics import score_pair
from utils.tools import load_experiment_model, log

OUT_ROOT = PROJECT / "experiments" / "analysis_for_writing"
TAB_DIR = OUT_ROOT / "tables"
FIG_DIR = OUT_ROOT / "figures"
STATIC_CSV = PROJECT / "data" / "GEMS-GER" / "static" / "static_features_MW_1toMW_3207.csv"


def load_self_model(exp_dir_rel, ckpt_rel, device):
    ckpt = torch.load(PROJECT / ckpt_rel, map_location="cpu", weights_only=False)
    cfg = types.SimpleNamespace(**ckpt["model_config"])
    model, _ = load_experiment_model(PROJECT / exp_dir_rel, cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt


def load_base_model(ckpt_rel, device):
    ckpt = torch.load(PROJECT / ckpt_rel, map_location="cpu", weights_only=False)
    cfg = types.SimpleNamespace(**ckpt["model_config"])
    model, _ = build_baseline_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt


def compute_train_acf12_and_seasonality(data):
    """Compute training-period (1991-2007) lag-12 autocorrelation and annual harmonic R2 per well."""
    n_train = int(data.train_mask.sum())  # 887 weeks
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
        s0, s1 = y0.std(), y1.std()
        if s0 > 0 and s1 > 0:
            acf12[w] = np.corrcoef(y0, y1)[0, 1]
        yc = y - y.mean()
        denom = np.dot(yc, yc)
        if denom > 0:
            beta = XtX_inv_Xt @ y
            yhat = X_harm @ beta
            seas_r2[w] = float(np.clip(1.0 - np.dot(y - yhat, y - yhat) / denom, 0.0, 1.0))
    return acf12, seas_r2


def eval_model_all_regimes(model, is_baseline, data, device, batch_size=512):
    """Evaluate one model across all 3,207 test wells: full, normal (2013-2017), drought (2018-2022), leads 1-12."""
    ds = WindowDataset(data, "test")
    origins = ds.origins
    n_origins = len(origins)  # 510
    first_tgt_dates = data.dates[origins + 1]
    last_tgt_dates = data.dates[origins + 12]
    normal_mask = last_tgt_dates <= np.datetime64("2017-12-31")
    drought_mask = first_tgt_dates >= np.datetime64("2018-01-01")

    # Output arrays: (3207, 4) for joint12 full/normal/drought; (3207, 12, 4) for leads 1..12
    j12_full = np.empty((3207, 4), dtype=np.float64)
    j12_norm = np.empty((3207, 4), dtype=np.float64)
    j12_drgt = np.empty((3207, 4), dtype=np.float64)
    leads = np.empty((3207, 12, 4), dtype=np.float64)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for w in range(3207):
            truth = data.gwl[w, origins[:, None] + np.arange(1, 13)[None, :]]
            pred = np.empty((n_origins, 12), dtype=np.float64)
            for first in range(0, n_origins, batch_size):
                end = min(first + batch_size, n_origins)
                idx = w * n_origins + np.arange(first, end)
                x, _, meta = ds[idx]
                x_dev = x.to(device)
                if is_baseline:
                    out = model(x_dev, meta[:, 0].to(device))
                else:
                    out = model(x_dev)
                pred[first:end] = out[:, :, 0].cpu().numpy().astype(np.float64) * data.scale[w, -1] + data.mean[w, -1]

            j12_full[w] = score_pair(truth, pred)
            j12_norm[w] = score_pair(truth[normal_mask], pred[normal_mask])
            j12_drgt[w] = score_pair(truth[drought_mask], pred[drought_mask])
            for h in range(12):
                leads[w, h] = score_pair(truth[:, h], pred[:, h])
    elapsed = time.perf_counter() - t0
    return {
        "j12_full": j12_full,
        "j12_norm": j12_norm,
        "j12_drgt": j12_drgt,
        "leads": leads,
        "n_normal_origins": int(normal_mask.sum()),
        "n_drought_origins": int(drought_mask.sum()),
        "seconds": elapsed,
    }


def make_figures(all_res, static_df, acf12):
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

    # ---- Figure 1: Lead-1..12 Med NSE + Normal vs Drought Regime ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    palette = {
        "Main": "#0f766e",
        "w/o DualNorm": "#d97706",
        "ModernTCN": "#2563eb",
        "NHITS": "#7c3aed",
        "XLinear": "#db2777",
        "GlobalLSTM": "#64748b",
        "HydroLSTM": "#94a3b8",
    }
    styles = {
        "Main": dict(lw=2.5, marker="o", ms=5.5, zorder=10),
        "w/o DualNorm": dict(lw=1.8, ls="--", marker="s", ms=4.2),
        "ModernTCN": dict(lw=1.9, marker="^", ms=4.5),
        "NHITS": dict(lw=1.7, marker="D", ms=4.0),
        "XLinear": dict(lw=1.6, marker="v", ms=4.0),
        "GlobalLSTM": dict(lw=1.5, ls=":", marker="x", ms=4.5),
        "HydroLSTM": dict(lw=1.5, ls="-.", marker="+", ms=5.0),
    }
    x_leads = np.arange(1, 13)
    for mname in ["Main", "w/o DualNorm", "ModernTCN", "NHITS", "XLinear", "GlobalLSTM", "HydroLSTM"]:
        med_l = np.nanmedian(all_res[mname]["leads"][:, :, 0], axis=0)
        ax1.plot(x_leads, med_l, label=mname, color=palette[mname], **styles[mname])
    ax1.set_xticks(x_leads)
    ax1.set_xlabel("Forecast Lead Time (Weeks)")
    ax1.set_ylabel("Median NSE across 3,207 Wells")
    ax1.set_title("(a) Individual Lead-Time Forecast Skill (Lead 1–12)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    # Panel (b): Normal (2013-2017) vs Extreme Drought (2018-2022) Med NSE & P5 NSE
    models_bar = ["Main", "w/o DualNorm", "ModernTCN", "NHITS", "XLinear", "GlobalLSTM", "HydroLSTM"]
    x_pos = np.arange(len(models_bar))
    w_bar = 0.36
    norm_meds = [float(np.nanmedian(all_res[m]["j12_norm"][:, 0])) for m in models_bar]
    drgt_meds = [float(np.nanmedian(all_res[m]["j12_drgt"][:, 0])) for m in models_bar]
    b1 = ax2.bar(x_pos - w_bar / 2, norm_meds, w_bar, label="Normal (2013–2017)", color="#3b82f6", alpha=0.85)
    b2 = ax2.bar(x_pos + w_bar / 2, drgt_meds, w_bar, label="Extreme Drought (2018–2022)", color="#ea580c", alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(models_bar, rotation=22, ha="right")
    ax2.set_ylim(0.40, 0.78)
    ax2.set_ylabel("Joint-12 Median NSE")
    ax2.set_title("(b) Normal vs. Extreme Drought Period Generalization")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", loc="upper right")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_lead_curves_and_drought.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Spatial map of Germany (Main NSE & delta vs ModernTCN) + Hydrogeology breakdown ----
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    east = static_df["Easting (EPSG:3035)"].to_numpy(dtype=np.float64) / 1e3
    north = static_df["Northing (EPSG:3035)"].to_numpy(dtype=np.float64) / 1e3
    main_nse = all_res["Main"]["j12_full"][:, 0]
    mtcn_nse = all_res["ModernTCN"]["j12_full"][:, 0]
    delta_nse = main_nse - mtcn_nse

    sc0 = axes[0].scatter(east, north, c=np.clip(main_nse, 0.0, 1.0), cmap="viridis", s=5, alpha=0.85, linewidths=0)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("Easting (km, EPSG:3035)")
    axes[0].set_ylabel("Northing (km, EPSG:3035)")
    axes[0].set_title("(a) Main Model Joint-12 NSE (3,207 Wells)")
    cb0 = fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.03)
    cb0.set_label("NSE (clipped [0, 1])")

    sc1 = axes[1].scatter(east, north, c=np.clip(delta_nse, -0.15, 0.15), cmap="RdBu", s=5, alpha=0.85, linewidths=0)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_xlabel("Easting (km, EPSG:3035)")
    axes[1].set_ylabel("")
    win_pct = float(np.mean(delta_nse > 0) * 100.0)
    axes[1].set_title(f"(b) ΔNSE: Main − ModernTCN (Win {win_pct:.1f}%)")
    cb1 = fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.03)
    cb1.set_label("ΔNSE (clipped ±0.15)")

    # Panel (c): Hydrogeological subgroup comparison (Main vs ModernTCN vs NHITS vs GlobalLSTM)
    pre = static_df["PreState"].fillna("Unknown").astype(str).str.lower()
    depth = pd.to_numeric(static_df["Depth"], errors="coerce").to_numpy()
    q1_d, q2_d = np.nanpercentile(depth, [33.3, 66.7])
    q1_a, q2_a = np.nanpercentile(acf12, [33.3, 66.7])
    groups = [
        ("Unconfined", pre.eq("unconfined").to_numpy()),
        ("Confined", pre.eq("confined").to_numpy()),
        ("Shallow\n(Depth T1)", depth <= q1_d),
        ("Deep\n(Depth T3)", depth >= q2_d),
        ("Fast Mem\n(ACF12 T1)", acf12 <= q1_a),
        ("Slow Mem\n(ACF12 T3)", acf12 >= q2_a),
    ]
    gx = np.arange(len(groups))
    bw = 0.20
    for idx_m, (mname, col) in enumerate([("Main", "#0f766e"), ("ModernTCN", "#2563eb"), ("NHITS", "#7c3aed"), ("GlobalLSTM", "#64748b")]):
        vals = [float(np.nanmedian(all_res[mname]["j12_full"][mask, 0])) for _, mask in groups]
        axes[2].bar(gx + (idx_m - 1.5) * bw, vals, bw, label=mname, color=col, alpha=0.9)
    axes[2].set_xticks(gx)
    axes[2].set_xticklabels([g[0] for g in groups], fontsize=8.5)
    axes[2].set_ylim(0.32, 0.99)
    axes[2].set_ylabel("Joint-12 Median NSE")
    axes[2].set_title("(c) Post-Hoc Hydrogeological Subgroup Skill")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(frameon=True, facecolor="white", loc="upper center", ncol=2, fontsize=8.0)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_spatial_and_regime_breakdown.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    started = time.perf_counter()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"EXP1_START device={device}")
    data = GroundwaterData(log)
    acf12, seas_r2 = compute_train_acf12_and_seasonality(data)

    static_df = pd.read_csv(STATIC_CSV)
    # Align strictly to data.ids (MW_1 .. MW_3207)
    static_df = static_df.set_index("MW_ID").loc[data.ids].reset_index()
    assert len(static_df) == 3207 and list(static_df["MW_ID"]) == data.ids

    model_specs = [
        ("Main",         False, "models", "checkpoints/12.checkpoint"),
        ("w/o DualNorm", False, "models", "experiments/ablation_for_writing/checkpoints/12_no_dualnorm.checkpoint"),
        ("ModernTCN",    True,  None,     "baseline/ModernTCN/checkpoints/12.checkpoint"),
        ("NHITS",        True,  None,     "baseline/NHITS/checkpoints/12.checkpoint"),
        ("XLinear",      True,  None,     "baseline/XLinear/checkpoints/12.checkpoint"),
        ("GlobalLSTM",   True,  None,     "baseline/GlobalLSTM/checkpoints/12.checkpoint"),
        ("HydroLSTM",    True,  None,     "baseline/HydroLSTM/checkpoints/12.checkpoint"),
    ]

    all_res = {}
    for mname, is_base, exp_rel, ckpt_rel in model_specs:
        log(f"Evaluating {mname} from {ckpt_rel} ...")
        if is_base:
            model, _ = load_base_model(ckpt_rel, device)
        else:
            model, _ = load_self_model(exp_rel, ckpt_rel, device)
        res = eval_model_all_regimes(model, is_base, data, device, batch_size=512)
        all_res[mname] = res
        med_f = float(np.nanmedian(res["j12_full"][:, 0]))
        mean_f = float(np.nanmean(res["j12_full"][:, 0]))
        med_l12 = float(np.nanmedian(res["leads"][:, 11, 0]))
        med_n = float(np.nanmedian(res["j12_norm"][:, 0]))
        med_d = float(np.nanmedian(res["j12_drgt"][:, 0]))
        log(
            f"  DONE {mname:<14s} ({res['seconds']:.1f}s) | Full Med={med_f:.4f} Mean={mean_f:.4f} L12={med_l12:.4f} "
            f"| Normal(2013-17) Med={med_n:.4f} | Drought(2018-22) Med={med_d:.4f}"
        )
        del model
        torch.cuda.empty_cache()

    # Sanity check exact reproduction of locked Main model
    assert abs(float(np.nanmedian(all_res["Main"]["j12_full"][:, 0])) - 0.72934303) < 2e-4

    # 1. Paired Wilcoxon signed-rank tests (Main vs each comparator)
    sig_rows = []
    metric_defs = [
        ("Joint12_NSE",   lambda r: r["j12_full"][:, 0], True),
        ("Joint12_RMSE",  lambda r: r["j12_full"][:, 2], False),
        ("Joint12_R2",    lambda r: r["j12_full"][:, 3], True),
        ("Lead12_NSE",    lambda r: r["leads"][:, 11, 0], True),
        ("Drought18_22_NSE", lambda r: r["j12_drgt"][:, 0], True),
    ]
    for comp in ["ModernTCN", "NHITS", "XLinear", "GlobalLSTM", "HydroLSTM", "w/o DualNorm"]:
        for m_label, getter, higher_better in metric_defs:
            a = getter(all_res["Main"])
            b = getter(all_res[comp])
            valid = np.isfinite(a) & np.isfinite(b)
            diff = (a[valid] - b[valid]) if higher_better else (b[valid] - a[valid])
            stat_w, p_val = stats.wilcoxon(diff, alternative="two-sided")
            sig_rows.append({
                "comparator": comp,
                "metric": m_label,
                "n_valid_wells": int(valid.sum()),
                "main_median": float(np.nanmedian(a)),
                "comp_median": float(np.nanmedian(b)),
                "delta_median": float(np.nanmedian(a) - np.nanmedian(b)),
                "delta_mean": float(np.nanmean(a) - np.nanmean(b)),
                "main_win_rate_pct": float(np.mean(diff > 0) * 100.0),
                "wilcoxon_stat": float(stat_w),
                "wilcoxon_p_value": float(p_val),
            })
    df_sig = pd.DataFrame(sig_rows)
    df_sig.to_csv(TAB_DIR / "paired_significance_tests.csv", index=False)
    log("\n=== TABLE 1: PAIRED WILCOXON SIGNIFICANCE TESTS (Main vs Comparators) ===")
    log("\n" + df_sig.to_string(index=False))

    # 2. Full vs Normal (2013-2017) vs Extreme Drought (2018-2022)
    regime_rows = []
    for mname in all_res:
        for period, key in [("Full_2013_2022", "j12_full"), ("Normal_2013_2017", "j12_norm"), ("Drought_2018_2022", "j12_drgt")]:
            arr = all_res[mname][key]
            nse = arr[:, 0]
            regime_rows.append({
                "model": mname,
                "period": period,
                "med_NSE": float(np.nanmedian(nse)),
                "mean_NSE": float(np.nanmean(nse)),
                "p5_NSE": float(np.nanpercentile(nse, 5)),
                "p1_NSE": float(np.nanpercentile(nse, 1)),
                "min_NSE": float(np.nanmin(nse)),
                "pct_NSE_gt_0.5": float(np.nanmean(nse > 0.5) * 100.0),
                "pct_NSE_lt_0": float(np.nanmean(nse < 0.0) * 100.0),
                "med_MAE": float(np.nanmedian(arr[:, 1])),
                "mean_MAE": float(np.nanmean(arr[:, 1])),
                "med_RMSE": float(np.nanmedian(arr[:, 2])),
                "mean_RMSE": float(np.nanmean(arr[:, 2])),
                "med_R2": float(np.nanmedian(arr[:, 3])),
            })
    df_reg = pd.DataFrame(regime_rows)
    df_reg.to_csv(TAB_DIR / "drought_vs_normal_summary.csv", index=False)
    log("\n=== TABLE 2: NORMAL (2013-2017) VS EXTREME DROUGHT (2018-2022) SUMMARY ===")
    log("\n" + df_reg[df_reg["period"] != "Full_2013_2022"].to_string(index=False))

    # 3. Lead 1..12 curves
    lead_rows = []
    for mname in all_res:
        for h in range(12):
            arr = all_res[mname]["leads"][:, h, :]
            lead_rows.append({
                "model": mname,
                "lead_week": h + 1,
                "med_NSE": float(np.nanmedian(arr[:, 0])),
                "mean_NSE": float(np.nanmean(arr[:, 0])),
                "med_MAE": float(np.nanmedian(arr[:, 1])),
                "med_RMSE": float(np.nanmedian(arr[:, 2])),
                "mean_RMSE": float(np.nanmean(arr[:, 2])),
                "med_R2": float(np.nanmedian(arr[:, 3])),
            })
    df_lead = pd.DataFrame(lead_rows)
    df_lead.to_csv(TAB_DIR / "lead_time_curves.csv", index=False)

    # 4. Post-hoc hydrogeological subgroup breakdown
    pre = static_df["PreState"].fillna("Unknown").astype(str).str.lower()
    aq = static_df["AquiferMed"].fillna("Unknown").astype(str)
    depth = pd.to_numeric(static_df["Depth"], errors="coerce").to_numpy()
    q1_d, q2_d = np.nanpercentile(depth, [33.3, 66.7])
    q1_a, q2_a = np.nanpercentile(acf12, [33.3, 66.7])

    subgroups = [
        ("PreState", "unconfined", pre.eq("unconfined").to_numpy()),
        ("PreState", "confined", pre.eq("confined").to_numpy()),
        ("Depth", "Shallow_T1", depth <= q1_d),
        ("Depth", "Medium_T2", (depth > q1_d) & (depth < q2_d)),
        ("Depth", "Deep_T3", depth >= q2_d),
        ("ACF12_Memory", "Fast_T1", acf12 <= q1_a),
        ("ACF12_Memory", "Intermediate_T2", (acf12 > q1_a) & (acf12 < q2_a)),
        ("ACF12_Memory", "Slow_T3", acf12 >= q2_a),
    ]
    for aq_val in aq.value_counts().index:
        m_aq = aq.eq(aq_val).to_numpy()
        if int(m_aq.sum()) >= 30:
            subgroups.append(("AquiferMed", aq_val, m_aq))

    hydro_rows = []
    for dim, grp_name, mask in subgroups:
        n_w = int(mask.sum())
        row = {"dimension": dim, "subgroup": grp_name, "n_wells": n_w}
        for mname in ["Main", "ModernTCN", "NHITS", "XLinear", "GlobalLSTM", "HydroLSTM", "w/o DualNorm"]:
            row[f"{mname}_med_NSE"] = float(np.nanmedian(all_res[mname]["j12_full"][mask, 0]))
            row[f"{mname}_L12_med_NSE"] = float(np.nanmedian(all_res[mname]["leads"][mask, 11, 0]))
        row["delta_vs_ModernTCN"] = row["Main_med_NSE"] - row["ModernTCN_med_NSE"]
        hydro_rows.append(row)
    df_hydro = pd.DataFrame(hydro_rows)
    df_hydro.to_csv(TAB_DIR / "hydrogeology_regime_breakdown.csv", index=False)
    log("\n=== TABLE 3: POST-HOC HYDROGEOLOGICAL SUBGROUP BREAKDOWN ===")
    cols_show = ["dimension", "subgroup", "n_wells", "Main_med_NSE", "ModernTCN_med_NSE", "NHITS_med_NSE", "GlobalLSTM_med_NSE", "delta_vs_ModernTCN"]
    log("\n" + df_hydro[cols_show].to_string(index=False))

    # 5. Per-well spatial scores CSV
    sp = pd.DataFrame({
        "MW_ID": data.ids,
        "Easting_EPSG3035": static_df["Easting (EPSG:3035)"].to_numpy(),
        "Northing_EPSG3035": static_df["Northing (EPSG:3035)"].to_numpy(),
        "Elevation": static_df["Elevation"].to_numpy(),
        "Depth": depth,
        "PreState": pre.to_numpy(),
        "AquiferMed": aq.to_numpy(),
        "Train_ACF12": acf12,
        "Train_Seasonal_R2": seas_r2,
    })
    for mname in all_res:
        tag = mname.replace(" ", "_").replace("/", "_")
        sp[f"{tag}_J12_NSE"] = all_res[mname]["j12_full"][:, 0]
        sp[f"{tag}_L12_NSE"] = all_res[mname]["leads"][:, 11, 0]
        sp[f"{tag}_Drought_NSE"] = all_res[mname]["j12_drgt"][:, 0]
    sp["Delta_Main_minus_ModernTCN_J12_NSE"] = sp["Main_J12_NSE"] - sp["ModernTCN_J12_NSE"]
    sp.to_csv(TAB_DIR / "per_well_spatial_scores.csv", index=False)

    # 6. Figures
    make_figures(all_res, static_df, acf12)
    log(json.dumps({"status": "EXP1_COMPLETE", "total_seconds": time.perf_counter() - started}))


if __name__ == "__main__":
    main()
