#!/usr/bin/env python3
"""analyze.py - Compile MCS04 benchmark results into tables and plots."""

import argparse
import sys
from pathlib import Path

try:
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install: pip install --break-system-packages pandas numpy matplotlib")
    sys.exit(1)

A5000_FP32_TFLOPS    = 27.8
A5000_FP16_TC_TFLOPS = 222.0

def load_gemm(raw_dir):
    frames = []
    for f in sorted(raw_dir.glob("gemm_*.rank*")):
        cfg = f.name.split(".")[0].split("_")[1]
        df = pd.read_csv(f)
        df["config"] = cfg
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def load_nbody(raw_dir):
    frames = []
    for f in sorted(raw_dir.glob("nbody_*.rank*")):
        cfg = f.name.split(".")[0].split("_")[1]
        df = pd.read_csv(f)
        df["config"] = cfg
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def gemm_aggregate(df):
    if df.empty: return pd.DataFrame()
    per_rep = (df.groupby(["config", "precision", "N", "run_id"], as_index=False)
                 .agg(gflops_aggregate=("gflops", "sum"),
                      kernel_ms_max=("kernel_ms", "max"),
                      total_ms_max=("total_ms", "max")))
    out = (per_rep.groupby(["config", "precision", "N"], as_index=False)
                  .agg(reps=("gflops_aggregate", "count"),
                       gflops_mean=("gflops_aggregate", "mean"),
                       gflops_std=("gflops_aggregate", "std"),
                       kernel_ms_mean=("kernel_ms_max", "mean"),
                       total_ms_mean=("total_ms_max", "mean")))
    out["tflops_mean"] = out["gflops_mean"] / 1000.0
    out["tflops_std"] = out["gflops_std"] / 1000.0
    ranks_for_config = {"S1": 1, "M2": 2, "M3": 3}
    def pct_peak(row):
        rk = ranks_for_config.get(row["config"], 1)
        peak = A5000_FP32_TFLOPS if row["precision"] == "fp32" else A5000_FP16_TC_TFLOPS
        return 100.0 * row["tflops_mean"] / (peak * rk)
    out["pct_peak"] = out.apply(pct_peak, axis=1)
    return out.sort_values(["precision", "N", "config"]).reset_index(drop=True)

def gemm_speedup_table(agg):
    if agg.empty: return pd.DataFrame()
    def bucket(n):
        targets = [1024, 2048, 4096, 8192, 16384]
        return min(targets, key=lambda t: abs(t - n))
    agg2 = agg.copy()
    agg2["N_bucket"] = agg2["N"].apply(bucket)
    rows = []
    for prec in agg2["precision"].unique():
        for nb in sorted(agg2["N_bucket"].unique()):
            slice_ = agg2[(agg2["precision"] == prec) & (agg2["N_bucket"] == nb)]
            d = {"precision": prec, "N_bucket": nb}
            for cfg in ["S1", "M2", "M3"]:
                row = slice_[slice_["config"] == cfg]
                d[f"{cfg}_tflops"] = row["tflops_mean"].iloc[0] if len(row) else np.nan
            if not np.isnan(d.get("S1_tflops", np.nan)):
                d["M2_speedup"] = d["M2_tflops"] / d["S1_tflops"] if not np.isnan(d.get("M2_tflops", np.nan)) else np.nan
                d["M3_speedup"] = d["M3_tflops"] / d["S1_tflops"] if not np.isnan(d.get("M3_tflops", np.nan)) else np.nan
                d["M2_efficiency"] = d["M2_speedup"] / 2.0 if not np.isnan(d["M2_speedup"]) else np.nan
                d["M3_efficiency"] = d["M3_speedup"] / 3.0 if not np.isnan(d["M3_speedup"]) else np.nan
            rows.append(d)
    return pd.DataFrame(rows)

def nbody_aggregate(df):
    if df.empty: return pd.DataFrame()
    rk0 = df[df["rank"] == 0].copy()
    out = (rk0.groupby(["config", "N_total"], as_index=False)
              .agg(reps=("interactions_per_sec", "count"),
                   ips_mean=("interactions_per_sec", "mean"),
                   ips_std=("interactions_per_sec", "std"),
                   compute_ms_mean=("compute_ms", "mean"),
                   comm_ms_mean=("comm_ms", "mean"),
                   total_ms_mean=("total_ms", "mean"),
                   comm_frac_mean=("comm_frac", "mean")))
    out["comm_pct"] = out["comm_frac_mean"] * 100.0
    return out.sort_values(["N_total", "config"]).reset_index(drop=True)

def nbody_speedup_table(agg):
    if agg.empty: return pd.DataFrame()
    def bucket(n):
        targets = [16384, 65536, 262144, 1048576]
        return min(targets, key=lambda t: abs(t - n))
    a2 = agg.copy()
    a2["N_bucket"] = a2["N_total"].apply(bucket)
    rows = []
    for nb in sorted(a2["N_bucket"].unique()):
        slice_ = a2[a2["N_bucket"] == nb]
        d = {"N_bucket": nb}
        for cfg in ["S1", "M2", "M3"]:
            row = slice_[slice_["config"] == cfg]
            d[f"{cfg}_ips"] = row["ips_mean"].iloc[0] if len(row) else np.nan
            d[f"{cfg}_comm_pct"] = row["comm_pct"].iloc[0] if len(row) else np.nan
        if not np.isnan(d.get("S1_ips", np.nan)):
            d["M2_speedup"] = d["M2_ips"] / d["S1_ips"] if not np.isnan(d.get("M2_ips", np.nan)) else np.nan
            d["M3_speedup"] = d["M3_ips"] / d["S1_ips"] if not np.isnan(d.get("M3_ips", np.nan)) else np.nan
            d["M2_efficiency"] = d["M2_speedup"] / 2.0 if not np.isnan(d["M2_speedup"]) else np.nan
            d["M3_efficiency"] = d["M3_speedup"] / 3.0 if not np.isnan(d["M3_speedup"]) else np.nan
        rows.append(d)
    return pd.DataFrame(rows)

def plot_gemm_tflops(agg, out_path):
    if agg.empty: return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, prec in enumerate(["fp32", "fp16"]):
        ax = axes[i]
        sub = agg[agg["precision"] == prec]
        for cfg in ["S1", "M2", "M3"]:
            s = sub[sub["config"] == cfg].sort_values("N")
            if not s.empty:
                ax.errorbar(s["N"], s["tflops_mean"], yerr=s["tflops_std"],
                            marker="o", capsize=3, label=f"GEMM-{cfg}")
        peak = A5000_FP32_TFLOPS if prec == "fp32" else A5000_FP16_TC_TFLOPS
        ax.axhline(peak, color="grey", linestyle="--", linewidth=0.8,
                   label=f"1x A5000 peak ({peak:.0f} TFLOPS)")
        ax.axhline(peak * 3, color="grey", linestyle=":", linewidth=0.8,
                   label=f"3x A5000 peak ({peak*3:.0f} TFLOPS)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Matrix size N")
        ax.set_ylabel("Aggregate throughput (TFLOPS)")
        ax.set_title(f"GEMM cluster-aggregate throughput - {prec.upper()}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

def plot_gemm_speedup(speed, out_path):
    if speed.empty: return
    fig, ax = plt.subplots(figsize=(8, 5))
    for prec in speed["precision"].unique():
        sub = speed[speed["precision"] == prec].sort_values("N_bucket")
        ax.plot(sub["N_bucket"], sub["M2_speedup"], marker="o", label=f"M2 (2 GPU) - {prec}")
        ax.plot(sub["N_bucket"], sub["M3_speedup"], marker="s", label=f"M3 (3 GPU) - {prec}")
    ax.axhline(1, color="grey", linestyle=":", linewidth=0.8, label="No speedup")
    ax.axhline(2, color="grey", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.axhline(3, color="grey", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Speedup vs single GPU")
    ax.set_title("GEMM strong scaling")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

def plot_nbody_ips(agg, out_path):
    if agg.empty: return
    fig, ax = plt.subplots(figsize=(8, 5))
    for cfg in ["S1", "M2", "M3"]:
        s = agg[agg["config"] == cfg].sort_values("N_total")
        if not s.empty:
            ax.errorbar(s["N_total"], s["ips_mean"], yerr=s["ips_std"],
                        marker="o", capsize=3, label=f"NB-{cfg}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Number of bodies N")
    ax.set_ylabel("Interactions / second (aggregate)")
    ax.set_title("N-Body cluster-aggregate throughput")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

def plot_nbody_comm(agg, out_path):
    if agg.empty: return
    sub = agg[agg["config"].isin(["M2", "M3"])]
    if sub.empty: return
    fig, ax = plt.subplots(figsize=(8, 5))
    for cfg in ["M2", "M3"]:
        s = sub[sub["config"] == cfg].sort_values("N_total")
        ax.plot(s["N_total"], s["comm_pct"], marker="o", label=f"NB-{cfg}")
    ax.axhline(50, color="red", linestyle="--", linewidth=0.8, label="H5 threshold (50%)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of bodies N")
    ax.set_ylabel("Communication time fraction (%)")
    ax.set_title("N-Body MPI communication as fraction of wall time")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

def plot_nbody_speedup(speed, out_path):
    if speed.empty: return
    fig, ax = plt.subplots(figsize=(8, 5))
    s = speed.sort_values("N_bucket")
    ax.plot(s["N_bucket"], s["M2_speedup"], marker="o", label="M2 (2 GPU)")
    ax.plot(s["N_bucket"], s["M3_speedup"], marker="s", label="M3 (3 GPU)")
    ax.axhline(1, color="grey", linestyle=":", linewidth=0.8, label="No speedup")
    ax.axhline(2, color="grey", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.axhline(3, color="grey", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of bodies N")
    ax.set_ylabel("Speedup vs single GPU")
    ax.set_title("N-Body strong scaling - crossover at ~200K bodies")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

def write_summary(out_dir, gemm_agg, gemm_speed, nbody_agg, nbody_speed):
    md = []
    md.append("# Benchmark Summary (auto-generated)\n")
    if not gemm_agg.empty:
        md.append("\n## GEMM aggregate throughput\n")
        md.append(gemm_agg[["config", "precision", "N", "reps", "tflops_mean",
                            "tflops_std", "pct_peak"]].to_markdown(index=False, floatfmt=".2f"))
    if not gemm_speed.empty:
        md.append("\n\n## GEMM scaling (vs S1)\n")
        md.append(gemm_speed.to_markdown(index=False, floatfmt=".2f"))
    if not nbody_agg.empty:
        md.append("\n\n## N-Body aggregate throughput\n")
        md.append(nbody_agg[["config", "N_total", "reps", "ips_mean", "ips_std",
                             "compute_ms_mean", "comm_ms_mean", "total_ms_mean",
                             "comm_pct"]].to_markdown(index=False, floatfmt=".3e"))
    if not nbody_speed.empty:
        md.append("\n\n## N-Body scaling (vs S1)\n")
        md.append(nbody_speed.to_markdown(index=False, floatfmt=".3e"))
    (out_dir / "SUMMARY.md").write_text("\n".join(md))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="results/raw")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    print(f"Reading from: {raw_dir}")
    gemm_raw = load_gemm(raw_dir)
    nbody_raw = load_nbody(raw_dir)
    print(f"  GEMM rows : {len(gemm_raw)}")
    print(f"  N-Body rows: {len(nbody_raw)}")
    gemm_agg = gemm_aggregate(gemm_raw)
    gemm_speed = gemm_speedup_table(gemm_agg)
    nbody_agg = nbody_aggregate(nbody_raw)
    nbody_speed = nbody_speedup_table(nbody_agg)
    if not gemm_agg.empty:   gemm_agg.to_csv(out_dir / "tables" / "gemm_aggregate.csv", index=False)
    if not gemm_speed.empty: gemm_speed.to_csv(out_dir / "tables" / "gemm_speedup.csv", index=False)
    if not nbody_agg.empty:  nbody_agg.to_csv(out_dir / "tables" / "nbody_aggregate.csv", index=False)
    if not nbody_speed.empty:nbody_speed.to_csv(out_dir / "tables" / "nbody_speedup.csv", index=False)
    plot_gemm_tflops(gemm_agg, out_dir / "plots" / "gemm_tflops.png")
    plot_gemm_speedup(gemm_speed, out_dir / "plots" / "gemm_speedup.png")
    plot_nbody_ips(nbody_agg, out_dir / "plots" / "nbody_ips.png")
    plot_nbody_comm(nbody_agg, out_dir / "plots" / "nbody_comm.png")
    plot_nbody_speedup(nbody_speed, out_dir / "plots" / "nbody_speedup.png")
    write_summary(out_dir, gemm_agg, gemm_speed, nbody_agg, nbody_speed)
    print(f"\nDone. Outputs in {out_dir}")

if __name__ == "__main__":
    main()
