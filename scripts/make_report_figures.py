# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "pyyaml",
# ]
# ///
"""Figures for the final report, sized for an IEEE two-column page (no GPU needed).

Every figure is drawn from files committed under results/ and has no title, because the LaTeX caption
carries the message. Output goes to figures/report/ as PDF (for LaTeX) and 200-DPI PNG.

Run from the repository root:  uv run scripts/make_report_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/summary"
RAW_E7 = ROOT / "results/raw/e7"
OUT = ROOT / "figures/report"
sys.path.insert(0, str(ROOT / "demo"))

COL = 3.45  # IEEE column width in inches
FULL = 7.16  # IEEE text width in inches
# Okabe-Ito palette
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILION, PURPLE = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")
GREY = "#7f7f7f"
POLICY_STYLE = {
    "nosd": ("No SD", GREY, "-"),
    "k1": ("K=1", SKY, "-"),
    "k3": ("K=3", BLUE, "-"),
    "k5": ("K=5", ORANGE, "--"),
    "doc_table": ("Documented table", VERMILION, "--"),
    "ours_profile": ("Profile table", PURPLE, "-."),
}
PEAK_TFLOPS, PEAK_TBPS = 209.5, 1.79


def setup() -> None:
    plt.rcParams.update({
        "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    })


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def log2_axis(ax, ticks) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()


def panel_label(ax, text) -> None:
    ax.text(-0.02, 1.03, text, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def fig_gemm_roofline() -> None:
    """(a) GEMM time per decode step against tokens per step; (b) the same points on the roofline."""
    mb = json.load(open(SUMMARY / "e3_gemm_microbench.json"))
    rows = pd.DataFrame(mb["rows"])
    weight_gb = mb["weight_GB"]
    params = weight_gb * 1e9 / 2
    br = json.load(open(SUMMARY / "e3_breakdown_20261110_072344.json"))
    trace = pd.DataFrame([{"M": v["tokens_per_step_median"], "gemm": v["cats_ms_median"].get("gemm")}
                          for v in br.values() if v.get("decode_steps")]).dropna()

    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.15), gridspec_kw={"wspace": 0.28})
    m = np.geomspace(1, 256, 200)
    bw_floor = weight_gb / PEAK_TBPS
    compute = 2 * params * m / (PEAK_TFLOPS * 1e12) * 1e3
    ridge = bw_floor / (2 * params / (PEAK_TFLOPS * 1e12) * 1e3)
    a.plot(m, np.maximum(bw_floor, compute), color=GREY, linestyle=":", linewidth=1, label="Roofline bound")
    a.plot(rows["M"], rows["gemm_ms_per_step"], color=BLUE, marker="o", label="cuBLAS microbenchmark")
    a.scatter(trace["M"], trace["gemm"], color=VERMILION, marker="s", s=12, zorder=4,
              label="vLLM decode steps (Nsight)")
    a.axvspan(32, 48, color=ORANGE, alpha=0.15, linewidth=0)
    a.annotate("knee", xy=(39, 6.5), ha="center", fontsize=6.5, color=BLACK)
    log2_axis(a, [1, 2, 4, 8, 16, 32, 64, 128, 256])
    a.set_ylim(0, 26)
    a.set_xlabel("Tokens per decode step, M = B(K+1)")
    a.set_ylabel("Linear-layer GEMM time (ms)")
    a.legend(loc="upper left")
    panel_label(a, "(a)")

    ai = rows["eff_TFLOPS"] / rows["eff_bw_TBps"]
    x = np.geomspace(0.7, 400, 200)
    b.plot(x, np.minimum(PEAK_TFLOPS, x * PEAK_TBPS), color=GREY, linestyle=":", linewidth=1,
           label="RTX 5090 roofline")
    b.plot(ai, rows["eff_TFLOPS"], color=BLUE, marker="o", label="Measured GEMMs")
    b.axhline(rows["eff_TFLOPS"].max(), color=GREEN, linestyle="--", linewidth=0.8,
              label=f"Measured peak {rows['eff_TFLOPS'].max():.0f} TFLOP/s")
    b.axvline(ridge, color=GREY, linewidth=0.6)
    b.annotate(f"ridge {ridge:.0f}", xy=(ridge, 280), xytext=(-3, 0), textcoords="offset points", ha="right",
               fontsize=6.5, color=BLACK)
    for mm, off in ((1, (4, -8)), (32, (-4, 5)), (48, (3, -9))):
        r = rows[rows["M"] == mm].iloc[0]
        b.annotate(f"M={mm}", xy=(r["eff_TFLOPS"] / r["eff_bw_TBps"], r["eff_TFLOPS"]), xytext=off,
                   textcoords="offset points", fontsize=6.5, ha="right" if off[0] < 0 else "left")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_ylim(1.2, 400)
    b.set_xlabel("Arithmetic intensity (FLOP/byte)")
    b.set_ylabel("Effective throughput (TFLOP/s)")
    b.legend(loc="lower right")
    panel_label(b, "(b)")
    save(fig, "gemm_roofline")


def fig_tpot_concurrency() -> None:
    """Mean TPOT on Spec-Bench calibration prompts against closed-loop concurrency, with 95% CIs."""
    d = pd.read_csv(SUMMARY / "e2_specbench.csv").dropna(subset=["mean_tpot_ms"])
    d = d[d["context"] == "specbench"]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for key in ("nosd", "k1", "k3", "k5", "doc_table"):
        label, color, ls = POLICY_STYLE[key]
        s = d[d["setting"] == key].sort_values("concurrency")
        ax.plot(s["concurrency"], s["mean_tpot_ms"], color=color, linestyle=ls, marker="o", label=label)
        ax.fill_between(s["concurrency"], s["mean_tpot_ms_lo"], s["mean_tpot_ms_hi"], color=color, alpha=0.15,
                        linewidth=0)
    ax.axhline(20, color=BLACK, linewidth=0.6, linestyle=":")
    ax.annotate("TPOT SLO", xy=(1, 20), xytext=(0, 2), textcoords="offset points", fontsize=6.5)
    log2_axis(ax, [1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_ylim(0, 62)
    ax.set_xlabel("Concurrent requests (closed loop)")
    ax.set_ylabel("Mean TPOT (ms)")
    ax.legend(loc="upper left", ncol=1)
    save(fig, "tpot_concurrency")


def fig_goodput() -> None:
    """Held-out goodput per policy at moderate and high load, mean of 3 seeds with seed-level 95% CI."""
    order = ["nosd", "k3", "doc_table", "ours_profile", "ours_lookup"]
    short = {"nosd": "No SD", "k3": "K=3", "doc_table": "Documented", "ours_profile": "Profile",
             "ours_lookup": "Lookup"}
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), gridspec_kw={"wspace": 0.32})
    for ax, (tag, load) in zip(axes, (("main", "Moderate load (peak 14 req/s)"),
                                      ("high", "High load (peak 30 req/s)"))):
        p = json.load(open(SUMMARY / f"e7_goodput_{tag}.json"))["policies"]
        vals = np.array([p[n]["goodput_rps"] for n in order])
        err = np.array([[p[n]["goodput_rps"] - p[n]["ci"][0], p[n]["ci"][1] - p[n]["goodput_rps"]]
                        for n in order]).T
        colors = [BLUE if n == "k3" else "#c8c8c8" for n in order]
        ax.bar(range(len(order)), vals, color=colors, width=0.72)
        ax.errorbar(range(len(order)), vals, yerr=err, fmt="none", ecolor=BLACK, elinewidth=0.7, capsize=1.5)
        for i, v in enumerate(vals):
            ax.text(i, v + err[1][i] + 0.05 * vals.max(), f"{v:.2f}", ha="center", fontsize=5.8)
        ax.set_xticks(range(len(order)), labels=[short[n] for n in order], fontsize=6, rotation=40,
                      ha="right", rotation_mode="anchor")
        ax.set_ylim(0, (vals + err[1]).max() * 1.2)
        ax.set_title(load, fontsize=7)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Goodput (req/s)")
    save(fig, "goodput")


def fig_timeline() -> None:
    """High-load held-out trace (seed 101): waiting requests, executed K and median TPOT over time."""
    from plot_timeline import (align_metric, build_time_axis, compute_median_tpot, compute_queue_metrics,
                               compute_spec_metrics, compute_trace_arrival_rate, load_run_data, load_trace)

    run, seed, bin_size = RAW_E7 / "20261110_162559_high", 101, 5.0
    policies = ["nosd", "k3", "doc_table", "ours_profile"]
    runs = {p: load_run_data(run, p, seed) for p in policies}
    end = max([180.0] + [r["t"] for data in runs.values() for r in data["timeline"]])
    times = build_time_axis(end, bin_size)
    n = len(times)
    centers = np.array(times) + bin_size / 2
    fig, axes = plt.subplots(4, 1, figsize=(COL, 3.3), sharex=True, gridspec_kw={"hspace": 0.12})
    arrivals = compute_trace_arrival_rate(load_trace(run, seed), bin_size)
    axes[0].plot(centers, align_metric(arrivals, n), color=BLACK)
    axes[0].set_ylabel("Arrivals\n(req/s)")
    for p in policies:
        label, color, ls = POLICY_STYLE[p]
        _, waiting = compute_queue_metrics(runs[p]["timeline"], bin_size)
        axes[1].plot(centers, align_metric(waiting, n), color=color, linestyle=ls, label=label)
        k, _ = compute_spec_metrics(runs[p]["timeline"], bin_size)
        if k:
            axes[2].plot(centers, align_metric(k, n), color=color, linestyle=ls)
        axes[3].plot(centers, align_metric(compute_median_tpot(runs[p]["requests"], bin_size), n), color=color,
                     linestyle=ls)
    axes[1].set_ylabel("Waiting\nrequests")
    fig.subplots_adjust(top=0.95)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.55, 0.95), ncol=4,
               handlelength=1.8, columnspacing=1.0)
    axes[2].set_ylabel("Executed K")
    axes[2].set_ylim(-0.3, 5.5)
    axes[3].axhline(20, color=BLACK, linewidth=0.6, linestyle=":")
    axes[3].set_ylabel("Median TPOT\n(ms)")
    axes[3].set_xlabel("Time since trace start (s)")
    for ax in axes:
        ax.axvline(180, color=GREY, linewidth=0.6, linestyle="--")
        ax.yaxis.set_label_coords(-0.11, 0.5)
    axes[3].set_xlim(0, n * bin_size)
    save(fig, "timeline_high")


def fig_costmodel() -> None:
    """Best K per concurrency: measured on Spec-Bench, predicted by the linear and knee models, documented."""
    d = json.load(open(SUMMARY / "e4_costmodel_eval.json"))["models"]
    conc = d["linear"]["drop_point"]["concurrency"]
    doc = {1: 5, 2: 5, 4: 5, 8: 5, 16: 5, 32: 4, 48: 3, 64: 3, 96: 1, 128: 1, 160: 0}
    x = np.arange(len(conc))
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    ax.plot(x, [doc[c] for c in conc], color=VERMILION, linestyle=":", marker="^", label="Documented table")
    ax.plot(x, d["linear"]["drop_point"]["measured_best_k"], color=BLUE, marker="o", linewidth=1.5,
            label="Measured best K")
    ax.plot(x, d["linear"]["drop_point"]["predicted_best_k"], color=ORANGE, linestyle="--", marker="s",
            markersize=5, markerfacecolor="none", label="Linear model")
    ax.plot(x, d["knee40"]["drop_point"]["predicted_best_k"], color=GREEN, linestyle="-.", marker="D",
            markersize=5.5, markerfacecolor="none", label="Knee model (M=40)")
    ax.set_xticks(x, labels=[str(c) for c in conc])
    ax.set_yticks(range(6))
    ax.set_ylim(-0.3, 5.4)
    ax.set_xlabel("Concurrent requests (Spec-Bench, closed loop)")
    ax.set_ylabel("Best speculation length K")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "costmodel_best_k")


def main() -> None:
    setup()
    fig_gemm_roofline()
    fig_tpot_concurrency()
    fig_goodput()
    fig_timeline()
    fig_costmodel()


if __name__ == "__main__":
    main()
