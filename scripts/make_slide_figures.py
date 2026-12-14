# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "pyyaml",
# ]
# ///
"""Figures for the final presentation, drawn at the size they appear on a 13.33 x 7.5 in slide (no GPU needed).

The plotting logic matches scripts/make_report_figures.py; only the size, fonts and colors differ. Colors follow
the course presentation template. Output goes to figures/presentation/ as 300-DPI PNG.

Run from the repository root:  uv run scripts/make_slide_figures.py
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
OUT = ROOT / "figures/presentation"
sys.path.insert(0, str(ROOT / "demo"))

# Colors of the course template (IBM Carbon palette)
INK, BLUE, RED, PURPLE, TEAL, GREY, LIGHT = "#161616", "#0F62FE", "#DA1E28", "#8A3FFC", "#009D9A", "#8D8D8D", "#E0E0E0"
POLICY_STYLE = {
    "nosd": ("No SD", GREY, "-"),
    "k1": ("K=1", TEAL, "-"),
    "k3": ("K=3", BLUE, "-"),
    "k5": ("K=5", PURPLE, "--"),
    "doc_table": ("Documented table", RED, "--"),
    "ours_profile": ("Profile table", PURPLE, "-."),
}
PEAK_TFLOPS, PEAK_TBPS = 209.5, 1.79


def setup() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11,
        "ytick.labelsize": 11, "legend.fontsize": 11, "axes.linewidth": 0.8, "lines.linewidth": 2.0,
        "lines.markersize": 5, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.edgecolor": "#525252", "xtick.color": "#393939", "ytick.color": "#393939",
        "axes.labelcolor": INK, "text.color": INK,
    })


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def log2_axis(ax, ticks) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(t) for t in ticks])
    ax.minorticks_off()


def panel_title(ax, text) -> None:
    ax.set_title(text, loc="left", fontsize=12, fontweight="bold", pad=8)


def fig_bottleneck() -> None:
    """GEMM time per decode step against tokens per step, and the same GEMMs on the RTX 5090 roofline."""
    mb = json.load(open(SUMMARY / "e3_gemm_microbench.json"))
    rows = pd.DataFrame(mb["rows"])
    weight_gb = mb["weight_GB"]
    params = weight_gb * 1e9 / 2
    br = json.load(open(SUMMARY / "e3_breakdown_20261110_072344.json"))
    trace = pd.DataFrame([{"M": v["tokens_per_step_median"], "gemm": v["cats_ms_median"].get("gemm")}
                          for v in br.values() if v.get("decode_steps")]).dropna()

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 4.0), gridspec_kw={"wspace": 0.36})
    m = np.geomspace(1, 256, 200)
    bw_floor = weight_gb / PEAK_TBPS
    compute = 2 * params * m / (PEAK_TFLOPS * 1e12) * 1e3
    ridge = bw_floor / (2 * params / (PEAK_TFLOPS * 1e12) * 1e3)
    a.axvspan(32, 48, color="#FF832B", alpha=0.18, linewidth=0)
    a.plot(m, np.maximum(bw_floor, compute), color=GREY, linestyle=":", linewidth=1.4, label="Roofline bound")
    a.plot(rows["M"], rows["gemm_ms_per_step"], color=BLUE, marker="o", label="cuBLAS benchmark")
    a.scatter(trace["M"], trace["gemm"], color=RED, marker="s", s=26, zorder=4, label="vLLM steps (Nsight)")
    a.annotate("knee", xy=(39, 3.0), ha="center", fontsize=11, color=INK)
    log2_axis(a, [1, 4, 16, 64, 256])
    a.set_ylim(0, 26)
    a.set_xlabel("Tokens per decode step, M = B(K+1)")
    a.set_ylabel("Linear-layer GEMM time (ms)")
    a.legend(loc="upper left", handlelength=1.6)
    panel_title(a, "GEMM time jumps at M = 32 to 48")

    ai = rows["eff_TFLOPS"] / rows["eff_bw_TBps"]
    x = np.geomspace(0.7, 400, 200)
    b.plot(x, np.minimum(PEAK_TFLOPS, x * PEAK_TBPS), color=GREY, linestyle=":", linewidth=1.4,
           label="RTX 5090 roofline")
    b.plot(ai, rows["eff_TFLOPS"], color=BLUE, marker="o", label="Measured GEMMs")
    b.axvline(ridge, color=GREY, linewidth=0.8)
    b.annotate(f"ridge {ridge:.0f}", xy=(ridge, 250), xytext=(-4, 0), textcoords="offset points", ha="right",
               fontsize=11)
    for mm, off in ((1, (6, -10)), (32, (-6, 6)), (48, (6, -12))):
        r = rows[rows["M"] == mm].iloc[0]
        b.annotate(f"M={mm}", xy=(r["eff_TFLOPS"] / r["eff_bw_TBps"], r["eff_TFLOPS"]), xytext=off,
                   textcoords="offset points", fontsize=11, ha="right" if off[0] < 0 else "left")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_ylim(1.2, 400)
    b.set_xlabel("Arithmetic intensity (FLOP/byte)")
    b.set_ylabel("Effective throughput (TFLOP/s)")
    b.legend(loc="lower right", handlelength=1.6)
    panel_title(b, "Same GEMMs on the roofline")
    save(fig, "bottleneck")


def fig_best_k() -> None:
    """Spec-Bench TPOT up to 64 requests for fixed K and the documented table, and the best K per concurrency."""
    d = pd.read_csv(SUMMARY / "e2_specbench.csv").dropna(subset=["mean_tpot_ms"])
    d = d[d["context"] == "specbench"]
    ev = json.load(open(SUMMARY / "e4_costmodel_eval.json"))["models"]["linear"]["drop_point"]
    conc = ev["concurrency"]
    doc = {1: 5, 2: 5, 4: 5, 8: 5, 16: 5, 32: 4, 48: 3, 64: 3, 96: 1, 128: 1, 160: 0}

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 4.0), gridspec_kw={"wspace": 0.30})
    for key in ("nosd", "k1", "k3", "doc_table"):
        label, color, ls = POLICY_STYLE[key]
        s = d[(d["setting"] == key) & (d["concurrency"] <= 64)].sort_values("concurrency")
        a.plot(s["concurrency"], s["mean_tpot_ms"], color=color, linestyle=ls, marker="o", markersize=4,
               label=label)
        a.fill_between(s["concurrency"], s["mean_tpot_ms_lo"], s["mean_tpot_ms_hi"], color=color, alpha=0.15,
                       linewidth=0)
    a.axhline(20, color=INK, linewidth=0.8, linestyle=":")
    a.annotate("TPOT SLO", xy=(1, 20), xytext=(0, 3), textcoords="offset points", fontsize=11)
    log2_axis(a, [1, 2, 4, 8, 16, 32, 64])
    a.set_ylim(0, 32)
    a.set_xlabel("Concurrent requests")
    a.set_ylabel("Mean TPOT (ms)")
    a.legend(loc="upper left", handlelength=1.8)
    panel_title(a, "TPOT on Spec-Bench, closed loop")

    xs = np.arange(len(conc))
    b.plot(xs, [doc[c] for c in conc], color=RED, linestyle="--", marker="^", markersize=7, label="Documented table")
    b.plot(xs, ev["measured_best_k"], color=BLUE, marker="o", linewidth=2.4, markersize=7, label="Measured best K")
    b.plot(xs, ev["predicted_best_k"], color=INK, linestyle=":", marker="s", markersize=8, markerfacecolor="none",
           label="Linear cost model")
    b.set_xticks(xs, labels=[str(c) for c in conc], fontsize=9)
    b.set_yticks(range(6))
    b.set_ylim(-0.3, 7.9)
    b.set_xlabel("Concurrent requests")
    b.set_ylabel("Best speculation length K")
    b.legend(loc="upper right", handlelength=1.8)
    b.grid(axis="x", visible=False)
    panel_title(b, "Best K by concurrency")
    save(fig, "best_k")


def fig_timeline() -> None:
    """High-load held-out trace (seed 101): arrivals, waiting requests, executed K and median TPOT over time."""
    from plot_timeline import (align_metric, build_time_axis, compute_median_tpot, compute_queue_metrics,
                               compute_spec_metrics, compute_trace_arrival_rate, load_run_data, load_trace)

    run, seed, bin_size = RAW_E7 / "20261110_162559_high", 101, 5.0
    policies = ["nosd", "k3", "doc_table", "ours_profile"]
    runs = {p: load_run_data(run, p, seed) for p in policies}
    end = max([180.0] + [r["t"] for data in runs.values() for r in data["timeline"]])
    times = build_time_axis(end, bin_size)
    n = len(times)
    centers = np.array(times) + bin_size / 2
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 4.9), sharex=True, gridspec_kw={"hspace": 0.16})
    arrivals = compute_trace_arrival_rate(load_trace(run, seed), bin_size)
    axes[0].plot(centers, align_metric(arrivals, n), color=INK)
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
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.53, 0.905), ncol=4,
               handlelength=2.2, columnspacing=1.4)
    axes[2].set_ylabel("Executed K")
    axes[2].set_ylim(-0.4, 5.6)
    axes[2].set_yticks([0, 3, 5])
    axes[3].axhline(20, color=INK, linewidth=0.8, linestyle=":")
    axes[3].set_ylabel("Median\nTPOT (ms)")
    axes[3].set_xlabel("Time since trace start (s)")
    for ax in axes:
        ax.axvline(180, color=GREY, linewidth=0.8, linestyle="--")
        ax.yaxis.set_label_coords(-0.075, 0.5)
    axes[3].set_xlim(0, n * bin_size)
    save(fig, "timeline_high")


def main() -> None:
    setup()
    fig_bottleneck()
    fig_best_k()
    fig_timeline()


if __name__ == "__main__":
    main()
