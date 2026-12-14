"""E4: held-out evaluation of the step-time cost model and the best-K drop-point check.

Usage:
  python scripts/eval_costmodel.py --fit results/raw/e2/20261110_021734 results/raw/e2/20261110_042842 \
      --validate results/raw/e2/20261110_005501 results/raw/e2/20261110_064430 results/raw/e2/20261110_171854
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fit_costmodel import load, prepare

from specdec5090.costmodel.fit import fit

MODELS = {"linear": ("linear", 40.0), "knee32": ("knee", 32.0), "knee40": ("knee", 40.0)}
K_CHOICES = range(1, 6)

# Okabe-Ito colorblind-friendly palette.
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def rows_paths(dirs) -> list[Path]:
    return [Path(d) / "rows.jsonl" if Path(d).is_dir() else Path(d) for d in dirs]


def ape_stats(pred, y) -> dict:
    y = np.asarray(y, dtype=float)
    ape = np.abs(np.asarray(pred, dtype=float) - y) / y
    return {"mape": round(float(ape.mean()), 4), "max_ape": round(float(ape.max()), 4), "n": int(y.size)}


def fit_model(d, name):
    kind, knee = MODELS[name]
    return fit(d.B, d.Lbar, d.K, d.T_step, kind, knee)


def fit_errors(d, name) -> dict:
    m = fit_model(d, name)
    res = {"in_sample": ape_stats(m.predict(d.B, d.Lbar, d.K), d.T_step)}

    pred, y = [], []
    for b in sorted(d.B.unique()):
        tr, te = d[d.B != b], d[d.B == b]
        pred += list(fit_model(tr, name).predict(te.B, te.Lbar, te.K))
        y += list(te.T_step)
    res["leave_one_concurrency_out"] = ape_stats(pred, y)

    res["leave_one_context_out"] = {}
    for held in sorted(d.input_len.unique()):
        tr, te = d[d.input_len != held], d[d.input_len == held]
        mm = fit_model(tr, name)
        key = f"fit_{int(tr.input_len.iloc[0])}_predict_{int(held)}"
        res["leave_one_context_out"][key] = ape_stats(mm.predict(te.B, te.Lbar, te.K), te.T_step)
    return res


def grid_means(v):
    g = v.groupby(["concurrency", "K"], as_index=False).agg(
        B=("B", "first"), Lbar=("Lbar", "mean"), AL=("AL", "mean"), tpot=("mean_tpot_ms", "mean"))
    return g.sort_values(["concurrency", "K"]).reset_index(drop=True)


def specbench_tpot(m, g, max_fit_b) -> dict:
    pred = m.predict(g.B, g.Lbar, g.K) / g.AL
    # Concurrencies above the largest one in the fit set are extrapolation, so report them apart.
    inside = (g.concurrency <= max_fit_b).to_numpy()
    res = {"overall": ape_stats(pred, g.tpot),
           "within_fit_range": {"max_concurrency": int(max_fit_b), **ape_stats(pred[inside], g.tpot[inside])},
           "per_concurrency": {}}
    for c in sorted(g.concurrency.unique()):
        sel = (g.concurrency == c).to_numpy()
        res["per_concurrency"][str(int(c))] = ape_stats(pred[sel], g.tpot[sel])
    return res


def first_drop(conc, ks):
    return next((int(c) for c, k in zip(conc, ks) if k <= 1), None)


def drop_point(m, g) -> dict:
    g = g[g.K.isin(K_CHOICES)].copy()
    g["pred_tpot"] = m.predict(g.B, g.Lbar, g.K) / g.AL
    conc, measured, predicted = [], [], []
    for c, sub in g.groupby("concurrency"):
        conc.append(int(c))
        measured.append(int(sub.loc[sub.tpot.idxmin(), "K"]))
        predicted.append(int(sub.loc[sub.pred_tpot.idxmin(), "K"]))
    m_drop, p_drop = first_drop(conc, measured), first_drop(conc, predicted)
    within = (m_drop is not None and p_drop is not None
              and abs(conc.index(m_drop) - conc.index(p_drop)) <= 1)
    return {"concurrency": conc, "measured_best_k": measured, "predicted_best_k": predicted,
            "measured_drop_to_k1": m_drop, "predicted_drop_to_k1": p_drop, "within_one_grid_step": within}


def documented_k(conc) -> list[int]:
    cfg = yaml.safe_load((ROOT / "configs" / "vllm_documented_table.yaml").read_text())
    table = cfg["num_speculative_tokens_per_batch_size"]
    return [next(k for lo, hi, k in table if lo <= c <= hi) for c in conc]


def plot(models, g, drops, best, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)

    pred = models[best].predict(g.B, g.Lbar, g.K) / g.AL
    for i, k in enumerate(sorted(g.K.unique())):
        sel = (g.K == k).to_numpy()
        ax1.scatter(g.tpot[sel], pred[sel], s=30, color=COLORS[i], edgecolor="white", linewidth=0.6,
                    label=f"K = {k}", zorder=3)
    lim = [0, max(g.tpot.max(), pred.max()) * 1.05]
    ax1.plot(lim, lim, color="#666666", linestyle="--", linewidth=1.0, label="y = x")
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_xlabel("Measured TPOT (ms)")
    ax1.set_ylabel(f"Predicted TPOT, {best} model (ms)")
    ax1.grid(True, color="#D9D9D9", linewidth=0.6)
    ax1.legend(loc="upper left", fontsize=8)

    conc = drops[best]["concurrency"]
    lines = [("Measured best K", drops[best]["measured_best_k"], COLORS[0], "o", "-", 0.0),
             ("Predicted best K (linear)", drops["linear"]["predicted_best_k"], COLORS[3], "s", "--", -0.08),
             ("Predicted best K (knee40)", drops["knee40"]["predicted_best_k"], COLORS[1], "D", "--", 0.08),
             ("vLLM documented table", documented_k(conc), COLORS[2], "^", ":", 0.0)]
    for label, ks, color, marker, style, dy in lines:
        ax2.plot(conc, np.asarray(ks) + dy, color=color, marker=marker, linestyle=style, linewidth=1.6,
                 markersize=6, label=label)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(conc)
    ax2.set_xticklabels([str(c) for c in conc], rotation=45)
    ax2.set_yticks(range(6))
    ax2.set_ylim(-0.4, 5.4)
    ax2.set_xlabel("Concurrency (requests)")
    ax2.set_ylabel("Speculation length K (tokens)")
    ax2.grid(True, color="#D9D9D9", linewidth=0.6)
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig8_costmodel.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out_dir / "fig8_costmodel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", nargs="+", required=True, help="E2 run directories with random-prompt rows")
    ap.add_argument("--validate", nargs="+", required=True, help="E2 run directories with Spec-Bench rows")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "summary" / "e4_costmodel_eval.json")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "figures")
    args = ap.parse_args()

    d = prepare(load(rows_paths(args.fit)))
    g = grid_means(prepare(load(rows_paths(args.validate)), specbench=True))

    res = {"fit_runs": [Path(p).name for p in args.fit],
           "validate_runs": [Path(p).name for p in args.validate], "models": {}}
    for name in MODELS:
        m = fit_model(d, name)
        res["models"][name] = {**fit_errors(d, name), "specbench_tpot": specbench_tpot(m, g, d.B.max()),
                               "drop_point": drop_point(m, g)}

    best = min(MODELS, key=lambda n: res["models"][n]["specbench_tpot"]["overall"]["mape"])
    res["best_on_specbench"] = best
    drops = {n: res["models"][n]["drop_point"] for n in MODELS}
    plot({n: fit_model(d, n) for n in MODELS}, g, drops, best, args.fig_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
