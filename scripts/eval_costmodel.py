"""E4: held-out evaluation of the step-time cost model and the best-K drop-point check.

Usage:
  python scripts/eval_costmodel.py --fit results/raw/e2/20261110_021734 results/raw/e2/20261110_042842 \
      --validate results/raw/e2/20261110_005501 results/raw/e2/20261110_064430 results/raw/e2/20261110_171854
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec5090.costmodel.fit import fit

MODELS = {"linear": ("linear", 40.0), "knee32": ("knee", 32.0), "knee40": ("knee", 40.0)}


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