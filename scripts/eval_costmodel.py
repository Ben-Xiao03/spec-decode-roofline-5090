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