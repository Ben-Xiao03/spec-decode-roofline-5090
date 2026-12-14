# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy", "pyyaml"]
# ///
"""Break the held-out E7 goodput replays down by Spec-Bench task.

The script pools requests over the three replay seeds, reports per-task latency
and SLO metrics for each policy, computes paired TPOT speedups at moderate load,
and writes the two-panel report figure.

Run from the repository root:

    python scripts/analyze_per_task.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import yaml

try:  # Support both ``python scripts/...`` and module-style imports.
    from scripts.summarize_goodput import met
except ModuleNotFoundError:  # pragma: no cover - depends on invocation style
    from summarize_goodput import met


REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = {
    "moderate": REPO / "results" / "raw" / "e7" / "20261110_153312_main",
    "high": REPO / "results" / "raw" / "e7" / "20261110_162559_high",
}
DEFAULT_SUMMARIES = {
    "moderate": REPO / "results" / "summary" / "e7_goodput_main.json",
    "high": REPO / "results" / "summary" / "e7_goodput_high.json",
}
POLICIES = ("nosd", "k3", "doc_table", "ours_profile")
TASKS = ("translation", "summarization", "qa", "math_reasoning", "rag", "mt_bench")
SEEDS = (101, 102, 103)

# Okabe-Ito: blue, orange, bluish green, and neutral grey.
COLORS = {
    "nosd": "#999999",
    "k3": "#0072B2",
    "doc_table": "#E69F00",
    "ours_profile": "#009E73",
}
LABELS = {
    "nosd": "No SD",
    "k3": "K=3",
    "doc_table": "Documented table",
    "ours_profile": "Profile table",
}
TASK_LABELS = {
    "translation": "Translation",
    "summarization": "Summarization",
    "qa": "QA",
    "math_reasoning": "Math reasoning",
    "rag": "RAG",
    "mt_bench": "MT-Bench",
}


def _display_path(path: Path) -> str:
    """Return a repository-relative path when possible."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path.resolve())


def _load_requests(run_dir: Path) -> dict[str, dict[int, list[dict]]]:
    """Load policies and attach the canonical task from each arrival trace.

    A handful of failed overload requests omit their task and latency fields.
    The trace is therefore the canonical source of the task label. Every policy
    response is checked against it before the records can be paired.
    """
    data: dict[str, dict[int, list[dict]]] = {policy: {} for policy in POLICIES}
    for seed in SEEDS:
        trace_path = run_dir / f"trace_seed{seed}.json"
        trace = json.loads(trace_path.read_text())
        for policy in POLICIES:
            path = run_dir / f"{policy}_seed{seed}.json"
            requests = json.loads(path.read_text())["requests"]
            if len(requests) != len(trace):
                raise AssertionError(
                    f"{path}: {len(requests)} responses for {len(trace)} trace requests"
                )

            normalized = []
            for i, (request, arrival) in enumerate(zip(requests, trace)):
                if request["question_id"] != arrival["question_id"]:
                    raise AssertionError(f"{path}: question_id mismatch at request {i}")
                if request["arrival_s"] != arrival["t"]:
                    raise AssertionError(f"{path}: arrival_s mismatch at request {i}")
                if request.get("task", arrival["task"]) != arrival["task"]:
                    raise AssertionError(f"{path}: task mismatch at request {i}")
                row = dict(request)
                row["task"] = arrival["task"]
                normalized.append(row)
            data[policy][seed] = normalized
    return data


def _latencies(requests: Iterable[dict], key: str) -> np.ndarray:
    """Return finite latency values from successful requests."""
    values = [r.get(key) for r in requests if r.get("ok") and r.get(key) is not None]
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def summarize_requests(requests: list[dict], slo: dict) -> dict:
    """Compute the requested pooled metrics for one task and policy."""
    tpot = _latencies(requests, "tpot_ms")
    ttft = _latencies(requests, "ttft_ms")
    if not requests:
        raise ValueError("cannot summarize an empty request group")
    return {
        "n_requests": len(requests),
        "tpot_p50_ms": float(np.percentile(tpot, 50)) if tpot.size else None,
        "tpot_p90_ms": float(np.percentile(tpot, 90)) if tpot.size else None,
        "ttft_p50_ms": float(np.percentile(ttft, 50)) if ttft.size else None,
        "slo_attainment": float(np.mean([met(r, slo) for r in requests])),
    }


def summarize_run(data: dict[str, dict[int, list[dict]]], slo: dict) -> dict:
    """Summarize one load level over all seeds."""
    result = {"seeds": list(SEEDS), "tasks": {}}
    for task in (*TASKS, "all_tasks"):
        result["tasks"][task] = {}
        for policy in POLICIES:
            pooled = [r for seed in SEEDS for r in data[policy][seed]]
            requests = pooled if task == "all_tasks" else [r for r in pooled if r["task"] == task]
            result["tasks"][task][policy] = summarize_requests(requests, slo)
    return result


def _assert_paired(a: list[dict], b: list[dict], label: str) -> None:
    """Check that two policy replays contain the same requests in the same order."""
    if len(a) != len(b):
        raise AssertionError(f"{label}: request counts differ ({len(a)} != {len(b)})")
    for i, (left, right) in enumerate(zip(a, b)):
        if left["question_id"] != right["question_id"]:
            raise AssertionError(f"{label}: question_id mismatch at request {i}")
        if left["arrival_s"] != right["arrival_s"]:
            raise AssertionError(f"{label}: arrival_s mismatch at request {i}")


def paired_tpot_ratios(
    data: dict[str, dict[int, list[dict]]], numerator: str, denominator: str, task: str
) -> np.ndarray:
    """Return request-level TPOT(numerator) / TPOT(denominator) ratios."""
    ratios = []
    for seed in SEEDS:
        left = data[numerator][seed]
        right = data[denominator][seed]
        _assert_paired(left, right, f"seed {seed}, {numerator}/{denominator}")
        for a, b in zip(left, right):
            if a["task"] != task:
                continue
            a_tpot, b_tpot = a.get("tpot_ms"), b.get("tpot_ms")
            if a_tpot is None or b_tpot is None or not a.get("ok") or not b.get("ok"):
                continue
            if not np.isfinite(a_tpot) or not np.isfinite(b_tpot) or b_tpot <= 0:
                continue
            ratios.append(a_tpot / b_tpot)
    return np.asarray(ratios, dtype=float)


def bootstrap_median(values: np.ndarray, n_resamples: int = 10_000) -> dict:
    """Return a median and request-level percentile bootstrap interval."""
    if values.size == 0:
        raise ValueError("cannot bootstrap an empty array")
    # A fresh generator for every comparison makes results independent of loop order.
    rng = np.random.default_rng(0)
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    bootstraps = np.median(values[indices], axis=1)
    return {
        "n_pairs": int(values.size),
        "median": float(np.median(values)),
        "bootstrap_ci_95": [
            float(np.percentile(bootstraps, 2.5)),
            float(np.percentile(bootstraps, 97.5)),
        ],
    }


def paired_speedups(data: dict[str, dict[int, list[dict]]], n_resamples: int = 10_000) -> dict:
    """Compute the two requested moderate-load paired comparisons by task."""
    result = {}
    for task in TASKS:
        result[task] = {
            # Larger than one means K=3 has lower TPOT.
            "k3_over_nosd": bootstrap_median(
                paired_tpot_ratios(data, "nosd", "k3", task), n_resamples
            ),
            # Larger than one means K=3 beats the documented table.
            "k3_over_doc_table": bootstrap_median(
                paired_tpot_ratios(data, "doc_table", "k3", task), n_resamples
            ),
        }
    return result


def validate_all_tasks(load: str, summary: dict, goodput_path: Path) -> None:
    """Require pooled SLO attainment to match the committed goodput summary."""
    goodput = json.loads(goodput_path.read_text())
    for policy in POLICIES:
        actual = summary["tasks"]["all_tasks"][policy]["slo_attainment"]
        expected = goodput["policies"][policy]["slo_attainment"]
        if not np.isclose(actual, expected, rtol=0.0, atol=1e-15):
            raise AssertionError(
                f"{load}/{policy}: pooled SLO attainment {actual} != goodput summary {expected}"
            )


def plot_figure(result: dict, prefix: Path) -> None:
    """Write the two-panel per-task figure as PDF and 200-DPI PNG."""
    speedups = result["paired_speedups_moderate"]
    order = sorted(TASKS, key=lambda task: speedups[task]["k3_over_nosd"]["median"])
    y = np.arange(len(order))

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 5.2), constrained_layout=True)

    values = np.array([speedups[task]["k3_over_nosd"]["median"] for task in order])
    intervals = np.array([speedups[task]["k3_over_nosd"]["bootstrap_ci_95"] for task in order])
    errors = np.vstack((values - intervals[:, 0], intervals[:, 1] - values))
    left.errorbar(
        values,
        y,
        xerr=errors,
        fmt="o",
        color=COLORS["k3"],
        ecolor=COLORS["k3"],
        markersize=6,
        capsize=3,
        linewidth=1.5,
    )
    left.axvline(1.0, color="#666666", linestyle="--", linewidth=1)
    left.set_yticks(y, [TASK_LABELS[task] for task in order])
    left.set_xlabel("Paired TPOT speedup (×, no SD / K=3)")
    left.set_ylabel("Spec-Bench task")
    left.text(-0.12, 1.03, "(a)", transform=left.transAxes, fontweight="bold")
    left.grid(axis="x", color="#DDDDDD", linewidth=0.7)
    left.grid(axis="y", visible=False)

    moderate = result["loads"]["moderate"]["tasks"]
    shown_policies = ("nosd", "k3", "doc_table")
    height = 0.22
    offsets = (-height, 0.0, height)
    for policy, offset in zip(shown_policies, offsets):
        attainment = [100 * moderate[task][policy]["slo_attainment"] for task in order]
        right.barh(
            y + offset,
            attainment,
            height=height,
            color=COLORS[policy],
            label=LABELS[policy],
        )
    right.set_yticks(y, [TASK_LABELS[task] for task in order])
    right.set_xlabel("SLO attainment at moderate load (%)")
    right.set_ylabel("Spec-Bench task")
    right.set_xlim(0, 105)
    right.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=len(shown_policies),
    )
    right.text(-0.12, 1.03, "(b)", transform=right.transAxes, fontweight="bold")
    right.grid(axis="x", color="#DDDDDD", linewidth=0.7)
    right.grid(axis="y", visible=False)

    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_result(
    runs: dict[str, Path], goodput_summaries: dict[str, Path], slo: dict, n_resamples: int
) -> dict:
    """Load both runs, compute all metrics, and validate pooled SLO values."""
    loaded = {load: _load_requests(path) for load, path in runs.items()}
    result = {
        "slo": {"ttft_ms": slo["ttft_ms"], "tpot_ms": slo["tpot_ms"]},
        "policies": list(POLICIES),
        "task_order": list(TASKS),
        "loads": {},
    }
    for load, data in loaded.items():
        load_summary = summarize_run(data, slo)
        load_summary["run_dir"] = _display_path(runs[load])
        validate_all_tasks(load, load_summary, goodput_summaries[load])
        result["loads"][load] = load_summary
    result["paired_speedups_moderate"] = paired_speedups(loaded["moderate"], n_resamples)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moderate", type=Path, default=DEFAULT_RUNS["moderate"])
    parser.add_argument("--high", type=Path, default=DEFAULT_RUNS["high"])
    parser.add_argument(
        "--out", type=Path, default=REPO / "results" / "summary" / "e7_per_task.json"
    )
    parser.add_argument(
        "--figure", type=Path, default=REPO / "figures" / "fig9_per_task"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap_resamples <= 0:
        raise ValueError("--bootstrap-resamples must be positive")
    slo = yaml.safe_load((REPO / "configs" / "slo.yaml").read_text())
    runs = {"moderate": args.moderate, "high": args.high}
    result = build_result(runs, DEFAULT_SUMMARIES, slo, args.bootstrap_resamples)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    plot_figure(result, args.figure)

    for task in sorted(
        TASKS,
        key=lambda name: result["paired_speedups_moderate"][name]["k3_over_nosd"]["median"],
        reverse=True,
    ):
        stats = result["paired_speedups_moderate"][task]["k3_over_nosd"]
        print(
            f"{task:16s} K=3/no-SD speedup {stats['median']:.3f}x "
            f"[{stats['bootstrap_ci_95'][0]:.3f}, {stats['bootstrap_ci_95'][1]:.3f}]"
        )
    print(f"wrote {args.out}")
    print(f"wrote {args.figure.with_suffix('.pdf')} and {args.figure.with_suffix('.png')}")


if __name__ == "__main__":
    main()
