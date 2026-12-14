"""Tag the Weights & Biases runs so baseline and optimized runs are easy to filter and compare.

Every run gets the experiment (E2 closed-loop grid or E7 open-loop goodput), the workload or split, and its
setting. No-SD runs are tagged `baseline`; fixed K=3, the policy selected on the calibration split, is tagged
`optimized`. Run names follow `<experiment>-<setting>-<timestamp>` as written by run_fixed_k_grid.py and
run_goodput.py.

Usage (after `wandb login`):
    python scripts/tag_wandb_runs.py           # print the planned tags
    python scripts/tag_wandb_runs.py --apply   # write them to W&B
"""

from __future__ import annotations

import argparse
import os

ENTITY = os.environ.get("WANDB_ENTITY", "lyuxuanyi-columbia-university")
PROJECT = os.environ.get("WANDB_PROJECT", "specdec-5090")

# Workload or split of each run group, keyed by the group timestamp.
GROUP_TAGS = {
    "20261110_001823": ["random-prompts"],
    "20261110_005501": ["spec-bench", "calibration"],
    "20261110_064430": ["spec-bench", "calibration"],
    "20261110_171854": ["spec-bench", "calibration"],
    "20261110_021734": ["random-prompts", "ctx512"],
    "20261110_042842": ["random-prompts", "ctx2k"],
    "20261110_180529": ["spec-bench", "calibration", "dynamic-overhead-control"],
    "20261110_153312": ["spec-bench", "held-out", "moderate-load"],
    "20261110_162559": ["spec-bench", "held-out", "high-load"],
    "20261110_182506": ["spec-bench", "calibration", "moderate-load", "policy-selection"],
    "20261110_185355": ["spec-bench", "calibration", "high-load", "policy-selection"],
}


def setting_tags(setting: str) -> list[str]:
    if setting == "nosd":
        return ["baseline", "no-sd"]
    if setting in {f"k{k}" for k in range(6)}:
        tags = ["speculative", "fixed-k", setting]
        return tags + ["optimized"] if setting == "k3" else tags
    if setting == "doc_table":
        return ["speculative", "dynamic-table", "vllm-documented-table"]
    if setting in ("ours_profile", "ours_lookup"):
        return ["speculative", "dynamic-table", setting.replace("ours_", "") + "-table"]
    if setting.startswith("v2_"):
        return ["speculative", "dynamic-table", "queue-aware" if "queue" in setting else "batch-only"]
    return ["speculative", setting]


def planned_tags(name: str) -> list[str]:
    parts = name.split("-")
    experiment, setting, stamp = parts[0], "-".join(parts[1:-1]), parts[-1]
    return sorted(set([experiment] + GROUP_TAGS.get(stamp, []) + setting_tags(setting)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the tags (default: dry run)")
    args = ap.parse_args()

    import wandb

    runs = wandb.Api().runs(f"{ENTITY}/{PROJECT}")
    for run in runs:
        if "historical-import" in run.tags:
            continue  # Archive names are not live benchmark settings.
        tags = sorted(set(run.tags) | set(planned_tags(run.name)))
        print(f"{run.name:<40} {', '.join(tags)}")
        if args.apply and tags != sorted(run.tags):
            run.tags = tags
            run.update()
    print("applied" if args.apply else "dry run: pass --apply to write the tags")


if __name__ == "__main__":
    main()
