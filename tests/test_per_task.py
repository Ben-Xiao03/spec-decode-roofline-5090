"""Checks for the committed per-task goodput analysis."""

import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary"
LOADS = {
    "moderate": "e7_goodput_main.json",
    "high": "e7_goodput_high.json",
}
POLICIES = ("nosd", "k3", "doc_table", "ours_profile")


@pytest.fixture(scope="module")
def per_task():
    return json.loads((SUMMARY / "e7_per_task.json").read_text())


@pytest.mark.parametrize("load,goodput_name", LOADS.items())
def test_all_tasks_slo_attainment_matches_goodput(per_task, load, goodput_name):
    """Pooled per-task output reproduces the existing overall SLO result."""
    goodput = json.loads((SUMMARY / goodput_name).read_text())
    all_tasks = per_task["loads"][load]["tasks"]["all_tasks"]
    for policy in POLICIES:
        assert np.isclose(
            all_tasks[policy]["slo_attainment"],
            goodput["policies"][policy]["slo_attainment"],
            rtol=0.0,
            atol=1e-15,
        ), policy


@pytest.mark.parametrize("load", LOADS)
def test_task_counts_sum_to_all_tasks(per_task, load):
    """Each policy partitions the same arrival traces into the six tasks."""
    tasks = per_task["loads"][load]["tasks"]
    for policy in POLICIES:
        subtotal = sum(
            metrics[policy]["n_requests"]
            for task, metrics in tasks.items()
            if task != "all_tasks"
        )
        assert subtotal == tasks["all_tasks"][policy]["n_requests"]
