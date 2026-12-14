import json
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.plot_timeline import (
    load_run_data,
    compute_slo_attainment,
    compute_arrival_rate,
    compute_median_tpot,
    compute_spec_metrics,
    build_time_axis,
    align_metric,
)


def test_arrival_rate():
    """Check request arrival rates in fixed windows."""
    requests = [
        {"arrival_s": 1.0},
        {"arrival_s": 2.0},
        {"arrival_s": 6.0},
    ]

    result = compute_arrival_rate(requests, 5)

    assert result == {0: 0.4, 1: 0.2}


def test_median_tpot():
    """Check that missing TPOT values are skipped."""
    requests = [
        {"arrival_s": 1.0, "tpot_ms": 10.0},
        {"arrival_s": 2.0, "tpot_ms": 20.0},
        {"arrival_s": 3.0, "tpot_ms": None},
        {"arrival_s": 4.0, "ok": False},
    ]

    result = compute_median_tpot(requests, 5)

    assert result == {0: 15.0}


def test_missing_spec_counters():
    """Check timelines without speculative decoding."""
    timeline = [
        {"t": 0.0},
        {"t": 1.0},
    ]

    actual_k, al = compute_spec_metrics(timeline, 5)

    assert actual_k == {}
    assert al == {}


def test_zero_k_when_running_without_drafts():
    """Check that windows with running requests but no drafts report K = 0."""
    def sample(t, drafts, running):
        return {
            "t": t,
            "vllm:spec_decode_num_drafts_total": drafts,
            "vllm:spec_decode_num_draft_tokens_total": 3 * drafts,
            "vllm:spec_decode_num_accepted_tokens_total": drafts,
            "vllm:num_requests_running": running,
        }

    timeline = [
        sample(0.0, 0, 1),
        sample(1.0, 10, 1),
        sample(6.0, 10, 5),
        sample(7.0, 10, 5),
        sample(11.0, 10, 0),
        sample(12.0, 10, 0),
    ]

    actual_k, al = compute_spec_metrics(timeline, 5)

    assert actual_k == {0: 3.0, 1: 0.0}
    assert al == {0: 2.0, 1: 1.0}


def test_time_axis():
    """Check the shared time axis."""
    assert build_time_axis(15, 5) == [0, 5, 10]


def test_align_metric():
    """Check alignment with missing windows."""
    metric = {0: 2.0, 2: 4.0}

    result = align_metric(metric, 3, 0.0)

    assert result == [2.0, 0.0, 4.0]


def test_invalid_bin_size():
    """Check rejection of invalid window sizes."""
    with pytest.raises(ValueError):
        build_time_axis(180, 0)


@pytest.mark.parametrize(
    "run_name, summary_name",
    [
        ("20261110_153312_main", "e7_goodput_main.json"),
        ("20261110_162559_high", "e7_goodput_high.json"),
    ]
)
@pytest.mark.parametrize(
    "policy",
    ["nosd", "k3", "doc_table", "ours_profile"]
)
@pytest.mark.parametrize("seed", [101, 102, 103])
def test_goodput_consistency(run_name, summary_name, policy, seed):
    """Compare timeline goodput with the original summaries."""

    run_dir = REPO / "results" / "raw" / "e7" / run_name
    summary_path = REPO / "results" / "summary" / summary_name

    with open(summary_path, "r") as f:
        summary = json.load(f)

    data = load_run_data(run_dir, policy, seed)

    attainment, met_counts = compute_slo_attainment(
        data["requests"], 5, summary["slo"]
    )

    actual_goodput = sum(met_counts.values()) / 180

    seed_index = summary["seeds"].index(seed)

    expected_goodput = (
        summary["policies"][policy]["per_seed"][seed_index]
    )

    assert actual_goodput == pytest.approx(
        expected_goodput, abs=1e-9, rel=0
    )
