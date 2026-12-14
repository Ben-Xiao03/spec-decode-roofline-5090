#!/usr/bin/env bash
# Reproduce the headline goodput result from the committed open-loop replay logs.
# No GPU is needed; this takes about 15 seconds on a laptop.
#
# Usage (from the repository root, after `pip install -r requirements.txt`):
#   bash scripts/quickstart.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
OUT=$(mktemp -d)

for pair in main:20261110_153312_main high:20261110_162559_high; do
  load=${pair%%:*} run=results/raw/e7/${pair#*:}
  # Same reference policy as the committed summaries, so the files can be compared directly.
  python scripts/summarize_goodput.py "$run" --out "$OUT/e7_goodput_$load.json" >/dev/null
  # Paired differences against fixed K=3, the headline comparison.
  python scripts/summarize_goodput.py "$run" --ref k3 --out "$OUT/k3_$load.json" >/dev/null
done

python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
names = {"nosd": "No SD", "k3": "Fixed K=3", "doc_table": "vLLM documented table",
         "ours_profile": "Profile table", "ours_lookup": "Lookup table"}
for load, label in (("main", "moderate load, peak 14 req/s"), ("high", "high load, peak 30 req/s")):
    new = json.load(open(out / f"e7_goodput_{load}.json"))
    old = json.load(open(f"results/summary/e7_goodput_{load}.json"))
    match = all(abs(new["policies"][p]["goodput_rps"] - old["policies"][p]["goodput_rps"]) < 1e-9
                for p in old["policies"])
    print(f"\nGoodput on held-out Spec-Bench traces, {label} (3 seeds, req/s, seed-level 95% CI)")
    for p in names:
        v = new["policies"][p]
        print(f"  {names[p]:<24}{v['goodput_rps']:6.2f}  [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
              f"  SLO attainment {v['slo_attainment']:.1%}")
    diffs = json.load(open(out / f"k3_{load}.json"))["diffs"]
    for other in ("nosd", "doc_table"):
        d = diffs[f"k3 - {other}"]
        lo, hi = d["request_bootstrap_ci"]
        print(f"  K=3 minus {names[other]}: {d['diff_rps']:+.3f} req/s, request-level 95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"  matches results/summary/e7_goodput_{load}.json: {'yes' if match else 'NO'}")
    if not match:
        sys.exit(1)
PY
rm -rf "$OUT"
