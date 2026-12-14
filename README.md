# HPML Final Project: When Does Speculative Decoding Stop Paying Off? Roofline-Guided Speculation-Length Control in vLLM on an RTX 5090

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

[![Unit Tests](https://github.com/justLxy/spec-decode-roofline-5090/actions/workflows/tests.yml/badge.svg)](https://github.com/justLxy/spec-decode-roofline-5090/actions/workflows/tests.yml)

---

## Team Information

- **Team ID:** 23
- **Members:**
  - Xuanyi Lyu (xl3693, GitHub: [@justLxy](https://github.com/justLxy)): coordination and experiment design, vLLM integration of dynamic speculation and the speculation-length policies
  - Jinyi Wang (jw3859, GitHub: [@chihiro1412](https://github.com/chihiro1412)): pinned environment and no-SD baseline, RTX 5090 roofline analysis and the per-task breakdown of the goodput replays
  - Yuanyi Liu (yl6431, GitHub: [@leoyliu](https://github.com/leoyliu)): decode-step profiling analysis, held-out evaluation of the step-time cost model and consistency tests for the result summaries
  - Yunhao Xiao (yx3063, GitHub: [@Ben-Xiao03](https://github.com/Ben-Xiao03)): Spec-Bench split and arrival traces, correctness and task-quality checks, and the result tables
  - Boshu Dou (bd2847, GitHub: [@CodyKen](https://github.com/CodyKen)): held-out goodput evaluation, the timeline demo, CI and the reproduction tests

### Contribution Statements

- **Xuanyi Lyu:** I coordinated the project and drafted the experiment plan with the team, including the calibration and held-out split and the three hypotheses we registered in the proposal. I integrated EAGLE-3 dynamic speculation into vLLM 0.29.0 with the two patches in `scripts/patch_vllm.py`, and I built the profile, lookup and queue-aware K tables in `src/specdec5090/policy/` on top of the step-time cost model in `src/specdec5090/costmodel/`. I led workflow steps 04 and 05.
- **Jinyi Wang:** I worked on the pinned environment and the no-SD baseline that every later comparison uses (step 01). For finding the bottleneck (step 03), I wrote `scripts/plot_roofline.py`, which places the measured decode GEMMs on the RTX 5090 roofline with its 117 FLOP/byte ridge point. I also wrote `scripts/analyze_per_task.py` and `tests/test_per_task.py`, which split the held-out goodput replays by Spec-Bench task and show the largest TPOT speedup on math (2.28x) and the smallest on translation (1.65x).
- **Yuanyi Liu:** I worked on the profiling analysis of the decode step (step 03), where linear-layer GEMMs take 86% of a step at one request and grow 42% from 32 to 48 requests. I wrote `scripts/eval_costmodel.py`, which tests the step-time cost models on held-out concurrencies and on Spec-Bench and shows that the knee-shaped models fit better but place the drop to K = 1 at the wrong concurrency (step 08). I also wrote `tests/test_summaries.py`, which checks every result summary and K table for internal consistency.
- **Yunhao Xiao:** I worked on the workload side of the measurements (step 02): the per-task Spec-Bench calibration and test split and the open-loop arrival traces used in the goodput replays. For validation (step 07), I worked on the token-matching correctness check and the paired GSM8K and HumanEval comparisons against the −1 pp non-inferiority margin. I wrote `scripts/export_tables.py`, which turns the result summaries into the tables in `docs/results_tables.md`.
- **Boshu Dou:** I worked on the held-out end-to-end evaluation (step 06), in which fixed K = 3 raised SLO goodput 1.88x at moderate load and 2.74x at high load over no SD. I wrote the timeline demo in `demo/plot_timeline.py`, which replays one overloaded trace and shows the waiting queue growing once the dynamic tables switch to K = 0 (step 08). I also set up the GitHub Actions workflow in `.github/workflows/tests.yml` and wrote the raw-to-summary reproduction tests in `tests/test_reproduce_summaries.py`.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/justLxy/spec-decode-roofline-5090 |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090 |
| Final report | [`deliverables/Team23_HPML_Final_Report.pdf`](deliverables/Team23_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team23_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We optimize **inference**: decoding with Llama-3.1-8B-Instruct served by vLLM on one NVIDIA RTX 5090. At small batch sizes each decode step is bound by **memory bandwidth**, because every step streams 15 GB of linear-layer weights, so speculative decoding with an EAGLE-3 draft head can verify K drafted tokens almost for free. Verification multiplies the tokens per step to B(K+1), and on the 5090 the GEMMs leave the bandwidth roof at about 32 to 48 tokens per step, far below the ridge point of 117 FLOP/byte, which corresponds to about 117 tokens per step. We measure where speculation stops paying off as concurrency grows and test whether a speculation-length policy built from profiling data improves SLO goodput over no speculation, the best fixed K and vLLM's documented dynamic table.

---

## 2. Model and Setup

- **Model:** `meta-llama/Llama-3.1-8B-Instruct` (BF16, revision `0e9e39f2`) as the target and `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (revision `ada412b6`, 0.85 GB) as the draft head
- **Framework:** vLLM 0.29.0 with Model Runner V2 and FULL plus PIECEWISE CUDA graphs, PyTorch 2.13.0 (CUDA 12.9 build), FlashInfer 0.6.18, Triton 3.7.1, lm-evaluation-harness 0.4.13
- **Dataset:**
  - [Spec-Bench](https://github.com/hemingkx/Spec-Bench) (Apache-2.0): 480 prompts in 6 tasks, split 40/40 per task into calibration and test sets (`configs/splits/specbench_split.json`)
  - Random token prompts of 512 and 2,048 tokens from `vllm bench`, used for step-time calibration
  - GSM8K test set (1,319 problems, MIT) and HumanEval (164 problems, MIT) through lm-evaluation-harness
- **Changes from the upstream implementation:** two patches to vLLM 0.29.0 in `scripts/patch_vllm.py`. The first fixes a start-up crash of dynamic speculative decoding under Model Runner V2: vLLM expanded the CUDA-graph sizes of every graph manager for each K in the table, including the manager of the draft model, which processes one token per request. This gave zero or negative query lengths and crashed start-up for the documented EAGLE-3 table and for tables that contain K = 0. The second adds an opt-in queue-aware rule: when `SPECDEC5090_PRESSURE_TABLE` holds a second `[[start, end, K], ...]` table, the scheduler uses it while requests are waiting. Without the variable the scheduler behaves as upstream.
- **Hardware:** 1x NVIDIA GeForce RTX 5090 (32 GB, sm_120, 1.79 TB/s, 209.5 dense BF16 TFLOPS), driver 580.159.03, AMD EPYC 7K62 with 24 vCPUs, Ubuntu 24.04, Python 3.12, rented on Vast.ai. The instance fingerprint is in `results/summary/env_vast5090.txt`.

All configurations use greedy decoding, prefix caching off and a KV cache fixed at 9.5 GiB, so the maximum K does not change KV capacity. SLOs are fixed in `configs/slo.yaml`: a request counts toward goodput only if its TTFT is at most 1,000 ms and its TPOT is at most 20 ms.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** vLLM 0.29.0 without speculative decoding and without a draft model loaded. TPOT is 10.1 ms for a single request and 29.4 ms at 64 concurrent requests on Spec-Bench prompts. On held-out Spec-Bench traces at moderate load it reaches a goodput of 3.90 req/s, with 52.6% of requests meeting the SLO.
- **Bottleneck:** at one token per step the linear layers run at 1.71 TB/s, 95% of peak bandwidth, so decode is memory-bandwidth bound. Nsight Systems shows at most 0.27 ms of GPU idle time per decode step, which rules out CPU scheduling as the limit. A cuBLAS microbenchmark of all linear layers reproduces a step in GEMM time from 11.5 ms at 32 tokens per step to 15.9 ms at 48, where the kernels reach only 45 TFLOP/s. Under overload a second factor appears: steps that contain chunked prefill are capped at 2,048 tokens and take about 160 ms for both K = 0 and K = 3, so verification tokens displace prefill tokens instead of adding time.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Decode is bandwidth bound at small batch, so verifying a few drafted tokens costs little extra time | EAGLE-3 speculation with fixed K = 3, the best fixed K on the calibration split | Lower TPOT and higher goodput until verification reaches the GEMM knee | TPOT at one request falls from 10.10 to 5.92 ms; goodput rises 1.9x at moderate load and 2.7x at high load |
| H1: the knee at 32 to 48 tokens per step makes the best K fall at a lower concurrency than vLLM's documented table assumes | 5090-specific K tables from profiling and from a calibrated step-time model | Best K drops below the documented K; the model places the drop to K = 1 within one grid step | Supported. Best K is 3 or 4 up to 32 requests and 1 from 48. The documented table keeps K = 5 up to 16 and K = 3 at 48 to 64 and is slower than the best fixed K at every concurrency from 4 to 64 requests. The linear model predicts the drop at 48 requests, as measured |
| H2: a profile-derived dynamic table beats the best fixed K and the documented table on SLO goodput | Profile-rule and lookup tables loaded into vLLM's dynamic speculative decoding | Higher goodput with a 95% CI that excludes zero | Not supported. Equal to K = 3 at moderate load (difference -0.004 req/s) and 0.77 req/s lower at high load |
| Under queueing, verification tokens replace prefill tokens, so larger K is cheap while requests wait | Queue-aware rule (scheduler patch) that switches to a second table when the queue is not empty | Recover the loss of batch-only tables under overload | Better than the batch-only table on the calibration high-load traces (2.31 vs 2.15 req/s) but below fixed K = 3 (2.62 req/s), so fixed K = 3 was selected |

---

## 4. Results Summary

Baseline is no speculative decoding; optimized is EAGLE-3 with fixed K = 3, the policy selected on the calibration split.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Goodput, held-out traces, moderate load (req/s) | 3.90 [3.57, 4.23] | 7.32 [6.69, 7.96] | 1.88x | `results/summary/e7_goodput_main.json`, W&B group `E7-20261110_153312` |
| Goodput, held-out traces, high load (req/s) | 1.13 [0.80, 1.47] | 3.11 [2.55, 3.66] | 2.74x | `results/summary/e7_goodput_high.json`, W&B group `E7-20261110_162559` |
| SLO attainment, moderate load | 52.6% | 98.8% | +46.2 pp | `results/summary/e7_goodput_main.json` |
| Latency: TPOT p50, moderate load (ms) | 19.4 | 9.2 | -53% | `results/summary/e7_goodput_main.json` |
| Latency: mean TPOT, 1 request, Spec-Bench (ms) | 10.10 | 5.92 | -41% | `results/summary/e2_specbench.csv`, W&B group `E2-20261110_005501` |
| Latency: mean TPOT, 32 requests, Spec-Bench (ms) | 17.97 | 15.15 | -16% | `results/summary/e2_specbench.csv` |
| Throughput, 32 requests, Spec-Bench (output tok/s) | 1,469 | 1,783 | +21% | `results/summary/e2_specbench.csv` |
| Task metric: GSM8K exact match | 84.91% | 84.76% | -0.15 pp [-1.06, +0.76] | `results/summary/e9_quality_20261110_200444.json` |
| Task metric: HumanEval pass@1 | 68.90% | 67.68% | -1.22 pp [-3.05, 0.00] | `results/summary/e9_quality_20261110_202457.json` |
| KV cache capacity at a fixed 9.5 GiB (tokens) | 77,824 | 75,456 | -3% | `results/summary/e0_smoke_20261110_001104.json` |
| Model size on disk (GB) | 16.1 | 16.9 | +0.85 GB draft head | Hugging Face revisions above |

Brackets are 95% confidence intervals: seed-level t intervals for goodput, t intervals over three repetitions for TPOT and paired bootstrap intervals for accuracy.

**Measurement method:** closed-loop sweeps run each (setting, concurrency) point three times after one warm-up run, with max(16, 4 x concurrency) prompts per run. Spec-Bench requests stop at EOS or 256 tokens, and random-prompt requests generate exactly 256 tokens with EOS ignored. Open-loop replays send the same Spec-Bench test requests at the same arrival times to every policy, using three held-out seeds of 180 s each with a rate that rises and falls. The client measures TTFT and TPOT from streamed token timestamps, so all timings are end to end. Nsight Systems profiles cover 64 engine steps per configuration, and the GEMM microbenchmark averages 50 iterations after 5 warm-up iterations, timed with CUDA events between synchronizations.

**Headline result:** EAGLE-3 with a fixed K = 3 raised the SLO goodput of Llama-3.1-8B on one RTX 5090 from 3.90 to 7.32 req/s on held-out Spec-Bench traces. vLLM's documented dynamic table and our profile-derived tables did not beat fixed K = 3 and fell about 0.75 req/s behind it under overload.

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE
├── requirements.txt          # pinned versions used for the reported results
├── pyproject.toml            # the specdec5090 package and its test settings
├── configs/                  # pinned environment, sweep grid, SLOs, documented table, chat template, split
├── scripts/
│   ├── setup_remote.sh       # GPU instance setup: venv, vLLM 0.29.0, package, vLLM patches
│   ├── download_models.sh    # pinned model revisions
│   ├── patch_vllm.py         # the two vLLM patches
│   ├── smoke_test.py         # E0 software-path checks, KV capacity, cold start
│   ├── run_fixed_k_grid.py   # E1/E2 closed-loop sweeps
│   ├── run_profile.py        # E3 Nsight Systems capture; analyze_profile.py splits decode steps
│   ├── gemm_microbench.py    # E3 cuBLAS GEMM microbenchmark
│   ├── fit_costmodel.py      # E4 step-time model; eval_costmodel.py evaluates it (Fig. 8)
│   ├── run_goodput.py        # E7 open-loop replays; summarize_goodput.py computes goodput and CIs
│   ├── check_correctness.py  # E8 greedy token matching
│   ├── run_quality.py        # E9 GSM8K and HumanEval
│   ├── analyze_per_task.py   # E7 results by Spec-Bench task (Fig. 9)
│   ├── make_figures.py       # Figs. 1 to 5; plot_roofline.py draws Fig. 6
│   ├── make_report_figures.py# figures of the final report
│   ├── export_tables.py      # docs/results_tables.md
│   ├── quickstart.sh         # headline result from committed logs, no GPU
│   └── tag_wandb_runs.py     # baseline and optimized tags on the W&B runs
├── src/specdec5090/
│   ├── bench/                # vllm serve launcher, closed-loop sweep, open-loop trace replay
│   ├── costmodel/            # T(B, L, K) fitting
│   ├── policy/               # K tables and the queue-aware rule
│   ├── workloads/            # Spec-Bench loading and the calibration/test split
│   ├── analysis/             # confidence intervals and bootstrap
│   ├── tracking/             # run metadata and W&B logging
│   └── roofline.py           # RTX 5090 and H100 roofline constants
├── demo/                     # timeline of one replay (Fig. 7)
├── data/                     # Spec-Bench questions and the processed split
├── results/
│   ├── raw/                  # per-run outputs of E2 and per-request outputs of E7
│   └── summary/              # CSV and JSON summaries used by every table and figure
├── figures/                  # Figs. 1 to 9 and figures/report/
├── docs/                     # instance setup notes and generated result tables
├── tests/                    # unit and reproduction tests (run in CI)
└── deliverables/             # final report and presentation
```

---

## 6. How to Reproduce

### 6.1 Environment

Analysis, figures and tests run on any machine without a GPU:

```bash
git clone https://github.com/justLxy/spec-decode-roofline-5090.git
cd spec-decode-roofline-5090
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest
```

GPU experiments run on a Linux instance with one RTX 5090 (setup notes in [docs/vastai_setup.md](docs/vastai_setup.md)):

```bash
git clone https://github.com/justLxy/spec-decode-roofline-5090.git /workspace/hpml && cd /workspace/hpml
bash scripts/setup_remote.sh          # venv, vLLM 0.29.0 (cu129), project package, vLLM patches
hf auth login                         # Llama-3.1 is gated
wandb login
bash scripts/download_models.sh       # pinned revisions, sha256 printed after download
bash scripts/collect_env.sh           # GPU UUID, driver, clocks and package versions
```

**Requirements:** Python 3.11 or newer (3.12 used), CUDA 12.9 wheels with driver 580 or newer, and a GPU with 32 GB of memory and sm_120 support for the serving experiments.

### 6.2 Data

```bash
mkdir -p data/raw/specbench && curl -L -o data/raw/specbench/question.jsonl \
  https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl
python -m specdec5090.workloads.specbench --question-file data/raw/specbench/question.jsonl --out-dir data/processed
```

The Spec-Bench questions (Apache-2.0) and the fixed split are already committed under `data/`. Random prompts are generated by `vllm bench`, and lm-evaluation-harness downloads GSM8K and HumanEval.

### 6.3 Baseline and Optimized Runs

```bash
# Closed-loop grid: no SD (baseline), fixed K = 0..5 and the documented table on Spec-Bench and random prompts
python scripts/run_fixed_k_grid.py --settings nosd,k0,k1,k2,k3,k4,k5,doc_table --contexts specbench,ctx512,ctx2k --reps 3
# Open-loop goodput on held-out traces: no SD (baseline), fixed K = 3 (optimized) and the dynamic tables
python scripts/run_goodput.py --policies nosd,k3,doc_table,ours_profile,ours_lookup --seeds 101,102,103 --rate-lo 1 --rate-hi 14
python scripts/run_goodput.py --policies nosd,k3,doc_table,ours_profile,ours_lookup --seeds 101,102,103 --rate-lo 2 --rate-hi 30 --tag high
python scripts/summarize_goodput.py results/raw/e7/<run> --out results/summary/e7_goodput_<load>.json
```

| Experiment | Command (on the GPU instance) | Summary in `results/summary/` |
| --- | --- | --- |
| E0 smoke test, KV capacity, cold start | `python scripts/smoke_test.py` | `e0_smoke_*.json` |
| E1/E2 closed-loop fixed-K grid | `run_fixed_k_grid.py` as above, then `python scripts/summarize_grid.py <rows.jsonl> ... --out <csv>` | `e1_nosd.csv`, `e2_*.csv` |
| E4 step-time cost model | `python scripts/fit_costmodel.py --fit <random-prompt rows> --validate <Spec-Bench rows> --kind knee --out ...`, then `python scripts/eval_costmodel.py --fit results/raw/e2/20261110_021734 results/raw/e2/20261110_042842 --validate results/raw/e2/20261110_005501 results/raw/e2/20261110_064430 results/raw/e2/20261110_171854` | `e4_costmodel_*.json` |
| E7 open-loop goodput | `run_goodput.py` and `summarize_goodput.py` as above | `e7_goodput_*.json` |
| E7 per-task breakdown | `python scripts/analyze_per_task.py` | `e7_per_task.json` |

### 6.4 Evaluation

```bash
python scripts/check_correctness.py --settings k3,doc_table --n 200     # E8 greedy token matching vs no SD
HF_ALLOW_CODE_EVAL=1 python scripts/run_quality.py --policy k3          # E9 GSM8K and HumanEval, paired with no SD
```

### 6.5 Profiling

```bash
python scripts/run_profile.py --settings nosd,k0,k1,k3 --concurrency 1,16,32,48 --context ctx512
python scripts/analyze_profile.py data/traces/<run> --out results/summary/e3_breakdown_<run>.json
python scripts/gemm_microbench.py --out results/summary/e3_gemm_microbench.json
# open a .nsys-rep trace in Nsight Systems; traces are not committed because of their size
```

### 6.6 Quickstart: Headline Result

These commands reproduce the headline result in Section 4 from the committed replay logs in about 15 seconds on a laptop without a GPU. The script recomputes goodput, confidence intervals and the paired differences against fixed K = 3, then checks them against `results/summary/`:

```bash
pip install -r requirements.txt && pip install -e .
bash scripts/quickstart.sh
python scripts/make_report_figures.py      # figures of the final report, written to figures/report/
```

All other figures are rebuilt from the committed summaries with `python scripts/make_figures.py`, `python scripts/plot_roofline.py`, `python scripts/eval_costmodel.py`, `python scripts/analyze_per_task.py` and `python demo/plot_timeline.py` (see [demo/README.md](demo/README.md)).

**Checkpoints:** not needed. Both models are public Hugging Face checkpoints at the revisions pinned in `configs/env.yaml`, and the project trains no weights.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090
- **Platform:** Weights & Biases
- **Run tags:** baseline runs are tagged `baseline` and the selected optimized policy (fixed K = 3) is tagged `optimized`. Every run also carries its experiment (`E2` or `E7`), workload and split (`spec-bench`, `random-prompts`, `calibration`, `held-out`, `moderate-load`, `high-load`) and setting (`fixed-k`, `k0` to `k5`, `dynamic-table`, `vllm-documented-table`, `profile-table`, `lookup-table`, `queue-aware`). `scripts/tag_wandb_runs.py` applies these tags.
- **Run groups:** `E2-<timestamp>` holds one closed-loop grid with one run per setting, and every grid point is a logged step with TPOT, TTFT, throughput, acceptance length and preemptions. `E7-<timestamp>` holds one replay with one run per policy and logs goodput, SLO attainment and latency percentiles per seed. Each run records the GPU fingerprint, dtype, context, concurrency, warm-up, repetitions and baseline in its config, and W&B collects GPU utilization and memory as system metrics.
- **Report or saved view:** [Team 23: baseline (no SD) vs optimized (EAGLE-3, fixed K = 3)](https://forge.coreweave.com/wandb/lyuxuanyi-columbia-university/specdec-5090/reports/Team-23:-baseline-(no-SD)-vs-optimized-(EAGLE-3,-fixed-K-=-3)--VmlldzoxODQ0MDk1OA==) compares the `baseline` and `optimized` runs: held-out goodput, SLO attainment and median TPOT per trace seed at both loads, and closed-loop TPOT and throughput against concurrency on the Spec-Bench calibration grid.

Profiling (E3), correctness (E8) and quality (E9) results are committed as summaries in `results/summary/`.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** we compared greedy outputs of K = 3 and of the documented table with no SD, token by token, on the first 200 Spec-Bench test prompts at 16 concurrent requests. Outputs matched exactly for 99 and 106 prompts, and the first divergence fell at a median position of about 50 tokens. When both servers run in vLLM's batch-invariant mode, all 123 prompts that had diverged match exactly, so the divergences come from batch-shape-dependent BF16 rounding of near-tied logits and not from a position, KV-cache or sampler error. For task quality we used a preset non-inferiority margin of -1 percentage point on the paired accuracy difference. K = 3 minus no SD is -0.15 pp [-1.06, +0.76] on GSM8K, where 36 of 1,319 answers differ, and -1.22 pp [-3.05, 0.00] on HumanEval, where 2 of 164 problems differ. Both intervals contain zero but extend slightly below -1 pp, so the result is inconclusive under our preset rule.

**Observations:**

- **Speculation with fixed K = 3:** goodput rises from 3.90 to 7.32 req/s at moderate load because a decode step reads the full weights no matter how many tokens it verifies, and an EAGLE-3 step at K = 3 emits 2.13 tokens on average.
- **When speculation stops paying off:** on Spec-Bench prompts speculation is never slower than no SD up to 160 concurrent requests. K = 1 is best from 48 requests on, and at 128 requests no SD, K = 1 and K = 2 lie within each other's confidence intervals. On random prompts, where the acceptance length is only about 1.5, no SD is fastest at 32 requests with 512-token contexts and from 16 requests with 2K contexts, so the acceptance rate moves the break-even point more than context length does.
- **Documented table:** it uses K = 5 up to 16 requests, but acceptance length grows only from 2.13 at K = 3 to 2.29 at K = 5, so the table is 16% slower than K = 3 at 4 requests and 20% slower at 8 requests.
- **Trade-offs:** the draft head costs 0.85 GB of weights and 3% of KV capacity at a fixed budget, and a server with the draft loaded is 4 to 7% slower than no SD even at K = 0. Greedy outputs are no longer bit-identical to no SD unless the slower batch-invariant mode is enabled.
- **What did not work:** tables that lower K as the batch grows, including vLLM's documented table, lost 0.75 to 0.82 req/s against fixed K = 3 under overload. Closed-loop sweeps favor small K at large batches, but under open-loop overload most steps are filled with chunked prefill, and there a larger K adds output tokens without adding step time. Our cost model predicts the drop to K = 1 correctly with its linear form, but its TPOT error on Spec-Bench is 15 to 17% within the fitted range, so we did not derive the final table from it.

![Goodput of each policy on held-out Spec-Bench traces](figures/report/goodput.png)

![Waiting requests, executed K and median TPOT during the high-load replay](figures/report/timeline_high.png)

---

## 9. AI Use Disclosure

*Required. Per the HPML AI Use Policy on CourseWorks. The same block goes in the appendix of the final report.*

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [ ] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| [Tool] | [Use] | [Files or sections] | [Check] |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team23_2026hpml,
  title  = {When Does Speculative Decoding Stop Paying Off? Roofline-Guided Speculation-Length Control in vLLM on an RTX 5090},
  author = {Lyu, Xuanyi and Wang, Jinyi and Liu, Yuanyi and Xiao, Yunhao and Dou, Boshu},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/justLxy/spec-decode-roofline-5090}
}
```

**Contact:** open a GitHub Issue on this repository.
