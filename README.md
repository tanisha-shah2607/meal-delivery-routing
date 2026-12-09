# Meal Delivery Routing: Attention Model, ALNS and Rolling Horizon

Course project (team of 3) on the Grubhub Meal Delivery Routing Problem instances. The three methods of the
proposal are all implemented here and compared on the same instances, with the same cost function, the same
online simulator rules and the official Grubhub evaluator:

| Method (proposal) | What it is | Report |
|---|---|---|
| (a) attention model | Kool et al. (2019) encoder-decoder routing one courier's orders, paired with the proposal's nearest-courier assignment rule | [ATTENTION_FULL_REPORT.md](ATTENTION_FULL_REPORT.md) |
| (b) ALNS (Jhan Modi) | adaptive large neighborhood search, re-optimizing every 5 minutes online | [ALNS_REPORT.md](ALNS_REPORT.md) |
| (c) rolling horizon | re-solve the known orders every few minutes; own path-cheapest-arc + guided local search, checked against OR-Tools | [ROLLING_HORIZON_REPORT.md](ROLLING_HORIZON_REPORT.md) |

The three are alternative solvers for the same problem, not parts of one system. Each is compared with the
shared baselines: nearest neighbor (the assignment rule the attention model is built on) and greedy
insertion.

## Results: all methods on the full instances

10 held-out test instances (483 to 3,213 orders, all 7 test seeds; settings tuned on the 3 calibration
seeds only), all methods in one batch of runs. Gap = per-instance change in cost per delivered order vs
greedy insertion (negative = better), 95% bootstrap CI over instances; wins = instances better than greedy.
Methods with randomness use 3 seeds (training seeds for the attention model). Every solution is accepted as
FEASIBLE by the official evaluator.

| Method | Gap vs greedy [95% CI] | Wins | Click-to-door (min) | Late % | Food wait (min) | Unserved per run | Wall time per run |
|---|---|---|---|---|---|---|---|
| Nearest neighbor (baseline) | +28.96% [+12.92, +46.59] | 0/10 | 45.80 | 51.8 | 10.75 | 16.1 | 1 s |
| (a) Attention model: nearest courier + attention (as proposed) | +22.43% [+10.57, +35.13] | 0/10 | 44.47 | 49.7 | 8.39 | 8.5 | 8 s |
| (a) Attention model: greedy assignment + attention | +0.14% [−0.34, +0.56] | 2/10 | 39.11 | 38.5 | 3.09 | 0.3 | 17 s |
| Greedy insertion (baseline) | 0 | | 39.12 | 38.6 | 3.04 | 0.3 | 12 s |
| (c) Rolling horizon, proposal settings (5 min, 5 s, 15-min lookahead; 1 seed) | −3.14% [−5.32, −0.90] | 8/10 | 38.28 | 35.9 | 2.13 | 0.3 | 571 s |
| (c) Rolling horizon, tuned (3 min, 2 s, all known orders) | −4.55% [−6.93, −2.39] | 10/10 | 37.84 | 35.2 | 1.70 | 0.3 | 501 s |
| **(b) ALNS (5 s every 5 min)** | **−5.81% [−8.38, −3.37]** | **10/10** | **37.45** | **33.9** | **1.62** | **0.3** | **330 s** |

![full instances](figures/methods_full_instances.png)

* **ALNS is the best method**, on every one of the 10 instances, and it also used the least search time of
  the two optimizers (24 s vs 37 s per simulated hour; both stop a solve early once it stops improving).
* **The rolling horizon beats greedy on all 10 instances** with the tuned setting (8/10 with the proposal's
  literal setting). Planning every known order instead of only those ready within 15 minutes is the setting
  that matters most. Its from-scratch solver matches OR-Tools' PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH on 17
  static snapshots (mean −0.17%: 6 better, 10 equal, 1 worse).
* **The attention model, as proposed, beats the nearest-neighbor baseline** it is built on (−4.2% per
  instance, 9/10 instances, half the unserved orders) and ties greedy when given greedy's assignment. As a
  router it does not beat cheapest insertion on these instances, and the exact optimum shows why: couriers
  rarely hold more than 2 or 3 orders, and cheapest insertion is already optimal in 97 to 99% of the real
  routing decisions (`router_headroom.py`), so no router can gain more than 0.2%.
* The cost per order counts delivered orders only, so the unserved orders are listed next to it.

## Results: all methods on single-courier chunks

The same 100 real held-out chunks per size (one courier given 5, 10 or 20 orders at once), all methods in one
run on one machine (`eval_methods_chunks.py`). Gap vs cheapest insertion (negative = better), 95% CI over
chunks, ms per chunk in parentheses; attention rows are the mean of 3 training seeds.

| Method | 5 orders | 10 orders | 20 orders |
|---|---|---|---|
| Nearest neighbor | +31.52% | +17.74% | +11.26% |
| Attention, retrained (greedy decoding) | −0.22% [−1.1, +0.6] (0.3 ms) | −0.13% [−1.1, +0.8] (0.6 ms) | +0.63% [−0.2, +1.4] (2 ms) |
| Attention, retrained (best of 32 samples) | −1.93% [−2.7, −1.2] (10 ms) | −2.79% [−3.7, −1.9] (22 ms) | −1.30% [−2.0, −0.6] (54 ms) |
| ALNS, 10 ms | −2.22% | −1.80% | −0.07% |
| ALNS, 50 ms | −2.71% | −3.74% | −2.41% |
| ALNS, 1 s | −2.73% (optimal 100/100) | −4.85% | −4.60% |
| Rolling-horizon solver, 1 s | −2.73% (optimal 100/100) | −4.20% | −2.90% |

![chunks](figures/methods_chunks_quality_time.png)

The attention model is the fastest method and, with sampling, beats insertion at every size; given about
the same time, ALNS matches it on 10 orders and beats it on 5 and 20. The original checkpoint `attn.pt`
(the earlier model): +0.05% / +0.16% / +0.99% with greedy decoding, −2.08% / −2.63% / −0.22% best of 32
(full table in [ATTENTION_FULL_REPORT.md](ATTENTION_FULL_REPORT.md)).

## ALNS (Jhan Modi)

Adaptive Large Neighborhood Search (Ropke and Pisinger, 2006): random, worst and related removal; greedy,
regret-2 and regret-3 insertion; adaptive operator weights; simulated-annealing acceptance. It runs online
on full instances: orders are inserted as they arrive, and every 5 minutes ALNS re-optimizes all
uncommitted stops for 5 s, warm-started from the current plan. Full method, fairness checks, tuning and
all tables are in [ALNS_REPORT.md](ALNS_REPORT.md).

**Fair comparison with the attention model.** ALNS is also run on the same 100 held-out chunks per size,
scored by the same `chunk_env.route_cost` and timed in the same run on the same machine. Gaps are
relative to cheapest insertion (lower is better), with ms per chunk in parentheses:

| Orders per courier | Attention (best variant) | ALNS 10 ms | ALNS 50 ms | ALNS 1 s |
|---|---|---|---|---|
| 5  | −1.99% (best of 32, 7 ms) | −2.38% | −2.72% (+0.01% vs optimum) | −2.73% (optimal on 100/100) |
| 10 | −2.67% (+ polish, 9 ms) | −2.29% | −4.16% | −4.88% |
| 20 | −2.25% (+ polish, 74 ms) | −0.67% | −2.75% | −4.83% |

Attention is the fastest (greedy decoding takes 0.4 to 2 ms) and is as good or better up to about 10 ms
per chunk. From about 50 ms on, ALNS gives the best routes at every size.

![quality vs time](figures/chunks_quality_time.png)

**Full instances (10 held-out test instances, 483 to 3,213 orders, all 7 test seeds).** Every solution is
accepted as FEASIBLE by the official Grubhub evaluator. Gap is per instance vs greedy insertion
(lower is better); ALNS uses 3 run seeds:

| Method | Gap vs greedy [95% CI] | Wins | Click-to-door | Late % | Food wait | Travel min | Run time |
|---|---|---|---|---|---|---|---|
| Nearest neighbor | +28.96% [+12.9, +46.6] | 0/10 | 45.80 | 51.8 | 10.75 | 18,682 | <1 s |
| Greedy insertion | 0 | — | 39.12 | 38.6 | 3.04 | 17,052 | 6 s |
| Same simulator, no search | +3.43% [+1.75, +5.32] | 1/10 | 39.90 | 41.2 | 3.39 | 16,869 | 1 s |
| **ALNS (5 s every 5 min)** | **−5.85% [−8.46, −3.44]** | **10/10** | **37.44** | **34.0** | **1.63** | **16,633** | 3.9 min |

With the search switched off, the simulator reproduces the greedy baseline exactly (`test_alns.py`), so
the gain is the search's own. All ALNS settings were tuned on the 3 calibration seeds only. (This table is
ALNS's own earlier run; in the all-methods batch above ALNS gave −5.81%, with longer wall times because a
model was training on the same machine. Time-limited search varies slightly between runs.)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
git clone https://github.com/grubhub/mdrplib.git
```

## Run

```bash
python baselines.py mdrplib/public_instances/0o100t100s1p100 greedy solutions/0o100t100s1p100/greedy
python mdrp_chunks.py          # selects 30 instances, builds test chunks and the synthetic generator
python chunk_env.py            # nearest-neighbor, insertion, exact optimum on the chunks
python train_attention.py --steps 3000
python eval_attention.py

# ALNS (Jhan Modi)
python test_alns.py                       # insertion maths vs brute force; simulator == greedy baseline
python tune_alns_chunks.py                # removal fraction / cooling on calibration-seed chunks
python eval_alns_chunks.py                # chunk benchmark: ALNS vs attention vs baselines, same machine
python plot_alns.py                       # figures/chunks_quality_time.png
python online_alns.py mdrplib/public_instances/3o50t75s1p100 solutions/3o50t75s1p100/alns --budget 5
python full_eval.py mdrplib/public_instances/3o50t75s1p100 solutions/3o50t75s1p100/alns
python run_full.py --set tune --methods greedy alns:budget=2 --tag tune         # calibration instances
python run_full.py --set test --methods nn greedy alns:budget=0 alns:budget=5 --seeds 0 1 2 --tag test
python summarize_full.py test

# Attention model on full instances
python attention_states.py                # courier states recorded on the calibration seeds (training data)
python train_attention_full.py --steps 10000 --eval_every 250 --seed 0 --out attn_full_s0.pt   # also seeds 1, 2 (GPU, ~45 min each)
python online_attention.py mdrplib/public_instances/3o50t75s1p100 solutions/3o50t75s1p100/attn --assign nn
python router_headroom.py                 # insertion / attention / exact optimum on the real decision states

# Rolling horizon
python rolling_horizon.py mdrplib/public_instances/3o50t75s1p100 solutions/3o50t75s1p100/rh --time_limit 2 --interval 3 --lookahead -1
pip install ortools && python ortools_check.py   # reference check vs OR-Tools on static snapshots

# All methods
python test_methods.py                    # pipeline == baselines, model cost, GLS vs brute force, feasibility
python run_full.py --set test --tag final --seeds 0 1 2 --methods nn greedy alns:budget=5 rh:time=2,lookahead=-1,interval=3 rh:time=0,lookahead=-1,interval=3 attn:assign=nn,router=insertion attn:assign=nn,router=attention attn:assign=greedy,router=attention
python run_full.py --set test --tag final --seeds 0 --methods rh:time=5,lookahead=15
python summarize_full.py final
python eval_methods_chunks.py             # chunk benchmark, all methods
python plot_methods.py                    # figures/methods_*.png
```

## Files

- `mdrp_data.py`: instance loader
- `baselines.py`: online nearest-neighbor and greedy insertion, plus the official solution writer
- `mdrp_chunks.py`: instance split (3 calibration / 7 test seeds), test chunks, synthetic generator
- `chunk_env.py`: single-courier cost function and chunk baselines
- `attention_model.py`, `train_attention.py`, `eval_attention.py`: the model
- `alns.py`: ALNS engine (operators, adaptive weights, annealing, exact vectorized insertion) and the chunk solver
- `online_alns.py`: online rolling-horizon ALNS on full instances, writes the official solution format
- `full_eval.py`: official evaluator wrapper plus one metric function for every method's solution files
- `run_full.py`, `summarize_full.py`: parallel full-instance runs and their summary (gaps, CIs, seed spread)
- `eval_alns_chunks.py`, `tune_alns_chunks.py`, `plot_alns.py`, `test_alns.py`: chunk benchmark, tuning, figure, tests
- `online_attention.py`: attention model on full instances (assignment rule + router), official solution format
- `attention_states.py`, `train_attention_full.py`, `attn_full_s{0,1,2}.pt`: real courier states, retraining, the 3 retrained models
- `router_headroom.py`: how far insertion and attention routes are from the exact optimum on the real decision states
- `rolling_horizon.py`: rolling horizon with our own path cheapest arc + guided local search
- `ortools_check.py`: the same static problems solved by OR-Tools (reference check only)
- `test_methods.py`, `eval_methods_chunks.py`, `plot_methods.py`, `method_names.json`: tests, chunk benchmark, figures, display names
- `results_alns_chunks.json`, `results_methods_chunks.json`, `results_router_headroom.json`, `results_ortools_check.json`,
  `results_full_*.jsonl`, `summary_full_*.json`: raw and summarized results

Data: Grubhub MDRP instance library (github.com/grubhub/mdrplib), not included here.