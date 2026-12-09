# Rolling-horizon optimization for the MDRP (proposal method c)

The proposal's third method: solve the problem with the orders known right now, carry out only the near-term
part of the plan, and solve again a few minutes later. Following the professor's feedback ("you need to
implement the algorithm yourself"), the solver is **written from scratch** in `mdrp/rolling_horizon.py`: the
first-solution heuristic (path cheapest arc) and the improvement method (guided local search) are our own
code. Google OR-Tools, named in the proposal, is used only as a **reference check** of our solver on the
same static problems (`scripts/ortools_check.py`, section 4).

## 1. Method

**Rolling procedure** (as proposed). Every `interval` = 5 minutes:

1. Commit every stop a courier has already started (it left for it before now). Orders picked up become
   delivery-only and stay on their courier. Each courier's route starts where and when its committed work ends.
2. Build the static problem: every known, not yet picked-up order whose food is ready within the
   `lookahead` (15 minutes in the proposal), plus the on-board deliveries. Orders ready later wait for a
   later solve. **No future order is ever used**: the lookahead filters known orders by ready time.
3. First solution by path cheapest arc, then guided local search for `time_limit` (5 s in the proposal).
4. Carry out the plan until the next solve. New orders wait for that solve, as in the proposal.

**The static problem** is the proposal's model: each order is a pickup-delivery pair on one courier with
the pickup first; the pickup cannot start before the ready time and must end inside the courier's shift;
an order can be left out at a large penalty (10,000), so the problem is always feasible; the objective is
the team's cost from `mdrp/baselines.py` (1.0 × click-to-door + 1.0 × lateness over 40 min + 0.5 × food waiting
+ 0.2 × travel minutes). Each order may use only the 20 couriers who can reach its restaurant earliest,
the same candidate lists the online ALNS uses.

**Path cheapest arc (first solution).** Routes grow one arc at a time, always taking the cheapest feasible
next arc from the end of a route; the cost of an arc is the time at which the courier would finish the next
stop (travel + waiting for the food + service). A pickup is allowed only on a candidate courier who finishes
it inside its shift, a delivery only after its pickup on the same route. OR-Tools' PATH_CHEAPEST_ARC grows
one vehicle's route at a time; because lateness here is a soft cost, that hands almost every order to the
first couriers, so all couriers' routes are grown together instead (always extending the route whose next
arc ends earliest).

**Guided local search** (Voudouris and Tsang; OR-Tools' GUIDED_LOCAL_SEARCH is the same idea). Local search
on the augmented cost f(s) + λ · Σ penalty(arc) over the arcs the solution uses. Moves, one order at a time,
first improvement, with "don't look" bits so only orders near a change are re-examined:

| Move | What it does |
|---|---|
| pair relocate | take the order's pickup and delivery out, reinsert both at the best place on any candidate courier (or into the plan, if it was left out) |
| stop relocate | move only the pickup, or only the delivery, within its route |
| pair exchange | swap the order with an order of another candidate courier, each at its best place in the other route |

At a local minimum each arc (a, b) of the current solution has utility travel(a, b) / (1 + penalty(a, b));
the arcs of maximum utility get one more penalty, which pushes the search out of that minimum. λ = 0.1 ×
(cost of the first local minimum) / (number of arcs) (0.1 is OR-Tools' default coefficient). The best
solution under the real cost f is returned. A solve stops at the time limit or after 200 local minima
without a new best. Insertion costs are exact: the same vectorized evaluator as the ALNS (`alns.RouteEval`),
plus the penalty change of the new arcs.

## 2. Fairness

* **Same simulator as the online ALNS.** `RollingHorizon` subclasses `online_alns.OnlineALNS`: the same
  courier states, commit rule, lazy departure, candidate couriers, solution writer and official evaluator.
  Only the optimizer differs: ALNS inserts each order when it arrives and warm-starts every 5 minutes; the
  rolling horizon waits for the next solve and rebuilds the plan from path cheapest arc.
* **Same budget per decision**: a solve every 5 minutes with 5 s of search, as for ALNS.
* **Same scorer** for every method (`full_eval.metrics`), and every solution is checked by the official
  Grubhub evaluator.
* **Tuning on calibration seeds only** (seeds 0 to 2); the 10 test instances (seeds 3 to 9) are used once.
* **Correctness tests** (`tests/test_methods.py`): the penalized insertion evaluation equals brute force on 60
  random problems; path cheapest arc and GLS always return valid, feasible solutions and GLS never returns a
  worse one than it started from; a full simulated day passes the official evaluator.

## 3. Tuning (calibration seeds 0 to 2 only, 9 instances)

The proposal says "we tune interval, lookahead, and time limit". Each setting was run on the 9 calibration
instances; gap = per-instance change in cost per delivered order vs greedy insertion (negative = better),
95% CI over instances. The proposal's settings are 5 min / 5 s / 15 min.

| Interval | Time limit | Lookahead | Gap vs greedy [95% CI] | Wins | Late % | Food wait (min) |
|---|---|---|---|---|---|---|
| 5 min | 2 s | 5 min | +10.75% [+7.74, +14.09] | 0/9 | 39.3 | 4.28 |
| 5 min | 2 s | 15 min | −1.74% [−3.82, −0.35] | 8/9 | 30.4 | 1.59 |
| 5 min | 2 s | 30 min | −2.80% [−5.66, −1.00] | 9/9 | 29.8 | 1.37 |
| 5 min | 2 s | all known orders | −3.11% [−6.61, −0.99] | 9/9 | 29.9 | 1.31 |
| 5 min | 1 s | all known orders | −2.71% [−6.11, −0.59] | 8/9 | 29.7 | 1.32 |
| 5 min | 5 s | all known orders | −3.02% [−6.20, −0.99] | 8/9 | 30.0 | 1.34 |
| 10 min | 2 s | 15 min | +0.83% [−0.96, +2.17] | 1/9 | 31.7 | 2.25 |
| 3 min | 2 s | 15 min | −2.36% [−4.47, −0.91] | 8/9 | 30.3 | 1.48 |
| **3 min** | **2 s** | **all known orders** | **−3.41% [−6.31, −1.48]** | **9/9** | **29.6** | **1.22** |
| *warm start (ablation)*, 5 min | 2 s | 15 min | −1.69% [−3.67, −0.42] | 7/9 | 30.4 | 1.66 |
| *warm start (ablation)*, 5 min | 2 s | all known orders | −3.13% [−6.31, −1.11] | 9/9 | 29.6 | 1.38 |

What the tuning shows:

* **Lookahead is the setting that matters most.** An order left out of a solve because its food is ready
  later is not given to any courier yet, so no courier is on its way when the food is ready: with a 5-minute
  lookahead food waits twice as long (4.28 vs 2.05 min for greedy) and 39% of orders are late. Planning every
  known order is best. This uses no future information; it only stops discarding orders that are known.
* **Solving more often helps; more time per solve does not.** 2 s and 5 s per solve are equal within noise
  (the search has usually stopped improving by then; see the snapshot profile in section 4), and a 10-minute
  interval is worse than greedy.
* **Restarting from path cheapest arc costs nothing** compared with keeping the previous plan (warm start),
  so the proposal's restart is kept.

**Chosen setting: a solve every 3 minutes, 2 s each, over all known orders.** Its limit is 40 s of search per
simulated hour, below the online ALNS's limit (5 s every 5 minutes = 60 s per hour). Both methods also stop a
solve early when it stops improving, so the time actually used is measured on the test set (section 5). The
proposal's literal setting is also run on the test set.

For reference, the online ALNS on the same 9 calibration instances (2 s budget): −3.59% [−6.75, −1.55] when
each order is inserted as it arrives, and −3.06% [−6.20, −1.04] when new orders wait for the next epoch,
which is the rolling horizon's rule.

## 4. Reference check against OR-Tools (`scripts/ortools_check.py`)

To check that the from-scratch solver is a competent implementation of the method the proposal names,
17 static problems were taken from rolling-horizon runs on 3 calibration instances (one per calibration
seed; 8 to 36 orders and 8 to 30 couriers each) and solved by both:

* ours: path cheapest arc + guided local search, 5 s,
* OR-Tools 9.15: PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH, 5 s, on the same model (same couriers and start
  states, same candidate couriers, same ready times, same cost terms as soft bounds, same drop penalty).

Both answers are scored by our exact cost function, excluding the part no decision can change (time already
elapsed since each order was placed).

| | Snapshots |
|---|---|
| ours better | 6 |
| equal | 10 |
| OR-Tools better | 1 |
| **mean gap, ours vs OR-Tools** | **−0.17%** (median 0.00%) |

All 17 OR-Tools answers kept every pickup inside its courier's shift. One modelling note: the shift limit
could not be given to OR-Tools as a vehicle-dependent side constraint (an Element constraint on the vehicle
variable, or one conditional constraint per vehicle); both made PATH_CHEAPEST_ARC fail to find any first
solution on half of the test problems. It was therefore checked afterwards, and no answer broke it. Our own
first solution is on average 17% worse than where the guided local search ends, so almost all of the quality
comes from the local search, as intended.

On the profiled snapshots, our GLS with the pair-exchange move reaches the same cost as ALNS run on the same
static problem for 2 s in 2 of 3 cases (and is 0.6% behind in the third), but it stops improving after about
2 s, which is why a longer time limit did not help in the tuning.

## 5. Results on the 10 test instances (seeds 3 to 9, used once)

The same 10 held-out instances as the ALNS benchmark (483 to 3,213 orders, `python -m scripts.run_full --set test`).
Methods with randomness are run with 3 seeds; per instance the cost per delivered order is averaged over the
seeds, and the gap vs greedy insertion is averaged over instances with a 95% bootstrap CI over instances.
Every solution was accepted by the official evaluator. Output: `results/results_full_final.jsonl`,
`results/summary_full_final.json`, figure `figures/methods_full_instances.png`.

| Method | Gap vs greedy [95% CI] | Wins | Click-to-door (min) | Late % | Food wait (min) | Travel (min) | Unserved per run | Wall time per run |
|---|---|---|---|---|---|---|---|---|
| Nearest neighbor (baseline) | +28.96% [+12.92, +46.59] | 0/10 | 45.80 | 51.8 | 10.75 | 18,683 | 16.1 | 1 s |
| Greedy insertion (baseline) | 0 | | 39.12 | 38.6 | 3.04 | 17,052 | 0.3 | 12 s |
| Rolling horizon, first solution only (no GLS) | +67.78% [+55.07, +81.66] | 0/10 | 56.22 | 54.5 | 0.71 | 14,168 | 0.3 | 2 s |
| Rolling horizon, proposal settings (5 min, 5 s, 15 min; 1 seed) | −3.14% [−5.32, −0.90] | 8/10 | 38.28 | 35.9 | 2.13 | 15,960 | 0.3 | 571 s |
| **Rolling horizon, tuned (3 min, 2 s, all known orders)** | **−4.55% [−6.93, −2.39]** | **10/10** | **37.84** | **35.2** | **1.70** | **16,230** | **0.3** | **501 s** |
| Online ALNS (5 s every 5 min) | −5.81% [−8.38, −3.37] | 10/10 | 37.45 | 33.9 | 1.62 | 16,644 | 0.3 | 330 s |

(Travel = total courier travel minutes per instance, averaged over instances. The 3 orders left unserved by
every method are on one instance, 3o50t75s1p100: no courier can pick them up inside its shift.)

Per instance, gap vs greedy (%):

| Instance | Orders | RH tuned | RH proposal settings | ALNS |
|---|---|---|---|---|
| 3o50t75s1p100 | 483 | −1.49 | −0.32 | −1.65 |
| 4o100t100s1p125 | 1,185 | −6.97 | −6.62 | −8.38 |
| 4o50t100s2p125 | 592 | −7.32 | −7.36 | −8.33 |
| 5o50t100s1p100 | 1,362 | −11.09 | −8.31 | −13.28 |
| 6o100t75s1p100 | 1,671 | −1.75 | −1.26 | −4.60 |
| 6r50t100s1p125 | 831 | −9.83 | −5.83 | −11.07 |
| 7o100t100s2p125 | 3,213 | −3.85 | −3.90 | −5.04 |
| 8o100t100s1p100 | 2,444 | −1.21 | +0.18 | −2.70 |
| 8r50t75s1p100 | 1,226 | −1.56 | −0.64 | −2.30 |
| 9r50t100s2p125 | 880 | −0.46 | +2.69 | −0.75 |

What the test set shows:

* **The rolling horizon beats the greedy baseline.** The tuned setting is better on all 10 instances and the
  CI excludes zero; the proposal's literal setting is better on 8 of 10. The gain chosen on the calibration
  seeds (−3.41%) holds on the unseen test seeds (−4.55%), so the tuning did not overfit. Every service
  measure improves: shorter click-to-door, fewer late orders, 44% less food waiting, 5% less travel.
* **The online ALNS is better still, on every one of the 10 instances** (−5.81% vs −4.55% on average), and
  it used less computing time: both methods stop a solve once it stops improving (ALNS after 2,000
  iterations without a new best, GLS after 200 local minima), so ALNS used 24 s of wall time per simulated
  hour against 37 s for the tuned rolling horizon (and 41 s for the proposal's setting). ALNS and the tuned
  rolling horizon ran in the same batch (8 runs in parallel on one machine, while a model trained on its GPU).
* **Why ALNS is ahead.** Two things differ. (1) The rolling horizon holds a new order until the next solve
  (up to 3 minutes); ALNS inserts it the moment it arrives. On the calibration seeds, making ALNS follow the
  rolling horizon's rule cost it 0.5 points (−3.59% → −3.06%), more than the whole calibration gap between
  ALNS and the tuned rolling horizon (−3.59% vs −3.41%). (2) On larger static problems ALNS's destroy-and-repair
  search finds better routes than GLS's one-order moves in the same time (section 6).
* **The first solution alone is far worse than greedy (+67.8%).** Path cheapest arc always extends the route
  whose next stop finishes earliest, which keeps couriers busy and food fresh (lowest food wait) but leaves
  many orders waiting behind others (54% late). The guided local search is what turns it into a good plan,
  as in the snapshot check (section 4).
* **Run-to-run spread is small**: the standard deviation of the per-order cost across the 3 run seeds is
  0.18 (rolling horizon) and 0.16 (ALNS), against differences between methods of 0.5 to 3 per order.

## 6. The same solver on single-courier chunks (`scripts/eval_methods_chunks.py`)

The static solver (path cheapest arc + GLS) was also run on the chunk benchmark the attention model and ALNS
were first compared on: the same 100 held-out chunks of 5, 10 and 20 orders for one courier, 3 run seeds,
wall-clock budgets of 10 ms to 1 s per chunk, all methods in one run on one machine. Gap vs cheapest insertion
(negative = better), 95% CI over chunks (`results/results_methods_chunks.json`,
`figures/methods_chunks_quality_time.png`):

| Budget per chunk | 5 orders: RH solver | 5 orders: ALNS | 10 orders: RH solver | 10 orders: ALNS | 20 orders: RH solver | 20 orders: ALNS |
|---|---|---|---|---|---|---|
| 10 ms | −2.24% | −2.22% | −0.23% | −1.80% | +2.54% | −0.07% |
| 50 ms | −2.65% | −2.71% | −2.58% | −3.74% | +0.34% | −2.41% |
| 250 ms | −2.73% (optimal 100/100) | −2.73% (99/100) | −3.42% | −4.71% | −2.38% | −3.85% |
| 1 s | −2.73% (100/100) | −2.73% (100/100) | −4.20% | −4.85% | −2.90% | −4.60% |

On 5-order chunks both reach the exact optimum (proved by enumeration). On 10 and 20 orders for one courier
ALNS is better at every budget. Part of this is the start: ALNS starts from cheapest insertion, the rolling
horizon's solver from its own path cheapest arc, which is worse on long single routes (hence +2.54% at
10 ms on 20 orders). These one-courier routes are much longer than any route in the full simulation (at most
5 to 8 open orders per courier), where the rolling horizon's solver matched OR-Tools (section 4).
