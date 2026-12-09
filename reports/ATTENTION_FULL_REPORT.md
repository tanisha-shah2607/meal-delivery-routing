# The attention model on the full Grubhub instances

The professor's feedback: "The attention model has not been tested on [the Grubhub instances]... the
attention model runs on per-courier batches while ALNS runs on full instances, so make sure the comparisons
are fair." This report closes both gaps without changing the model or its training algorithm: the model is
run on the full instances exactly as the proposal describes it, and compared with the other methods there.

## 1. What the proposal says, and what was missing

The proposal: "Because the model targets small problems, we apply it to one courier's batch of orders; a
nearest-available-courier rule assigns orders to couriers." Only the per-courier part had been built: the
model was evaluated on 100 hand-made chunks per size (5, 10 and 20 orders given to one courier at once).
The assignment rule and the full-instance run were missing, so the model had no result on the benchmark the
other two methods use.

## 2. Full-instance pipeline (`mdrp/online_attention.py`)

The day is replayed order by order, with exactly the shared baselines' rules (`mdrp/baselines.py`): same order
stream, same schedule, same "a stop is frozen once the courier has left for it", same solution writer, and
the official evaluator checks every solution.

1. **Assign** the new order to a courier:
   * `nn`: the nearest available courier (the proposal's rule, also the nearest-neighbor baseline's): whoever
     can reach the restaurant first after finishing its current route,
   * `greedy`: the greedy baseline's choice (the courier with the cheapest insertion), to see the router
     with a stronger assignment.
2. **Route** that courier's not-yet-started stops, new order included:
   * `append` (new order at the end of the route), or `insertion` (cheapest insertion): the classical routers,
   * `attention`: the model re-orders all of them. Orders the courier already carries are given to the model
     as **on-board** orders: their pickup is marked done, only the delivery is routed.

   If the model's route would make a pickup end after the courier's shift, the assignment rule's own route is
   kept (a "fallback", counted).

**Checks** (`tests/test_methods.py`): `nn + append` reproduces the nearest-neighbor baseline and `greedy +
insertion` the greedy baseline byte for byte, so the pipeline adds nothing but the router; the model's own
cost equals the shared cost function on real courier states with on-board orders; the original checkpoint
`models/attn.pt` still gives its published chunk results.

## 3. What the router actually sees on the real instances

Recorded on the 9 calibration instances (`scripts/attention_states.py`), the router faces a real choice (two or
more open orders) for only about 100 to 300 orders per instance, and those are almost all 2-order routes:
of 1,533 training states, 1,367 have 2 orders, 95 have 3 and 71 have 4 to 7. This matches the measured load
of every method's solutions on the test instances: when an order arrives, its courier has about 2 open
orders on average (counting the new one) and at most 5 to 6. Batches of 10 or 20 orders, the larger chunk
sizes, never occur on these instances.

The test instances are larger and busier, but the picture is the same (measured afterwards, never used
for training; `scripts/router_headroom.py`): with the nearest-courier rule the router has a real choice for 7,344 of
13,887 orders (53%), and of those 73% have 2 orders, 20% have 3, and only 2% have 5 or more (at most 8).
With greedy assignment: 7,598 states, 80% with 2 orders, none with more than 5.

## 4. Model and training (`scripts/train_attention_full.py`)

The model is the same encoder-decoder (Kool et al., 2019) with one extra input feature per stop (on board)
and on-board pickups marked as visited at the start. Training is the same algorithm as `scripts/train_attention.py`
(REINFORCE with a greedy-rollout baseline, replaced only when a one-sided paired t-test on a fixed validation
set says the new policy is better), 10,000 steps of 512 instances on the GPU, **3 training seeds**. Training
data, all from the calibration seeds:

* 40%: synthetic chunks of 5, 10 or 20 orders from the calibrated generator (as before),
* 30%: real courier states recorded on 6 calibration instances (the other 3, one per seed, are validation),
* 30%: synthetic courier states: generator chunks of 2 to 6 orders whose oldest orders are on board.

## 5. How it is compared (fairness)

* **Full instances**: the same 10 held-out test instances as ALNS and the rolling horizon (483 to 3,213
  orders, all 7 test seeds), the same metric code, the official evaluator on every solution, 3 training
  seeds (the model's source of randomness).
* **Same assignment, different router.** With the assignment fixed, only the router changes:
  nearest courier + append (= the nearest-neighbor baseline) vs nearest courier + insertion vs nearest
  courier + attention; and greedy assignment + insertion (= the greedy baseline) vs greedy assignment +
  attention. This isolates what the learned router itself contributes.
* **Chunks**: the same 100 held-out chunks per size as before, now with all three methods in one run
  (`scripts/eval_methods_chunks.py`): the original and the retrained model, ALNS, and the rolling-horizon solver,
  at matched time budgets.
* The per-order cost counts delivered orders only (the metric every method is scored with), so the number
  of unserved orders is reported next to it: the nearest-courier rule leaves more orders unserved.

## 6. Results on the 10 test instances

Same 10 held-out instances, metric and evaluator as ALNS and the rolling horizon (`results/results_full_final.jsonl`,
`results/summary_full_final.json`, `figures/methods_full_instances.png`). Gap = per-instance change in cost per
delivered order vs the greedy baseline, averaged over instances, 95% bootstrap CI over instances. The
attention rows are the mean of the 3 training seeds. Every solution was accepted by the official evaluator.

| Assignment | Router | Gap vs greedy [95% CI] | Click-to-door (min) | Late % | Food wait (min) | Travel (min) | Unserved per run | Wall time per run |
|---|---|---|---|---|---|---|---|---|
| nearest courier | append (= nearest-neighbor baseline) | +28.96% [+12.92, +46.59] | 45.80 | 51.8 | 10.75 | 18,683 | 16.1 | 1 s |
| nearest courier | cheapest insertion | +21.60% [+10.18, +33.64] | 44.26 | 49.5 | 8.36 | 18,323 | 9.4 | 3 s |
| nearest courier | **attention (proposal)** | **+22.43% [+10.57, +35.13]** | 44.47 | 49.7 | 8.39 | 18,355 | 8.5 | 8 s |
| greedy | cheapest insertion (= greedy baseline) | 0 | 39.12 | 38.6 | 3.04 | 17,052 | 0.3 | 12 s |
| greedy | **attention** | **+0.14% [−0.34, +0.56]** | 39.11 | 38.5 | 3.09 | 17,078 | 0.3 | 17 s |
| *for reference* | rolling horizon (tuned) | −4.55% [−6.93, −2.39] | 37.84 | 35.2 | 1.70 | 16,230 | 0.3 | 501 s |
| *for reference* | online ALNS | −5.81% [−8.38, −3.37] | 37.45 | 33.9 | 1.62 | 16,644 | 0.3 | 330 s |

Paired comparisons with the assignment fixed, so that only the router differs (per instance, 95% CI over
instances; wins = instances where the first is better):

| Comparison | Gap | Wins |
|---|---|---|
| nearest courier: attention vs append (the nearest-neighbor baseline) | −4.17% [−7.01, −1.63] | 9/10 |
| nearest courier: cheapest insertion vs append | −4.70% [−7.96, −1.81] | 10/10 |
| nearest courier: attention vs cheapest insertion | +0.60% [+0.06, +1.24] | 2/10 |
| greedy assignment: attention vs cheapest insertion (the greedy baseline) | +0.14% [−0.34, +0.55] | 2/10 |

The model was called for 53% (nearest courier) and 55% (greedy) of all orders, the rest having a single
possible route. Its route was replaced by the assignment rule's route because it broke a shift in 15 of
22,092 calls (0.07%) and 154 of 22,738 (0.7%). A call takes about 8 ms on one CPU thread.

What this shows:

* **As the proposal specifies it (nearest courier + attention), the method beats the nearest-neighbor
  baseline**: 4.2% lower cost per order on 9 of 10 instances, and about half as many unserved orders
  (8.5 vs 16.1 per run). The cost per order counts delivered orders only, so delivering more of the hard
  orders does not flatter it.
* **But the gain comes from re-routing at all, not from the learned router.** Cheapest insertion with the
  same assignment gains slightly more (−4.70%), and the attention router is 0.6% behind it.
* **With the greedy assignment, the attention router ties the greedy baseline** (+0.14%, CI includes zero).
* **The assignment rule, not the router, is what separates the methods on the real instances**: moving
  from nearest courier to greedy assignment is worth about 22 points with either router, more than any router
  difference. ALNS and the rolling horizon, which re-plan assignment and routes together, are 4.5 to 6 points
  better than greedy.

## 7. Why the router has almost no room on these instances (`scripts/router_headroom.py`)

To separate "the model is weak" from "there is nothing to gain", every decision state of the insertion-router
run on the 10 test instances was solved exactly (branch and bound over all valid stop orders; states of up to
6 orders, 99.9% of them), and the insertion and attention routes were scored on the same states
(`results/results_router_headroom.json`):

| | Nearest courier | Greedy assignment |
|---|---|---|
| decision states | 7,344 | 7,598 |
| insertion's route is already optimal | 96.6% of states | 98.8% |
| insertion above the optimum (total cost of these routes) | +0.20% | +0.06% |
| attention route is optimal | 89.3% | 95.3% |
| attention above the optimum | +0.56% | +0.18% |
| attention better / worse than insertion | 1.6% / 9.4% of states | 0.8% / 4.4% |

By route size (nearest courier), insertion is optimal in 100% of 2-order states, 93% of 3-order, 74% of
4-order, 66% of 5-order and 46% of 6-order states, and within 1.2% of the optimum on every size. **A perfect
router could lower the cost of these routes by at most 0.2% (0.06% with greedy assignment).** On these
instances couriers rarely hold more than 2 or 3 orders, and routing 2 or 3 orders well is easy; the
attention model is close to optimal on them but cannot beat a classical rule that already is.

## 8. Chunks: where the model does have room (`scripts/eval_methods_chunks.py`)

The same 100 held-out chunks per size as before (one courier given 5, 10 or 20 orders at once), all methods in
one run (`results/results_methods_chunks.json`, `figures/methods_chunks_quality_time.png`). Gap vs cheapest insertion,
95% CI over chunks; the retrained rows are the mean of the 3 training seeds.

| Method | 5 orders | 10 orders | 20 orders | Time per chunk (5 / 10 / 20) |
|---|---|---|---|---|
| nearest neighbor | +31.52% | +17.74% | +11.26% | < 1 ms |
| attention, original `models/attn.pt` (greedy) | +0.05% [−1.0, +1.0] | +0.16% [−0.8, +1.1] | +0.99% [+0.1, +1.9] | 0.4 / 0.8 / 1.6 ms |
| attention, original (best of 32 samples) | −2.08% [−3.0, −1.2] | −2.63% [−3.5, −1.8] | −0.22% [−1.0, +0.5] | 11 / 22 / 56 ms |
| attention, retrained (greedy) | −0.22% [−1.1, +0.6] | −0.13% [−1.1, +0.8] | +0.63% [−0.2, +1.4] | 0.3 / 0.6 / 2.2 ms |
| attention, retrained (best of 32 samples) | **−1.93% [−2.7, −1.2]** | **−2.79% [−3.7, −1.9]** | **−1.30% [−2.0, −0.6]** | 10 / 22 / 54 ms |
| ALNS, 10 ms | −2.22% | −1.80% | −0.07% | 10 ms |
| ALNS, 50 ms | −2.71% | −3.74% | −2.41% | 50 ms |
| ALNS, 1 s | −2.73% (optimal) | −4.85% | −4.60% | 1 s |
| rolling-horizon solver, 1 s | −2.73% (optimal) | −4.20% | −2.90% | 1 s |

* The retrained model (with on-board orders and real states added to training) is as good as the original on
  5 and 10 orders and better on 20 (best of 32: −1.30% vs −0.22%).
* With greedy decoding the model ties cheapest insertion and is 3 to 70 times faster than it; with 32
  samples it beats insertion by 1.3% to 2.8% at every size.
* Against ALNS at similar time: ALNS is slightly better on 5 orders (−2.22% at 10 ms vs −1.93% at 10 ms),
  about equal on 10 (the model's 22 ms point lies on ALNS's time-quality curve between 10 ms and 50 ms), and
  better on 20 (−2.41% at 50 ms vs −1.30% at 54 ms).
* On 5 orders, where the optimum is known, insertion is 2.8% above it, the retrained model 2.6% (greedy)
  and 0.8% (best of 32). Real 5-order states are different: insertion is only 0.8% above their optimum
  (section 7), because their orders arrive one at a time and some are already on board.

## 9. Conclusion

* The attention model is now a complete solver on the real Grubhub instances, run as the proposal describes
  (nearest-courier assignment, learned routing for the chosen courier) and compared under the same rules as
  the other two methods.
* It beats the nearest-neighbor baseline it is built on (−4.2%, 9 of 10 instances, half the unserved orders)
  and ties the greedy baseline when given greedy's assignment. It does not beat cheapest insertion as a router
  on these instances, and the exact optimum shows why: insertion is already optimal in 97 to 99% of the real
  decisions, leaving at most 0.2% for any router.
* On larger batches per courier (the chunks), the model with sampling beats insertion by up to 2.8% in a few
  tens of milliseconds; ALNS given about the same time matches it on 10 orders and beats it on 5 and 20.
