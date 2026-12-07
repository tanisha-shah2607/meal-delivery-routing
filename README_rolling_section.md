## Rolling-horizon OR-Tools (Vaibhavi Bagri)

Every `interval` minutes (default 5) the simulation solves a pickup-and-delivery routing
model with OR-Tools over all known unassigned orders (ready within `lookahead` minutes,
default 15), commits only the stops each courier starts before the next solve, and repeats.

Files: `rh_instance.py` (adapter from the shared MDRP loader), `rh_sim.py` (weights, route simulation, metrics,
feasibility check), `ortools_model.py` (OR-Tools model + greedy fallback),
`rolling_horizon.py` (the loop), `run_rolling.py`, `tune_rolling.py`, `test_rolling.py`.

```
pip install ortools
python test_rolling.py                                   # smoke test
python run_rolling.py --synthetic --solver ortools -v    # no data needed
python run_rolling.py mdrplib/public_instances/0o100t100s1p100 --solver ortools
python tune_rolling.py <tuning instances> --out tuning_rolling.json
python run_full.py --set test --methods nn greedy rolling:solver=ortools alns:budget=5 --tag rolling-test
```
Model: pickup/delivery pairs with same-courier + precedence constraints, time dimension
(earliest pickup = ready time, courier shift windows), optional orders with a large drop
penalty, soft costs for food waiting, delivery time and lateness; PATH_CHEAPEST_ARC then
guided local search (`--time-limit` seconds per solve). Full-instance comparisons should use
`run_full.py`, which writes the same official solution format and reports the same evaluator
metrics for rolling, nearest-neighbor, insertion, and ALNS. The objective weights and
Euclidean/ceiling travel-time rule match the existing baseline pipeline.
