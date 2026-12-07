"""Grid search over interval / lookahead / time limit on a few (small) instances.

  python tune_rolling.py inst_a inst_b --out tuning_rolling.json
Use TUNING instances from the calibration seeds or a few test-seed ones you do NOT
report on, so tuning does not leak into the final numbers."""
import argparse, itertools, json, time
from rh_instance import load_instance, make_synthetic
from rh_sim import Weights, metrics
from rolling_horizon import run_rolling

ap = argparse.ArgumentParser()
ap.add_argument("instances", nargs="*")
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--solver", default="ortools")
ap.add_argument("--out", default="tuning_rolling.json")
a = ap.parse_args()
insts = [make_synthetic(120, 12, seed=s) for s in range(2)] if a.synthetic else [load_instance(p) for p in a.instances]

rows = []
for interval, look, tl in itertools.product([2, 5, 10], [5, 15, 30, -1], [1, 5, 10]):
    lk = None if look < 0 else look
    costs, rts = [], []
    for inst in insts:
        t0 = time.perf_counter()
        ev, _ = run_rolling(inst, a.solver, interval, lk, tl, Weights())
        m = metrics(inst, ev, Weights(), time.perf_counter() - t0)
        costs.append(m["cost_per_delivered"] or 1e9); rts.append(m["runtime_s"])
    row = dict(interval=interval, lookahead=lk, time_limit=tl,
               mean_cost_per_order=sum(costs) / len(costs), mean_runtime_s=sum(rts) / len(rts))
    rows.append(row); print(row)
rows.sort(key=lambda r: r["mean_cost_per_order"])
json.dump(rows, open(a.out, "w"), indent=2)
print("best:", rows[0])
