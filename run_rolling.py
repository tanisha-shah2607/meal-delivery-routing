"""Run the rolling-horizon method.

  python run_rolling.py mdrplib/public_instances/0o100t100s1p100 --solver ortools
  python run_rolling.py --synthetic --solver greedy           # smoke test, no data needed
  python run_rolling.py inst1 inst2 inst3 --out results_rolling.json
"""
import argparse, json, os, time
from mdrp_data import Instance as MDRPInstance
from rh_instance import from_mdrp_instance, make_synthetic
from rh_sim import Weights, metrics, validate
from rolling_horizon import run_rolling


def write_official_solution(source, events, out_dir):
    """Write rolling-horizon events in the format consumed by the official evaluator."""
    os.makedirs(out_dir, exist_ok=True)
    pick, drop, who, assignments, moves = {}, {}, {}, [], []
    events_by_courier = {cid: [] for cid in source.couriers.index}
    for event in events:
        events_by_courier[event["courier"]].append(event)

    for cid, courier_events in events_by_courier.items():
        origin = cid
        for event in courier_events:
            oid = event["order"]
            order = source.orders.loc[oid]
            destination = order.restaurant if event["kind"] == "P" else oid
            departure = int(round(event["depart_from"]))
            done = int(round(event["depart"]))
            if destination != origin:
                moves.append(f"{cid} {departure} {origin} {destination}")
            if event["kind"] == "P":
                pick[oid], who[oid] = done, cid
                assignments.append(f"{departure} {done} {cid} {oid}")
            else:
                drop[oid] = done
            origin = destination

    with open(os.path.join(out_dir, "solution_info_assignments.txt"), "w") as f:
        f.write("assignment_time pickup_time courier bundle\n" + "\n".join(assignments) + "\n")
    with open(os.path.join(out_dir, "solution_info_couriers.txt"), "w") as f:
        f.write("courier departure_time origin destination\n" + "\n".join(moves) + "\n")
    with open(os.path.join(out_dir, "solution_info_orders.txt"), "w") as f:
        f.write("order placement_time ready_time pickup_time dropoff_time courier\n")
        for oid, order in source.orders.iterrows():
            if oid in drop:
                f.write(
                    f"{oid} {int(order.placement_time)} {int(order.ready_time)} "
                    f"{pick[oid]} {drop[oid]} {who[oid]}\n"
                )
            else:
                f.write(
                    f"{oid} {int(order.placement_time)} {int(order.ready_time)} NA NA NA\n"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="*")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--solver", default="ortools", choices=["ortools", "greedy"])
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--lookahead", type=float, default=15.0, help="<0 means no limit")
    ap.add_argument("--time-limit", type=float, default=5.0)
    ap.add_argument("--out", default="results_rolling.json")
    ap.add_argument("--solutions-dir", default="solutions_rolling")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    look = None if a.lookahead < 0 else a.lookahead

    if a.synthetic:
        insts = [(make_synthetic(150, 15, seed=0), None)]
    else:
        insts = []
        for path in a.instances:
            source = MDRPInstance(path)
            insts.append((from_mdrp_instance(source), source))
    results = []
    for inst, source in insts:
        t0 = time.perf_counter()
        ev, st = run_rolling(inst, a.solver, a.interval, look, a.time_limit, Weights(), a.verbose)
        wall = time.perf_counter() - t0
        errs = validate(inst, ev)
        m = metrics(inst, ev, Weights(), wall)
        m.update(solver=a.solver, interval=a.interval, lookahead=look, time_limit=a.time_limit,
                 solves=st["solves"], feasible=not errs, n_violations=len(errs))
        if source is not None:
            write_official_solution(source, ev, os.path.join(a.solutions_dir, inst.name))
        else:
            os.makedirs(os.path.join(a.solutions_dir, inst.name), exist_ok=True)
            with open(os.path.join(a.solutions_dir, inst.name, "events.json"), "w") as f:
                json.dump(ev, f)
        results.append(m)
        print(m)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
