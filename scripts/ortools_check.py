"""Reference check for the rolling-horizon solver: our own path-cheapest-arc + guided local search against
Google OR-Tools' PATH_CHEAPEST_ARC + GUIDED_LOCAL_SEARCH on the very same static problems.

The problems are snapshots taken during a rolling-horizon run on CALIBRATION instances (seeds 0-2). Both
solvers get the same time limit, and both answers are scored by our exact cost function (alns.simulate,
the same one every method uses), with the same penalty per order left out. OR-Tools is used only here.

OR-Tools model of one snapshot (integer costs, everything x10):
  * one vehicle per courier that some order may use, starting where and when its committed work ends; a
    free end node,
  * transit = service time at the stop + travel time; waiting allowed,
  * pickup/delivery pairs on the same vehicle, pickup first; orders already on board are delivery-only and
    fixed to their courier; allowed vehicles = the same candidate couriers our solver uses,
  * pickup service starts no earlier than the ready time. The shift limit (a pickup must end before the
    courier's off time) is checked AFTERWARDS instead of inside the model: every way of writing it as a
    vehicle-dependent side constraint (Element on the vehicle variable, or one conditional constraint per
    vehicle) made OR-Tools' PATH_CHEAPEST_ARC fail to find any first solution on half of the test problems.
    An OR-Tools answer that breaks a shift is reported as infeasible (ortools_feasible = false),
  * costs: 0.2 x travel per arc; food waiting 0.5 x (pickup start - ready) as a soft upper bound; delivery
    time (soft upper bound at placement - service, slope 1) plus lateness (a second, linked time dimension
    with a soft upper bound at placement + target - service, slope 1); dropping an order costs the penalty.

Usage: python -m scripts.ortools_check [--time 5] [--per_instance 8] -> results/results_ortools_check.json
"""
import argparse
import json
import math
import os
import time

import numpy as np

from mdrp import paths
from mdrp import alns as A
from mdrp.alns import PENALTY
from mdrp.baselines import W_DELIVERY, W_LATE, W_TRAVEL, W_WAIT
from mdrp.mdrp_chunks import ROOT, CAL_SEEDS, select_instances
from mdrp.rolling_horizon import GLS, RollingHorizon, path_cheapest_arc

SCALE = 10


class Snapshots(RollingHorizon):
    """Runs the rolling horizon normally and keeps copies of the static problems at chosen epochs."""

    def __init__(self, inst_dir, every, min_req, **kw):
        super().__init__(inst_dir, **kw)
        self.every, self.min_req, self.snaps = every, min_req, []

    def solve(self, T):
        n_ep = len(self.epochs)
        if n_ep % self.every == 0:
            known = self.unassigned | self.postponed
            elig = {r for r in known if self.ready[r] <= T + self.lookahead}
            un, po = self.unassigned, self.postponed
            self.unassigned, self.postponed = elig, known - elig
            prob, _ = self.snapshot(T)
            self.unassigned, self.postponed = un, po
            if len(prob.req_d) >= self.min_req:
                cand = {r: list(prob.cand[r]) for r in prob.req_d}
                self.snaps.append(dict(T=T, starts=list(prob.starts), req_p=dict(prob.req_p),
                                       req_d=dict(prob.req_d), cand=cand,
                                       sunk=sum(W_DELIVERY * (T - self.place[r]) for r in prob.req_d)))
        super().solve(T)


def solve_ortools(prob, time_limit):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    M = prob.M
    used = sorted({k for r in prob.req_d for k in prob.cand[r]})
    vid = {k: v for v, k in enumerate(used)}
    V = len(used)
    # node layout: 0..V-1 vehicle starts, V = shared end, then one node per stop
    stops = []
    for r in prob.req_d:
        if prob.req_p[r] >= 0:
            stops.append(prob.req_p[r])
        stops.append(prob.req_d[r])
    node_of = {s: V + 1 + i for i, s in enumerate(stops)}
    N = V + 1 + len(stops)
    xy = [(prob.starts[k][0], prob.starts[k][1]) for k in used] + [(0.0, 0.0)] + [(M.sx[s], M.sy[s]) for s in stops]
    svc = [0] * (V + 1) + [int(M.ps if M.kind[s] == 0 else M.ds) for s in stops]
    tt = np.zeros((N, N), dtype=np.int64)
    P = np.array(xy)
    D = np.ceil(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) / M.speed).astype(np.int64)
    tt[:, :] = D
    tt[:, V] = 0                                          # to the end node: free
    tt[V, :] = 0
    horizon = int(max(s[2] for s in prob.starts) + 2000)
    man = pywrapcp.RoutingIndexManager(N, V, list(range(V)), [V] * V)
    rt = pywrapcp.RoutingModel(man)
    tl = tt.tolist()

    def time_cb(i, j):
        a, b = man.IndexToNode(i), man.IndexToNode(j)
        return svc[a] + tl[a][b]

    def cost_cb(i, j):
        a, b = man.IndexToNode(i), man.IndexToNode(j)
        return int(round(SCALE * W_TRAVEL * tl[a][b]))

    tcb = rt.RegisterTransitCallback(time_cb)
    ccb = rt.RegisterTransitCallback(cost_cb)
    rt.SetArcCostEvaluatorOfAllVehicles(ccb)
    rt.AddDimension(tcb, horizon, horizon, False, "time")
    rt.AddDimension(tcb, horizon, horizon, False, "time2")
    td, td2 = rt.GetDimensionOrDie("time"), rt.GetDimensionOrDie("time2")
    sol = rt.solver()
    for v, k in enumerate(used):
        st = int(prob.starts[k][2])
        for d in (td, td2):
            d.CumulVar(rt.Start(v)).SetRange(st, st)
    for r in prob.req_d:
        p, d = prob.req_p[r], prob.req_d[r]
        di = man.NodeToIndex(node_of[d])
        allowed = [vid[k] for k in prob.cand[r]]
        # (SetAllowedVehiclesForIndex's Python binding is broken in 9.15: restrict the vehicle variable instead)
        rt.VehicleVar(di).SetValues(allowed if p < 0 else [-1] + allowed)
        sol.Add(td.CumulVar(di) == td2.CumulVar(di))
        plc = int(M.tw[d])
        td.SetCumulVarSoftUpperBound(di, max(0, plc - int(M.ds)), int(SCALE * W_DELIVERY))
        td2.SetCumulVarSoftUpperBound(di, max(0, plc + int(M.target) - int(M.ds)), int(SCALE * W_LATE))
        if p < 0:
            continue                                      # on board: mandatory, fixed courier
        pi = man.NodeToIndex(node_of[p])
        rt.VehicleVar(pi).SetValues([-1] + allowed)
        rt.AddPickupAndDelivery(pi, di)                 # pair hint for the search; the constraints:
        sol.Add(rt.VehicleVar(pi) == rt.VehicleVar(di))
        sol.Add(td.CumulVar(pi) <= td.CumulVar(di))
        sol.Add(td.CumulVar(pi) == td2.CumulVar(pi))
        rdy = int(M.tw[p])
        td.CumulVar(pi).SetMin(rdy)
        td.SetCumulVarSoftUpperBound(pi, rdy, int(SCALE * W_WAIT))
        rt.AddDisjunction([pi, di], int(SCALE * PENALTY), 2)
    sp = pywrapcp.DefaultRoutingSearchParameters()
    sp.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    sp.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    sp.time_limit.FromMilliseconds(int(1000 * time_limit))
    t0 = time.perf_counter()
    res = rt.SolveWithParameters(sp)
    secs = time.perf_counter() - t0
    if res is None:
        return None, secs
    routes = [[] for _ in prob.starts]
    stop_of = {n: s for s, n in node_of.items()}
    for v, k in enumerate(used):
        i = rt.Start(v)
        i = res.Value(rt.NextVar(i))
        while not rt.IsEnd(i):
            routes[k].append(stop_of[man.IndexToNode(i)])
            i = res.Value(rt.NextVar(i))
    served = {r for r in prob.req_d if any(prob.req_d[r] in st for st in routes)}
    return A.build_solution(prob, routes, set(prob.req_d) - served), secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--per_instance", type=int, default=8)
    ap.add_argument("--out", default="results_ortools_check.json")
    args = ap.parse_args()
    args.out = paths.result(args.out)
    cal = [n for s, n in select_instances() if s in CAL_SEEDS]
    picks = [cal[1], cal[4], cal[7]]                     # one instance per calibration seed (the 50%-of-orders variants)
    rows = []
    for name in picks:
        sim = Snapshots(os.path.join(ROOT, name), every=12, min_req=8, time_limit=0.5, interval=5, lookahead=15)
        sim.run()
        snaps = sim.snaps
        idx = np.linspace(0, len(snaps) - 1, min(args.per_instance, len(snaps))).round().astype(int)
        for i in sorted(set(idx.tolist())):
            s = snaps[i]
            prob = A.Problem(sim.M, s["starts"], s["req_p"], s["req_d"], s["cand"])
            ours0 = path_cheapest_arc(prob)
            t0 = time.perf_counter()
            ours = GLS(seed=0).run(prob, ours0.copy(), args.time, s["sunk"])
            t_ours = time.perf_counter() - t0
            ort, t_ort = solve_ortools(prob, args.time)
            ok = ort is not None and all(prob.ev(k, st).ok for k, st in enumerate(ort.routes) if st)
            row = dict(instance=name, T=s["T"], requests=len(s["req_d"]),
                       couriers=len({k for r in s["req_d"] for k in s["cand"][r]}),
                       ours_first=ours0.objective() - s["sunk"], ours=ours.objective() - s["sunk"], ours_secs=t_ours,
                       ortools=(ort.objective() - s["sunk"]) if ort is not None else None, ortools_secs=t_ort,
                       ortools_feasible=ok,
                       ortools_left_out=len(ort.unassigned) if ort is not None else None,
                       ours_left_out=len(ours.unassigned))
            if row["ortools"] is not None:
                row["gap_pct"] = 100 * (row["ours"] / row["ortools"] - 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
    g = [r["gap_pct"] for r in rows if "gap_pct" in r and r["ortools_feasible"]]
    summary = dict(snapshots=len(rows), compared=len(g), mean_gap_pct=float(np.mean(g)) if g else None,
                   median_gap_pct=float(np.median(g)) if g else None, ours_better=int(sum(x < -1e-9 for x in g)),
                   ties=int(sum(abs(x) <= 1e-9 for x in g)), ortools_better=int(sum(x > 1e-9 for x in g)),
                   time_limit_s=args.time,
                   note="cost excludes the part no decision can change (time already elapsed since placement)")
    print(json.dumps(summary, indent=1))
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
