"""Rolling-horizon simulation: re-solve every `interval` minutes, commit near-term stops."""
from __future__ import annotations
import time as _time
from rh_instance import Instance
from rh_sim import CState, Problem, Weights, leg
from ortools_model import SOLVERS


def run_rolling(inst: Instance, solver: str = "ortools", interval: float = 5.0,
                lookahead: float | None = 15.0, time_limit: float = 5.0,
                weights: Weights | None = None, verbose: bool = False):
    """Returns (events, stats). events = committed stops (see rh_sim.leg for fields).

    Rules
    -----
    * At solve time t the solver sees every order placed so far whose pickup has not
      been committed and whose ready time is <= t + lookahead (lookahead=None: all).
    * Orders already picked up stay with their courier (delivery-only nodes).
    * After solving, a courier's stops are committed in order while the courier
      departs for them before t + interval and would not sit waiting for food
      (or the pickup starts within the interval). Uncommitted stops are re-planned.
    """
    w = weights or Weights()
    solve = SOLVERS[solver]
    by_id = {o.id: o for o in inst.orders}
    orders = sorted(inst.orders, key=lambda o: o.placement)
    states = [CState(i, c.id, c.x, c.y, c.on, c.on, c.off) for i, c in enumerate(inst.couriers)]
    unplanned, picked, done, events = {}, {}, set(), []
    n, nxt = len(orders), 0
    stats = dict(solves=0, solve_time=0.0)
    if not orders:
        return events, stats
    t = orders[0].placement
    t_end = max(c.off for c in inst.couriers) + interval
    while t <= t_end:
        while nxt < n and orders[nxt].placement <= t:
            unplanned[orders[nxt].id] = orders[nxt]
            nxt += 1
        locked_ids = [oid for oid in picked if oid not in done]
        if not unplanned and not locked_ids:
            if nxt >= n:
                break
            t = orders[nxt].placement  # idle: jump to next arrival
            continue
        t_next = t + interval
        active = [c for c in states if c.off > max(t, c.avail) and c.on <= t_next + (lookahead or 30)]
        pos_of = {c.idx: k for k, c in enumerate(active)}
        pool = [o for o in unplanned.values() if lookahead is None or o.ready <= t + lookahead]
        locked = [(by_id[oid], pos_of[picked[oid]]) for oid in locked_ids if picked[oid] in pos_of]
        if active and (pool or locked):
            prob = Problem(t, active, pool, locked)
            t_s = _time.perf_counter()
            routes = solve(inst, prob, w, time_limit)
            stats["solves"] += 1
            stats["solve_time"] += _time.perf_counter() - t_s
            for k, stops in routes.items():
                cs = active[k]
                for kind, oid in stops:
                    e = leg(inst, cs, t, kind, by_id[oid])
                    ok = e["depart"] <= cs.off and e["depart_from"] < t_next and (
                        kind == "D" or e["wait"] == 0 or e["start"] <= t_next)
                    if not ok:
                        break
                    events.append(e)
                    cs.x, cs.y, cs.avail = e["x"], e["y"], e["depart"]
                    if kind == "P":
                        picked[oid] = cs.idx
                        unplanned.pop(oid, None)
                    else:
                        done.add(oid)
            if verbose:
                print(f"t={t:7.1f} pool={len(pool):3d} locked={len(locked):3d} "
                      f"couriers={len(active):3d} committed={len(events)}")
        t = t_next
    return events, stats
