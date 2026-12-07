"""Shared bookkeeping: weights, courier state, route simulation, metrics."""
from __future__ import annotations
from dataclasses import dataclass, field
from rh_instance import Instance, Order

INF = float("inf")


@dataclass
class Weights:
    """Weights matching the objective used by baselines.py and full_eval.py."""
    travel: float = 0.2
    delivery: float = 1.0
    late: float = 1.0
    food: float = 0.5
    drop_penalty: int = 1_000_000  # per order left unserved in a solve (soft)


@dataclass
class CState:
    """Mutable courier state in the rolling simulation."""
    idx: int
    cid: int
    x: float
    y: float
    avail: float   # time courier is free at (x, y)
    on: float
    off: float


@dataclass
class Problem:
    t: float
    couriers: list   # list[CState] active in this solve (position = vehicle index)
    pool: list       # list[Order] still unassigned (pickup not committed)
    locked: list     # list[(Order, courier_pos)] picked up, delivery pending


def leg(inst: Instance, cs: CState, t: float, kind: str, o: Order, x=None, y=None, avail=None):
    """Earliest-time execution of one stop starting from (x, y, avail). Returns a dict."""
    x = cs.x if x is None else x
    y = cs.y if y is None else y
    avail = cs.avail if avail is None else avail
    dep0 = max(avail, t, cs.on)
    tx, ty = (o.px, o.py) if kind == "P" else (o.dx, o.dy)
    trav = inst.travel(x, y, tx, ty)
    arr = dep0 + trav
    if kind == "P":
        start = max(arr, o.ready)
        dep = start + inst.pickup_service
    else:
        start = arr
        dep = start + inst.dropoff_service
    return dict(kind=kind, order=o.id, courier=cs.cid, x=tx, y=ty, depart_from=dep0,
                travel=trav, arrival=arr, start=start, depart=dep,
                wait=max(0.0, o.ready - arr) if kind == "P" else 0.0)


def route_cost(inst: Instance, cs: CState, t: float, stops, by_id, w: Weights) -> float:
    """Weighted cost of a stop list executed from cs; INF if it breaks the shift."""
    x, y, av = cs.x, cs.y, cs.avail
    cost = 0.0
    for kind, oid in stops:
        o = by_id[oid]
        e = leg(inst, cs, t, kind, o, x, y, av)
        cost += w.travel * e["travel"]
        if kind == "P":
            cost += w.food * (e["start"] - o.ready)
        else:
            dt = e["arrival"] - o.placement
            cost += w.delivery * dt + w.late * max(0.0, dt - inst.target_ctd)
        x, y, av = e["x"], e["y"], e["depart"]
        if av > cs.off:
            return INF
    return cost


def metrics(inst: Instance, events: list, w: Weights, runtime_s: float = 0.0) -> dict:
    pick = {}
    drop = {}
    travel = 0.0
    for e in events:
        travel += e["travel"]
        if e["kind"] == "P":
            pick[e["order"]] = e
        else:
            drop[e["order"]] = e
    by_id = {o.id: o for o in inst.orders}
    n_del = len(drop)
    dts = [drop[i]["arrival"] - by_id[i].placement for i in drop]
    late = [max(0.0, d - inst.target_ctd) for d in dts]
    food = [pick[i]["start"] - by_id[i].ready for i in drop]
    total = (w.travel * travel + w.delivery * sum(dts) + w.late * sum(late) + w.food * sum(food))
    return dict(
        instance=inst.name, orders=len(inst.orders), delivered=n_del,
        undelivered=len(inst.orders) - n_del,
        travel_min=round(travel, 2),
        avg_delivery_min=round(sum(dts) / n_del, 2) if n_del else None,
        late_deliveries=sum(1 for l in late if l > 0),
        total_lateness_min=round(sum(late), 2),
        food_wait_min=round(sum(food), 2),
        total_cost=round(total, 2),
        cost_per_delivered=round(total / n_del, 2) if n_del else None,
        runtime_s=round(runtime_s, 2),
    )


def validate(inst: Instance, events: list) -> list:
    """Return a list of feasibility violations (empty = feasible)."""
    errs = []
    by_id = {o.id: o for o in inst.orders}
    cour = {c.id: c for c in inst.couriers}
    seen = {}
    for e in events:
        key = (e["order"], e["kind"])
        if key in seen:
            errs.append(f"duplicate {key}")
        seen[key] = e
        c = cour[e["courier"]]
        if e["kind"] == "P" and e["start"] < by_id[e["order"]].ready - 1e-6:
            errs.append(f"pickup before ready: order {e['order']}")
        if e["depart"] > c.off + 1e-6:
            errs.append(f"courier {c.id} works past shift end")
        if e["depart_from"] < c.on - 1e-6:
            errs.append(f"courier {c.id} works before shift start")
    for (oid, k), e in seen.items():
        if k == "D":
            p = seen.get((oid, "P"))
            if p is None:
                errs.append(f"delivery without pickup: {oid}")
            elif p["courier"] != e["courier"] or p["depart"] > e["depart_from"] + 1e-6:
                errs.append(f"precedence/courier violation: {oid}")
    return errs
