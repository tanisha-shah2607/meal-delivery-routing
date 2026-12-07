"""Static solvers used inside the rolling-horizon loop.

solve_ortools : OR-Tools routing model (the actual method).
solve_greedy  : cheapest-insertion fallback (used for tests / sanity checks).

Both take a `Problem` and return {courier_position: [(kind, order_id), ...]}
where kind is 'P' (pickup) or 'D' (delivery).
"""
from __future__ import annotations
from rh_instance import Instance
from rh_sim import Problem, Weights, route_cost, INF

SEC = 60  # OR-Tools needs integers: model time in seconds
OBJECTIVE_SCALE = 10


def solve_ortools(inst: Instance, prob: Problem, w: Weights, time_limit_s: float = 5.0):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    K = len(prob.couriers)
    if K == 0 or (not prob.pool and not prob.locked):
        return {}
    t0 = prob.t

    # ---- nodes: 0..K-1 courier starts, K shared end, then order nodes
    xy, svc = [], []
    for c in prob.couriers:
        xy.append((c.x, c.y)); svc.append(0)
    xy.append((0.0, 0.0)); svc.append(0)  # end node (index K)
    END = K
    node_order = {}  # node -> (kind, order)
    pairs, locked_nodes = [], []

    def add_node(x, y, s, kind, o):
        xy.append((x, y)); svc.append(int(round(s * SEC)))
        node_order[len(xy) - 1] = (kind, o)
        return len(xy) - 1

    for o in prob.pool:
        p = add_node(o.px, o.py, inst.pickup_service, "P", o)
        d = add_node(o.dx, o.dy, inst.dropoff_service, "D", o)
        pairs.append((p, d))
    for o, pos in prob.locked:
        d = add_node(o.dx, o.dy, inst.dropoff_service, "D", o)
        locked_nodes.append((d, pos))

    n = len(xy)
    tt = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j or j == END or i == END:
                continue
            tt[i][j] = int(round(inst.travel(xy[i][0], xy[i][1], xy[j][0], xy[j][1]) * SEC))

    H = int(max(c.off for c in prob.couriers) * SEC - t0 * SEC) + 1
    H = max(H, 1)

    manager = pywrapcp.RoutingIndexManager(n, K, list(range(K)), [END] * K)
    routing = pywrapcp.RoutingModel(manager)

    def transit(i, j):
        a, b = manager.IndexToNode(i), manager.IndexToNode(j)
        return tt[a][b] + svc[a]

    def travel_cost(i, j):
        a, b = manager.IndexToNode(i), manager.IndexToNode(j)
        return round(OBJECTIVE_SCALE * w.travel * tt[a][b])

    tcb = routing.RegisterTransitCallback(transit)
    routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(travel_cost))
    routing.AddDimension(tcb, H, H, False, "Time")
    time = routing.GetDimensionOrDie("Time")
    # second clock, tied to the first, so delivery nodes can carry two soft costs
    routing.AddDimension(tcb, H, H, False, "Time2")
    time2 = routing.GetDimensionOrDie("Time2")
    solver = routing.solver()

    # courier windows
    for v, c in enumerate(prob.couriers):
        start_s = int(round(max(c.avail, t0, c.on) * SEC - t0 * SEC))
        end_s = int(round(c.off * SEC - t0 * SEC))
        time.CumulVar(routing.Start(v)).SetRange(min(start_s, H), H)
        time.CumulVar(routing.End(v)).SetRange(0, max(end_s, 0))
        time2.CumulVar(routing.Start(v)).SetRange(0, H)
        time2.CumulVar(routing.End(v)).SetRange(0, H)

    def idx(node):
        return manager.NodeToIndex(node)

    def rel(tmin):
        return max(0, int(round(tmin * SEC - t0 * SEC)))

    # precedence / same courier / optional orders
    for p, d in pairs:
        o = node_order[p][1]
        pi, di = idx(p), idx(d)
        routing.AddPickupAndDelivery(pi, di)
        solver.Add(routing.VehicleVar(pi) == routing.VehicleVar(di))
        solver.Add(time.CumulVar(pi) <= time.CumulVar(di))
        solver.Add(routing.ActiveVar(pi) == routing.ActiveVar(di))
        routing.AddDisjunction([pi], w.drop_penalty)
        routing.AddDisjunction([di], 0)  # dropped together with its pickup
        time.CumulVar(pi).SetMin(rel(o.ready))                       # no pickup before ready
        time.SetCumulVarSoftUpperBound(pi, rel(o.ready), w.food)     # food waiting
        _delivery_costs(solver, time, time2, di, o, rel, t0, inst, w)

    for d, pos in locked_nodes:
        o = node_order[d][1]
        di = idx(d)
        routing.SetAllowedVehiclesForIndex([pos], di)
        routing.AddDisjunction([di], w.drop_penalty * 10)
        _delivery_costs(solver, time, time2, di, o, rel, t0, inst, w)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(time_limit_s * 1000))

    sol = routing.SolveWithParameters(params)
    if sol is None:
        return {}
    routes = {}
    for v in range(K):
        i = sol.Value(routing.NextVar(routing.Start(v)))
        stops = []
        while not routing.IsEnd(i):
            kind, o = node_order[manager.IndexToNode(i)]
            stops.append((kind, o.id))
            i = sol.Value(routing.NextVar(i))
        routes[v] = stops
    return routes


def _delivery_costs(solver, time, time2, di, o, rel, t0, inst, w):
    """delivery-time cost  = w.delivery * (drop - placement)
       lateness cost       = w.late * max(0, drop - placement - target)"""
    # linear delivery time: soft upper bound at 0 charges coef * cumul (relative to now);
    # the constant (t0 - placement) does not change the optimum.
    time.SetCumulVarSoftUpperBound(di, 0, round(OBJECTIVE_SCALE * w.delivery))
    solver.Add(time2.CumulVar(di) == time.CumulVar(di))
    time2.SetCumulVarSoftUpperBound(
        di, rel(o.placement + inst.target_ctd), round(OBJECTIVE_SCALE * w.late)
    )


def solve_greedy(inst: Instance, prob: Problem, w: Weights, time_limit_s: float = 0.0):
    """Cheapest insertion over all couriers; skips orders that cannot be inserted."""
    by_id = {o.id: o for o in prob.pool}
    by_id.update({o.id: o for o, _ in prob.locked})
    routes = {k: [] for k in range(len(prob.couriers))}
    for o, pos in prob.locked:
        routes[pos].append(("D", o.id))
    for o in sorted(prob.pool, key=lambda o: o.ready):
        best = (INF, None, None, None)
        for k, c in enumerate(prob.couriers):
            base = route_cost(inst, c, prob.t, routes[k], by_id, w)
            r = routes[k]
            for i in range(len(r) + 1):
                for j in range(i, len(r) + 1):
                    cand = r[:i] + [("P", o.id)] + r[i:j] + [("D", o.id)] + r[j:]
                    if not _locked_ok(cand, prob, k):
                        continue
                    delta = route_cost(inst, c, prob.t, cand, by_id, w) - base
                    if delta < best[0]:
                        best = (delta, k, i, j)
        if best[1] is not None:
            _, k, i, j = best
            r = routes[k]
            routes[k] = r[:i] + [("P", o.id)] + r[i:j] + [("D", o.id)] + r[j:]
    return routes


def _locked_ok(route, prob, k):
    return True  # locked deliveries are already on their own courier's route


SOLVERS = {"ortools": solve_ortools, "greedy": solve_greedy}
