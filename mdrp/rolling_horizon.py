"""Rolling-horizon optimization for the MDRP (the proposal's method (c)), implemented from scratch.

Every `interval` minutes the platform solves a static pickup-and-delivery problem over the orders it knows
and has not yet served, then executes the plan until the next solve:

  * problem: every known unserved order whose food is ready within `lookahead` minutes (later ones wait for
    a later solve); orders already picked up are delivery-only and stay on their courier; each courier starts
    where and when its committed work ends and may pick up only inside its shift; an order can be left out at
    a large penalty, so the problem is always feasible; the objective is the team's (delivery time +
    lateness + food waiting + travel, baselines.py),
  * first solution: path cheapest arc, built here (see path_cheapest_arc),
  * improvement: guided local search for `time_limit` seconds, built here (see GLS),
  * rolling: only the stops a courier starts before the next solve are committed; new orders wait for the
    next solve. The next solve starts again from path cheapest arc (warm=True keeps the previous plan
    instead, an ablation).

It runs inside the same simulator as the online ALNS (online_alns.OnlineALNS: same state, same commit rule,
same courier candidate lists, same solution writer), so only the optimizer differs between the two.
Only no future order is ever used: `lookahead` limits which KNOWN orders are planned, by ready time.

Usage: python -m mdrp.rolling_horizon <instance_dir> <out_dir> [--time_limit 5] [--interval 5] [--lookahead 15]
"""
import argparse
import heapq
import json
import math
import os
import random
import time

import numpy as np

from mdrp import alns as A
from mdrp.alns import INF, PENALTY
from mdrp.baselines import W_DELIVERY
from mdrp.online_alns import OnlineALNS


# ------------------------------------------------------------------------------------- first solution
def path_cheapest_arc(prob, rng=None):
    """First solution in the spirit of OR-Tools' PATH_CHEAPEST_ARC: routes are grown one arc at a time,
    always taking the cheapest feasible next arc from the end of a route.

    The cost of an arc is the time at which the courier would finish the next stop (travel plus waiting for
    the food plus service). All couriers' routes grow together, always extending the one whose next arc ends
    earliest. OR-Tools grows one vehicle's route at a time; with lateness as a soft cost (as here) that hands
    almost every order to the first couriers, so the routes are grown in parallel instead.

    A pickup is allowed only on a courier in the request's candidate list that finishes it inside its
    shift; a delivery only after its pickup on the same route. Requests nobody can take are left out."""
    M = prob.M
    sx, sy, kind, tw = M.sx, M.sy, M.kind, M.tw
    sp, ps, ds = M.speed, M.ps, M.ds
    K = len(prob.starts)
    pos = [[s[0], s[1], s[2]] for s in prob.starts]
    off = [s[3] for s in prob.starts]
    routes = [[] for _ in range(K)]
    pending = [set() for _ in range(K)]                 # deliveries the courier still owes
    todo = set()
    by_k = [[] for _ in range(K)]                       # pickups each courier may take
    for r in prob.req_d:
        if prob.req_p[r] < 0:
            pending[prob.cand[r][0]].add(prob.req_d[r])
        else:
            todo.add(r)
            for k in prob.cand[r]:
                by_k[k].append(r)
    ver = [0] * K
    heap = []

    def push(k):
        x, y, t = pos[k]
        for d in pending[k]:
            tt = math.ceil(math.hypot(sx[d] - x, sy[d] - y) / sp)
            heapq.heappush(heap, (t + tt + ds, tt, k, d, -1, ver[k]))
        for r in by_k[k]:
            if r not in todo:
                continue
            p = prob.req_p[r]
            tt = math.ceil(math.hypot(sx[p] - x, sy[p] - y) / sp)
            done = max(t + tt, tw[p]) + ps
            if done <= off[k]:
                heapq.heappush(heap, (done, tt, k, p, r, ver[k]))

    for k in range(K):
        if pending[k] or by_k[k]:
            push(k)
    while heap:
        done, tt, k, s, r, v = heapq.heappop(heap)
        if v != ver[k] or (r >= 0 and r not in todo):
            continue                                    # stale: the courier moved or the order was taken
        routes[k].append(s)
        pos[k] = [sx[s], sy[s], done]
        if r >= 0:
            todo.discard(r)
            pending[k].add(prob.req_d[r])
        else:
            pending[k].discard(s)
        ver[k] += 1
        push(k)
    return A.build_solution(prob, routes, todo)


# ------------------------------------------------------------------------------------ guided local search
class GLS:
    """Guided local search (Voudouris and Tsang), the improvement method the proposal names.

    Local search minimizes the augmented cost  f(s) + lam * sum of penalties of the arcs s uses.  Moves, for one
    request at a time (first improvement, with "don't look" bits so only requests near a change are
    re-examined):
      * pair relocate: take the order's pickup and delivery out and put them back at the best place on any
        candidate courier (also the same one, or into the plan if it was left out),
      * stop relocate: move only its pickup, or only its delivery, to another place in its route,
      * pair exchange: swap the order with an order of another candidate courier, each at its best place.
    At a local minimum every arc of the current solution gets utility travel(a, b) / (1 + penalty(a, b)) and
    the arcs of maximum utility are penalized by one, which pushes the search out of that minimum. The best
    solution under the real cost f is returned. lam = alpha * (cost of the first local minimum) / (#arcs)."""

    def __init__(self, alpha=0.1, patience=200, seed=0, exchange=True):
        self.alpha, self.patience, self.exchange = alpha, patience, exchange
        self.rng = random.Random(seed)
        self.stats = {}

    # arcs: start of route k is node -(k + 1), stops keep their ids
    def _node_xy(self, prob, a):
        if a < 0:
            st = prob.starts[-a - 1]
            return st[0], st[1]
        return prob.M.sx[a], prob.M.sy[a]

    def _arc_tt(self, prob, a, b):
        x1, y1 = self._node_xy(prob, a)
        x2, y2 = self._node_xy(prob, b)
        return math.ceil(math.hypot(x2 - x1, y2 - y1) / prob.M.speed)

    def _psum(self, k, stops):
        pen = self.pen
        if not pen:
            return 0.0
        prev, s = -(k + 1), 0.0
        for b in stops:
            s += pen.get((prev, b), 0)
            prev = b
        return s

    def _aug(self, prob, k, stops):
        c = prob.ev(k, stops).cost if stops else 0.0
        return c + self.lam * self._psum(k, stops)

    def _pen_delta(self, k, stops, p, d):
        """Penalty change of inserting p before stop i and d before stop j: (L+1, L+1) array, or a vector
        over j if p < 0. None if no penalized arc is involved."""
        pen = self.pen
        if not pen:
            return None
        seq = [-(k + 1)] + list(stops)
        L = len(stops)
        g = pen.get

        def slot(i, v):
            a = seq[i]
            out = g((a, v), 0)
            if i < L:
                b = seq[i + 1]
                out += g((v, b), 0) - g((a, b), 0)
            return out

        Bd = np.array([slot(j, d) for j in range(L + 1)], dtype=float)
        if p < 0:
            return Bd if Bd.any() else None
        Ap = np.array([slot(i, p) for i in range(L + 1)], dtype=float)
        C = np.empty(L + 1)
        for i in range(L + 1):
            a = seq[i]
            c = g((a, p), 0) + g((p, d), 0)
            if i < L:
                b = seq[i + 1]
                c += g((d, b), 0) - g((a, b), 0)
            C[i] = c
        if not (Ap.any() or Bd.any() or C.any()):
            return None
        P = Ap[:, None] + Bd[None, :]
        P[np.arange(L + 1), np.arange(L + 1)] = C
        return P

    def _best_insert(self, prob, r, k, stops):
        """(augmented cost increase, i, j) of the best insertion of request r into route k (stops)."""
        p, d = prob.req_p[r], prob.req_d[r]
        P = self._pen_delta(k, stops, p, d)
        if P is None:                                       # no penalty involved: the shared fast path
            o = prob.options(r, k, stops)
            if not o:
                return INF, -1, -1
            return o[0][0], o[0][2], o[0][3]
        key = (r, k, stops)
        base = self.mcache.get(key)                         # real-cost table, reused while the route is unchanged
        if base is None:
            e = prob.ev(k, stops)
            base = (e.insert_delivery(prob.M, d) if p < 0 else e.insert_full(prob.M, p, d)) - e.cost
            self.mcache[key] = base
        c = base + self.lam * P
        if p < 0:
            j = int(np.argmin(c))
            return (float(c[j]), -1, j) if np.isfinite(c[j]) else (INF, -1, -1)
        f = int(np.argmin(c))
        i, j = divmod(f, c.shape[1])
        return (float(c[i, j]), i, j) if np.isfinite(c[i, j]) else (INF, -1, -1)

    def _relocate(self, prob, sol, r):
        """Best pair relocation of r; applies it if it lowers the augmented cost. Returns touched routes."""
        k0 = sol.where.get(r)
        p, d = prob.req_p[r], prob.req_d[r]
        if k0 is None:
            gain_out, rest0 = PENALTY, None                  # leaving the plan's "left out" list
        else:
            st = sol.routes[k0]
            rest0 = tuple(s for s in st if s != p and s != d)
            gain_out = self._aug(prob, k0, st) - self._aug(prob, k0, rest0)
        best = (-1e-9, None)
        for k in prob.cand[r]:
            base = rest0 if k == k0 else sol.routes[k]
            c, i, j = self._best_insert(prob, r, k, base)
            delta = c - gain_out
            if delta < best[0]:
                best = (delta, (k, i, j))
        if best[1] is None:
            return ()
        k, i, j = best[1]
        if k0 is None:
            sol.unassigned.discard(r)
        else:
            A.remove_request(prob, sol, r)
        A.insert_request(prob, sol, r, k, i, j)
        return (k0, k) if k0 is not None and k0 != k else (k,)

    def _stop_moves(self, prob, sol, r):
        """Moves only the pickup or only the delivery of r inside its route."""
        k = sol.where.get(r)
        if k is None:
            return ()
        st = sol.routes[k]
        cur = self._aug(prob, k, st)
        best = (cur - 1e-9, None)
        p, d = prob.req_p[r], prob.req_d[r]
        for s in ((p, d) if p >= 0 else (d,)):
            rest = tuple(x for x in st if x != s)
            if s == p:
                lo, hi = 0, rest.index(d)                    # pickup must stay before its delivery
            else:
                lo, hi = (rest.index(p) + 1 if p >= 0 else 0), len(rest)
            for b in range(lo, hi + 1):
                new = rest[:b] + (s,) + rest[b:]
                if new == st:
                    continue
                e = prob.ev(k, new)
                if not e.ok:
                    continue
                c = e.cost + self.lam * self._psum(k, new)
                if c < best[0]:
                    best = (c, new)
        if best[1] is None:
            return ()
        A._set_route(prob, sol, k, best[1])
        return (k,)

    def _exchange(self, prob, sol, r):
        """Pair exchange: swap order r with an order s on another candidate courier, each going to the best
        place in the other's route. Orders already on board never move to another courier."""
        kA = sol.where.get(r)
        pr, dr = prob.req_p[r], prob.req_d[r]
        if kA is None or pr < 0:
            return ()
        stA = sol.routes[kA]
        restA = tuple(x for x in stA if x != pr and x != dr)
        augA, augRA = self._aug(prob, kA, stA), self._aug(prob, kA, restA)
        best = (-1e-9, None)
        for kB in prob.cand[r]:
            if kB == kA or not sol.routes[kB]:
                continue
            stB = sol.routes[kB]
            augB = None
            for s in sorted({self.req_of[x] for x in stB}):
                ps_, ds_ = prob.req_p[s], prob.req_d[s]
                if ps_ < 0 or kA not in prob.cand[s]:
                    continue
                restB = tuple(x for x in stB if x != ps_ and x != ds_)
                if augB is None:
                    augB = self._aug(prob, kB, stB)
                augRB = self._aug(prob, kB, restB)
                c_s, i_s, j_s = self._best_insert(prob, s, kA, restA)
                if c_s == INF:
                    continue
                c_r, i_r, j_r = self._best_insert(prob, r, kB, restB)
                if c_r == INF:
                    continue
                delta = (augRA + c_s - augA) + (augRB + c_r - augB)
                if delta < best[0]:
                    best = (delta, (kB, s, i_r, j_r, i_s, j_s))
        if best[1] is None:
            return ()
        kB, s, i_r, j_r, i_s, j_s = best[1]
        A.remove_request(prob, sol, r)
        A.remove_request(prob, sol, s)
        A.insert_request(prob, sol, r, kB, i_r, j_r)
        A.insert_request(prob, sol, s, kA, i_s, j_s)
        return (kA, kB)

    def _penalize(self, prob, sol):
        """Adds one penalty to the arcs of maximum utility; returns the routes that hold them."""
        best_u, arcs = 0.0, []
        for k, st in enumerate(sol.routes):
            prev = -(k + 1)
            for b in st:
                key = (prev, b)
                tt = self.tt_cache.get(key)
                if tt is None:
                    tt = self.tt_cache[key] = self._arc_tt(prob, prev, b)
                u = tt / (1.0 + self.pen.get(key, 0))
                if u > best_u + 1e-12:
                    best_u, arcs = u, [(key, k)]
                elif u > 0 and abs(u - best_u) <= 1e-12:
                    arcs.append((key, k))
                prev = b
        for key, _ in arcs:
            self.pen[key] = self.pen.get(key, 0) + 1
        return {k for _, k in arcs}

    def run(self, prob, sol, time_limit, sunk=0.0):
        t0 = time.perf_counter()
        self.pen, self.lam, self.tt_cache, self.mcache = {}, 0.0, {}, {}
        reqs = list(prob.req_d)
        best, f_best = sol.copy(), sol.objective()
        n_opt = since_best = moves = 0
        if not reqs or not time_limit:
            self.stats = {"local_minima": 0, "moves": 0, "secs": time.perf_counter() - t0}
            return best
        self.req_of = {}
        for r in reqs:
            self.req_of[prob.req_d[r]] = r
            if prob.req_p[r] >= 0:
                self.req_of[prob.req_p[r]] = r
        inv = {}
        for r in reqs:
            for k in prob.cand[r]:
                inv.setdefault(k, []).append(r)
        active = set(reqs)
        while True:
            if time.perf_counter() - t0 >= time_limit:
                break
            if active:
                r = self.rng.choice(tuple(active))
                active.discard(r)
                touched = (self._relocate(prob, sol, r) or self._stop_moves(prob, sol, r)
                           or (self.exchange and self._exchange(prob, sol, r)))
                if touched:
                    moves += 1
                    active.add(r)
                    for k in touched:
                        if k is not None:
                            active.update(inv.get(k, ()))
                    active.update(sol.unassigned)
                    f = sol.objective()
                    if f < f_best - 1e-9:
                        best, f_best, since_best = sol.copy(), f, 0
                continue
            # local minimum of the augmented cost
            n_opt += 1
            f = sol.objective()
            if f < f_best - 1e-9:
                best, f_best, since_best = sol.copy(), f, 0
            else:
                since_best += 1
            if self.patience is not None and since_best >= self.patience:
                break
            if self.lam == 0.0:
                n_arcs = sum(len(st) for st in sol.routes)
                if n_arcs == 0:
                    break
                self.lam = self.alpha * max(1.0, sol.total - sunk) / n_arcs
            for k in self._penalize(prob, sol):
                active.update(inv.get(k, ()))
            if not active:
                break
        self.stats = {"local_minima": n_opt, "moves": moves, "secs": time.perf_counter() - t0}
        return best


# --------------------------------------------------------------------------------------- rolling horizon
class RollingHorizon(OnlineALNS):
    def __init__(self, inst_dir, time_limit=5.0, interval=5, lookahead=15, lazy=True, k_near=20, seed=0,
                 alpha=0.1, patience=200, warm=False):
        super().__init__(inst_dir, budget=0.0, interval=interval, mode="batch", lazy=lazy, k_near=k_near, seed=seed)
        self.time_limit = time_limit
        self.lookahead = INF if lookahead is None else lookahead
        self.warm = warm
        self.gls = GLS(alpha, patience, seed)
        self.postponed = set()

    def solve(self, T):
        known = self.unassigned | self.postponed
        self.unassigned = {r for r in known if self.ready[r] <= T + self.lookahead}
        self.postponed = known - self.unassigned
        prob, cur = self.snapshot(T)
        t0 = time.perf_counter()
        sol = path_cheapest_arc(prob)
        f_pca = sol.objective()
        if self.warm:                                   # ablation: also consider the previous plan
            A.repair(prob, cur, sorted(cur.unassigned), 1)
            if cur.objective() < sol.objective():
                sol = cur
        sunk = sum(W_DELIVERY * (T - self.place[r]) for r in prob.req_d)
        sol = self.gls.run(prob, sol, self.time_limit, sunk)
        self.epochs.append({"T": T, "requests": len(prob.req_d),
                            "open": sum(1 for r in prob.req_d if prob.req_p[r] >= 0),
                            "postponed": len(self.postponed), "unassigned": len(sol.unassigned),
                            "f_start": f_pca, "f_end": sol.objective(), "iters": self.gls.stats.get("moves", 0),
                            "local_minima": self.gls.stats.get("local_minima", 0),
                            "secs": time.perf_counter() - t0})
        self.commit_plan(sol)

    def run(self, verbose=False):
        t_wall = time.perf_counter()
        by_time = {}
        for r, p in enumerate(self.place):
            by_time.setdefault(p, []).append(r)
        first, last = min(self.place), max(self.place)
        T = self.interval * math.ceil(first / self.interval)
        while T <= last + self.interval or ((self.unassigned or self.postponed) and T <= max(self.off)):
            self.advance(T)
            self.last_T = float(T)
            for t in range(int(T) - self.interval + 1, int(T) + 1):
                for r in by_time.get(t, []):
                    self.status[r] = "open"
                    self.unassigned.add(r)               # known, waiting for this solve
            self.solve(T)
            if verbose and len(self.epochs) % 20 == 0:
                e = self.epochs[-1]
                print(f"  T={T:5.0f} requests {e['requests']:4d} postponed {e['postponed']:3d} "
                      f"left out {e['unassigned']:3d} f {e['f_start']:10.1f} -> {e['f_end']:10.1f}", flush=True)
            T += self.interval
        self.advance(float("inf"))
        self.runtime = time.perf_counter() - t_wall
        return self

    def write_solution(self, out_dir):
        info = super().write_solution(out_dir)
        info.pop("operator_weights", None)
        info.pop("alns_iters", None)
        info["gls_moves"] = int(sum(e["iters"] for e in self.epochs))
        info["gls_local_minima"] = int(sum(e["local_minima"] for e in self.epochs))
        info["solve_secs"] = info.pop("alns_secs")
        info["mean_postponed"] = float(np.mean([e["postponed"] for e in self.epochs])) if self.epochs else 0.0
        with open(os.path.join(out_dir, "run_info.json"), "w") as f:
            json.dump(info, f, indent=1)
        return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--time_limit", type=float, default=5.0, help="GLS seconds per solve (0 = first solution only)")
    ap.add_argument("--interval", type=int, default=5)
    ap.add_argument("--lookahead", type=float, default=15.0, help="plan known orders ready within this many minutes (-1 = all)")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--no_lazy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sim = RollingHorizon(args.instance_dir, args.time_limit, args.interval,
                         None if args.lookahead < 0 else args.lookahead, not args.no_lazy, 20, args.seed,
                         args.alpha, args.patience or None, args.warm)
    sim.run(verbose=True)
    info = sim.write_solution(args.out_dir)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
