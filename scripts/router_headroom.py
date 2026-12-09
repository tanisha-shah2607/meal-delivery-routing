"""How much room does any router have on the full test instances?

Replays each of the 10 test instances with the classical insertion router, for both assignment rules
(nearest courier, greedy). At every decision where the chosen courier has 2 or more open orders it scores,
on that same courier state:
  (a) the route cheapest insertion produced,
  (b) the route of the retrained attention model (attn_full_s0.pt, greedy decoding),
  (c) the exact best route (depth-first branch and bound, states with up to 6 orders).
Costs are the shared cost function (chunk_env.step) from the moment the courier can start.

Output: results/results_router_headroom.json. Usage: python -m scripts.router_headroom
"""
import json
import os
from multiprocessing import Pool

import numpy as np

from mdrp import paths
from mdrp import baselines as B
from mdrp import online_attention as OA
from mdrp.chunk_env import step, stop_xy
from mdrp.mdrp_chunks import ROOT
from mdrp.mdrp_data import Instance
from mdrp.mdrp_chunks import test_instances

MAXN = 6


def seq_cost(st, seq):
    xy = stop_xy(st)
    x, y = st["courier"]
    t, cost = 0, 0.0
    for s in seq:
        x, y, t, c, _ = step(st, xy, x, y, t, s)
        cost += c
    return cost


def best_route(st, ub):
    """Exact best route cost (on-board pickups already done), pruned by the upper bound ub."""
    n = len(st["orders"])
    xy = stop_xy(st)
    best = [ub + 1e-9, None]
    picked0 = {i for i in range(n) if st["onboard"][i]}
    total = 2 * n - len(picked0)

    def dfs(x, y, t, cost, seq, picked, done):
        if cost >= best[0]:
            return
        if len(seq) == total:
            best[0], best[1] = cost, list(seq)
            return
        for s in range(n):
            if s not in picked:
                nx, ny, nt, c, _ = step(st, xy, x, y, t, s)
                picked.add(s); seq.append(s)
                dfs(nx, ny, nt, cost + c, seq, picked, done)
                seq.pop(); picked.discard(s)
        for s in range(n):
            if s in picked and s not in done:
                nx, ny, nt, c, _ = step(st, xy, x, y, t, s + n)
                done.add(s); seq.append(s + n)
                dfs(nx, ny, nt, cost + c, seq, picked, done)
                seq.pop(); done.discard(s)

    x, y = st["courier"]
    dfs(x, y, 0, 0.0, [], set(picked0), set())
    return best[0] if best[1] is not None else ub


def job(args):
    """The online_attention.run loop with router = insertion, scoring every decision state on the way."""
    name, assign = args
    inst = Instance(os.path.join(ROOT, name))
    ctx = B.Ctx(inst)
    routes = {c: [] for c in inst.couriers.index}
    scheds = {c: [] for c in routes}
    state = {c: (c, ctx.on[c]) for c in routes}
    out = []
    for o in sorted(inst.orders.index, key=lambda o: (ctx.placement[o], int(o[1:]))):
        t = ctx.placement[o]
        choice = B.nn_choose(ctx, routes, state, o, t) if assign == "nn" \
            else B.greedy_choose(ctx, routes, scheds, o, t)
        if choice is None:
            continue
        c, new_stops = choice
        if assign == "nn":
            ins = B.greedy_choose(ctx, {c: routes[c]}, {c: scheds[c]}, o, t)
            if ins is not None:
                new_stops = ins[1]
        nf, loc, free = OA.frozen_split(ctx, c, routes[c], scheds[c], t)
        suffix = routes[c][nf:] + [("P", o), ("D", o)]
        st, orders = OA.courier_state(ctx, inst, c, suffix, loc, free, t)
        if st["n"] > 1:
            n = st["n"]
            idx = {oo: i for i, oo in enumerate(orders)}
            ins_seq = [idx[oo] if k == "P" else idx[oo] + n for k, oo in new_stops[nf:]]
            ic = seq_cost(st, ins_seq)
            opt = best_route(st, ic) if n <= MAXN else None
            st.pop("_xy", None)
            out.append({"st": st, "ins": ic, "opt": opt})
        routes[c] = new_stops
        scheds[c] = ctx.schedule(c, new_stops)
        state[c] = (scheds[c][-1][3], scheds[c][-1][2])
    return name, assign, out


def main():
    import torch
    from mdrp.attention_model import make_batch
    from mdrp.attention_model import load_model
    jobs = [(n, a) for n in test_instances() for a in ("nn", "greedy")]
    with Pool(8) as pool:
        res = pool.map(job, jobs)
    model = load_model("attn_full_s0.pt")
    summary = {}
    for assign in ("nn", "greedy"):
        recs = [r for name, a, out in res if a == assign for r in out]
        groups = {}
        for r in recs:
            groups.setdefault((r["st"]["n"], sum(r["st"]["onboard"])), []).append(r)
        with torch.no_grad():
            for rs in groups.values():
                _, _, cost = model(make_batch([r["st"] for r in rs]), greedy=True)
                for r, cc in zip(rs, cost.tolist()):
                    r["attn"] = cc * r["st"]["n"]
        ex = [r for r in recs if r["opt"] is not None]
        ins = np.array([r["ins"] for r in ex])
        opt = np.array([r["opt"] for r in ex])
        att = np.array([r["attn"] for r in ex])
        allins = np.array([r["ins"] for r in recs])
        allatt = np.array([r["attn"] for r in recs])
        ns = np.array([r["st"]["n"] for r in recs])
        s = {
            "states": len(recs), "n_counts": {int(k): int(v) for k, v in zip(*np.unique(ns, return_counts=True))},
            "exact_states": len(ex),
            "insertion_optimal_pct": float(100 * np.mean(ins <= opt + 1e-6)),
            "attention_optimal_pct": float(100 * np.mean(att <= opt + 1e-6)),
            "insertion_gap_to_opt_pct": float(100 * (ins.sum() / opt.sum() - 1)),
            "attention_gap_to_opt_pct": float(100 * (att.sum() / opt.sum() - 1)),
            "attention_vs_insertion_pct": float(100 * (allatt.sum() / allins.sum() - 1)),
            "attention_better_pct": float(100 * np.mean(allatt < allins - 1e-6)),
            "attention_worse_pct": float(100 * np.mean(allatt > allins + 1e-6)),
            "total_room_cost": float((ins - opt).sum()),
        }
        by_n = {}
        for k in sorted(set(ns.tolist())):
            e = [r for r in ex if r["st"]["n"] == k]
            if e:
                i_ = np.array([r["ins"] for r in e])
                o_ = np.array([r["opt"] for r in e])
                a_ = np.array([r["attn"] for r in e])
                by_n[int(k)] = {"states": len(e), "ins_opt_pct": float(100 * np.mean(i_ <= o_ + 1e-6)),
                                "ins_gap": float(100 * (i_.sum() / o_.sum() - 1)),
                                "attn_gap": float(100 * (a_.sum() / o_.sum() - 1))}
        s["by_n"] = by_n
        summary[assign] = s
        print(assign, json.dumps(s, indent=1))
    with open(paths.result("results_router_headroom.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
