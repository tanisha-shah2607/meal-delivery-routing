"""The attention model on full Grubhub MDRP instances, as the proposal describes it.

The model only orders the stops of one courier. To make it a complete solver it is paired with an
assignment rule, exactly like the shared baselines in baselines.py (same order stream, same schedule rules,
same frozen-stop rule, same solution writer):

  assign = "nn"      nearest available courier (the proposal's rule; the same rule as the nearest-neighbor
                     baseline): whoever reaches the restaurant first after finishing its current route
  assign = "greedy"  the greedy baseline's choice: the courier with the cheapest insertion

  router = "append"     the new order goes to the end of the route (nn + append == the nearest-neighbor baseline)
  router = "insertion"  cheapest insertion into the chosen courier's route (greedy + insertion == greedy baseline)
  router = "attention"  the model re-orders every not-yet-started stop of the chosen courier, new order included

Stops whose departure is before the current time are frozen (the courier is already on its way). Orders
picked up but not yet delivered are given to the model as on-board orders (delivery only). If the model's
route breaks a courier's shift, the assignment rule's own route is kept instead (counted as a fallback).

Usage: python -m mdrp.online_attention <instance_dir> <out_dir> [--assign nn] [--router attention] [--ckpt attn_full_s0.pt]
"""
import argparse
import json
import os
import time

import torch

from mdrp import baselines as B
from mdrp.mdrp_data import Instance


class AttentionRouter:
    """Wraps the trained model: one courier state in, an ordered stop list out."""

    def __init__(self, ckpt, samples=0, seed=0):
        from mdrp.attention_model import load_model
        torch.set_num_threads(1)
        self.model = load_model(ckpt)
        self.samples = samples
        self.gen = torch.Generator().manual_seed(seed)

    def route(self, state, orders):
        """state: chunk dict (see courier_state); orders: order ids in the chunk's order. Returns stops."""
        from mdrp.attention_model import make_batch
        n = state["n"]
        with torch.no_grad():
            if self.samples:
                b = make_batch([state] * self.samples)
                torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=self.gen)))
                seq, _, cost = self.model(b)
                seq = seq[int(torch.argmin(cost))].tolist()
            else:
                seq = self.model(make_batch([state]), greedy=True)[0][0].tolist()
        return [("P", orders[s]) if s < n else ("D", orders[s - n]) for s in seq]


def frozen_split(ctx, c, stops, sched, t):
    """Number of frozen stops and the courier's (node, free time) after them, as in baselines.greedy_choose."""
    nf = 0
    while nf < len(sched) and sched[nf][0] < t:
        nf += 1
    loc, free = (c, ctx.on[c]) if nf == 0 else (sched[nf - 1][3], sched[nf - 1][2])
    return nf, loc, free


def courier_state(ctx, inst, c, suffix, loc, free, t):
    """The chosen courier's open work as a chunk for the model. Times are relative to when the courier can
    start (max(free, t)), the same convention as the training chunks (the decoder starts at time 0)."""
    tau = max(free, t)
    to_pick = {o for k, o in suffix if k == "P"}           # everything else in the suffix is already on board
    orders = [o for k, o in suffix if k == "D"]
    rows, onboard = [], []
    for o in orders:
        rx, ry = inst.loc[ctx.rest[o]]
        cx, cy = inst.loc[o]
        rows.append({"rx": rx, "ry": ry, "cx": cx, "cy": cy,
                     "placement": ctx.placement[o] - tau, "ready": ctx.ready[o] - tau})
        onboard.append(0 if o in to_pick else 1)
    # on-board orders first keeps the stop layout identical for every state with the same counts
    idx = sorted(range(len(orders)), key=lambda i: -onboard[i])
    orders = [orders[i] for i in idx]
    x, y = inst.loc[loc]
    st = {"n": len(orders), "speed": float(inst.speed), "ps": ctx.ps, "ds": ctx.ds, "target": float(ctx.target),
          "courier": [x, y], "orders": [rows[i] for i in idx], "onboard": [onboard[i] for i in idx]}
    return st, orders


def run(instance_dir, assign="nn", router="attention", model=None, record=None):
    """Online simulation over the order stream. Returns (ctx, routes, unserved, info). `record`, if a list,
    receives every courier state the router sees (used to build training data on calibration seeds)."""
    inst = Instance(instance_dir)
    ctx = B.Ctx(inst)
    routes = {c: [] for c in inst.couriers.index}
    scheds = {c: [] for c in routes}
    state = {c: (c, ctx.on[c]) for c in routes}
    unserved = []
    fallbacks = calls = 0
    t_model = 0.0
    order_list = sorted(inst.orders.index, key=lambda o: (ctx.placement[o], int(o[1:])))
    for o in order_list:
        t = ctx.placement[o]
        choice = B.nn_choose(ctx, routes, state, o, t) if assign == "nn" \
            else B.greedy_choose(ctx, routes, scheds, o, t)
        if choice is None:
            unserved.append(o)
            continue
        c, new_stops = choice
        if router == "insertion" and assign == "nn":
            ins = B.greedy_choose(ctx, {c: routes[c]}, {c: scheds[c]}, o, t)
            if ins is not None:
                new_stops = ins[1]
        if router == "attention" or record is not None:
            nf, loc, free = frozen_split(ctx, c, routes[c], scheds[c], t)
            suffix = routes[c][nf:] + [("P", o), ("D", o)]
            st, orders = courier_state(ctx, inst, c, suffix, loc, free, t)
            if record is not None and st["n"] > 1:
                record.append(st)
            # one order and nothing else open leaves a single possible route (pickup, delivery): no decision
            if router == "attention" and st["n"] > 1:
                t0 = time.perf_counter()
                seq = model.route(st, orders)
                t_model += time.perf_counter() - t0
                calls += 1
                cand = routes[c][:nf] + seq
                if ctx.cost_ok(c, seq, loc, free)[1]:
                    new_stops = cand
                else:
                    fallbacks += 1
        routes[c] = new_stops
        scheds[c] = ctx.schedule(c, new_stops)
        state[c] = (scheds[c][-1][3], scheds[c][-1][2])
    return ctx, routes, unserved, {"model_calls": calls, "fallbacks": fallbacks, "model_secs": t_model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--assign", choices=["nn", "greedy"], default="nn")
    ap.add_argument("--router", choices=["append", "insertion", "attention"], default="attention")
    ap.add_argument("--ckpt", default="attn_full_s0.pt")
    ap.add_argument("--samples", type=int, default=0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    model = AttentionRouter(args.ckpt, args.samples) if args.router == "attention" else None
    ctx, routes, unserved, info = run(args.instance_dir, args.assign, args.router, model)
    info["runtime_s"] = time.perf_counter() - t0
    B.write_solution(ctx, routes, args.out_dir)
    with open(os.path.join(args.out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info), "unserved", len(unserved))


if __name__ == "__main__":
    main()
