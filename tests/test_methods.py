"""Checks for the attention full-instance pipeline and the rolling-horizon solver.

  1. online_attention with nearest courier + append reproduces the nearest-neighbor baseline byte for byte,
     and greedy + insertion reproduces the greedy baseline, so the pipeline adds nothing but the router.
  2. The attention model's own cost equals the shared cost function on real courier states with on-board
     orders, and its routes are valid (pickup before delivery, on-board orders delivered only).
  3. The original attention checkpoint (attn.pt) still gives its published chunk results.
  4. Guided local search: the penalized insertion evaluation equals brute force; path cheapest arc and GLS
     return valid, feasible solutions and GLS never returns a worse solution than it started from.
  5. Rolling horizon and the attention pipeline pass the official evaluator (FEASIBLE) on a full instance.

Usage: python -m tests.test_methods
"""
import filecmp
import math
import os
import random
import tempfile

import numpy as np

from mdrp import paths
from mdrp import alns as A
from mdrp import baselines as B
from mdrp import chunk_env
from mdrp import online_attention as OA
from mdrp.rolling_horizon import GLS, RollingHorizon, path_cheapest_arc

INST = os.path.join(paths.INSTANCES, "0o50t100s2p100")     # calibration seed 0, small
FILES = ("solution_info_assignments.txt", "solution_info_couriers.txt", "solution_info_orders.txt")


def test_pipeline_matches_baselines():
    tmp = tempfile.mkdtemp()
    for assign, router, base in (("nn", "append", "nn"), ("greedy", "insertion", "greedy")):
        ctx, routes, _ = B.run(INST, base)
        B.write_solution(ctx, routes, os.path.join(tmp, base))
        ctx2, routes2, _, _ = OA.run(INST, assign, router)
        B.write_solution(ctx2, routes2, os.path.join(tmp, base + "_new"))
        for f in FILES:
            assert filecmp.cmp(os.path.join(tmp, base, f), os.path.join(tmp, base + "_new", f), shallow=False), \
                f"{assign}+{router} differs from the {base} baseline in {f}"
    print("ok  pipeline: nn+append == nn baseline, greedy+insertion == greedy baseline (byte for byte)")


def _state_model(st):
    n, o = st["n"], st["orders"]
    sx = [a["rx"] for a in o] + [a["cx"] for a in o]
    sy = [a["ry"] for a in o] + [a["cy"] for a in o]
    tw = [a["ready"] for a in o] + [a["placement"] for a in o]
    return A.Model(sx, sy, [0] * n + [1] * n, tw, st["speed"], st["ps"], st["ds"], st["target"])


def test_model_cost_on_states(ckpt):
    import torch
    from mdrp.attention_model import make_batch
    from mdrp.attention_model import load_model
    rec = []
    OA.run(INST, "greedy", "insertion", record=rec)
    OA.run(os.path.join(paths.INSTANCES, "1o50t100s1p125"), "nn", "insertion", record=rec)
    m = load_model(ckpt)
    groups = {}
    for s in rec:
        groups.setdefault((s["n"], sum(s["onboard"])), []).append(s)
    worst = 0.0
    with torch.no_grad():
        for sts in groups.values():
            seq, _, cost = m(make_batch(sts), greedy=True)
            for st, sq, c in zip(sts, seq.tolist(), cost.tolist()):
                n = st["n"]
                assert len(sq) == 2 * n - sum(st["onboard"]) and len(set(sq)) == len(sq)
                for i in range(n):
                    if st["onboard"][i]:
                        assert i not in sq
                    else:
                        assert sq.index(i) < sq.index(i + n)
                true = A.simulate(_state_model(st), (st["courier"][0], st["courier"][1], 0.0, math.inf), sq)[0]
                worst = max(worst, abs(true - c * n))
    assert worst < 1e-6, worst
    print(f"ok  model cost == shared cost on {len(rec)} real courier states ({ckpt}), max diff {worst:.1e}")


def test_original_checkpoint():
    from mdrp.attention_model import attn_routes, load_model
    m = load_model("attn.pt")
    chs = chunk_env.load_chunks(5)
    seqs, _ = attn_routes(m, chs)
    c = np.mean([chunk_env.route_cost(ch, s) / 5 for ch, s in zip(chs, seqs)])
    assert abs(c - 101.6172) < 1e-3, c
    print(f"ok  original attn.pt unchanged on the n=5 chunks ({c:.4f} per order, as published)")


def _random_problem(rng, n_req=8, K=3):
    sx, sy, kind, tw = [], [], [], []
    for r in range(n_req):
        sx += [rng.uniform(0, 4000), rng.uniform(0, 4000)]
        sy += [rng.uniform(0, 4000), rng.uniform(0, 4000)]
        kind += [0, 1]
        place = rng.randint(-20, 0)
        tw += [place + rng.randint(5, 25), place]
    M = A.Model(sx, sy, kind, tw, 320.0, 4, 4, 40)
    starts = [(rng.uniform(0, 4000), rng.uniform(0, 4000), 0.0, rng.choice([math.inf, 60.0])) for _ in range(K)]
    req_p = {r: 2 * r for r in range(n_req)}
    req_d = {r: 2 * r + 1 for r in range(n_req)}
    for r in range(2):                                  # two orders already on board of courier 0
        req_p[r] = -1
    cand = {r: ([0] if req_p[r] < 0 else list(range(K))) for r in range(n_req)}
    return A.Problem(M, starts, req_p, req_d, cand)


def _check_solution(prob, sol):
    seen = set()
    for k, st in enumerate(sol.routes):
        assert prob.ev(k, st).ok or not st, "infeasible route"
        pos = {s: i for i, s in enumerate(st)}
        for r in prob.req_d:
            p, d = prob.req_p[r], prob.req_d[r]
            if d in pos:
                seen.add(r)
                assert sol.where[r] == k
                if p >= 0:
                    assert p in pos and pos[p] < pos[d]
                else:
                    assert k in prob.cand[r]
    assert seen | set(sol.unassigned) == set(prob.req_d) and not (seen & set(sol.unassigned))


def test_gls(trials=60):
    rng = random.Random(0)
    for t in range(trials):
        prob = _random_problem(rng)
        sol = path_cheapest_arc(prob)
        _check_solution(prob, sol)
        g = GLS(seed=t)
        g.lam = rng.uniform(0.5, 5.0)
        g.pen, g.mcache = {}, {}
        nodes = [s for st in sol.routes for s in st] + [-(k + 1) for k in range(len(prob.starts))]
        for _ in range(12):                              # random penalties on arcs, including ones in use
            g.pen[(rng.choice(nodes), rng.choice(nodes))] = rng.randint(1, 3)
        for k, st in enumerate(sol.routes):
            for i in range(len(st)):
                if rng.random() < 0.4:
                    g.pen[((-(k + 1)) if i == 0 else st[i - 1], st[i])] = rng.randint(1, 3)
        for r in prob.req_d:
            k0 = sol.where.get(r)
            if k0 is None:
                continue
            p, d = prob.req_p[r], prob.req_d[r]
            rest = tuple(s for s in sol.routes[k0] if s != p and s != d)
            for k in prob.cand[r]:
                base = rest if k == k0 else sol.routes[k]
                c, i, j = g._best_insert(prob, r, k, base)
                base_aug = g._aug(prob, k, base)
                brute = math.inf
                L = len(base)
                for a in range(L + 1):
                    for b in range(a, L + 1):
                        if p < 0:
                            if a > 0:
                                break
                            new = base[:b] + (d,) + base[b:]
                        else:
                            new = base[:a] + (p,) + base[a:b] + (d,) + base[b:]
                        cost, ok = A.simulate(prob.M, prob.starts[k], new)
                        if ok:
                            brute = min(brute, cost + g.lam * g._psum(k, new) - base_aug)
                assert (c == math.inf and brute == math.inf) or abs(c - brute) < 1e-6, (t, r, k, c, brute)
        f0 = sol.objective()
        best = GLS(seed=t).run(prob, sol.copy(), time_limit=0.2)
        _check_solution(prob, best)
        assert best.objective() <= f0 + 1e-9
    print(f"ok  GLS penalized insertion == brute force; PCA and GLS valid; GLS never worse ({trials} problems)")


def test_full_feasible():
    from mdrp.full_eval import official_check, metrics
    tmp = tempfile.mkdtemp()
    sim = RollingHorizon(INST, time_limit=0.3, interval=5, lookahead=15, seed=0).run()
    sim.write_solution(os.path.join(tmp, "rh"))
    ok, _ = official_check(INST, os.path.join(tmp, "rh"))
    m = metrics(INST, os.path.join(tmp, "rh"))
    assert ok, "rolling horizon solution rejected by the official evaluator"
    print(f"ok  rolling horizon FEASIBLE by the official evaluator ({m['delivered']}/{m['orders']} delivered)")
    if os.path.exists(paths.model("attn_full_s0.pt")):
        model = OA.AttentionRouter("attn_full_s0.pt")
        ctx, routes, _, info = OA.run(INST, "nn", "attention", model)
        B.write_solution(ctx, routes, os.path.join(tmp, "attn"))
        ok, _ = official_check(INST, os.path.join(tmp, "attn"))
        assert ok, "attention pipeline solution rejected by the official evaluator"
        print(f"ok  attention pipeline FEASIBLE by the official evaluator "
              f"({info['model_calls']} model calls, {info['fallbacks']} fallbacks)")


if __name__ == "__main__":
    test_pipeline_matches_baselines()
    test_original_checkpoint()
    test_model_cost_on_states("attn.pt")
    if os.path.exists(paths.model("attn_full_s0.pt")):
        test_model_cost_on_states("attn_full_s0.pt")
    test_gls()
    test_full_feasible()
    print("all checks passed")
