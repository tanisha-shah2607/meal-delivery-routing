"""Chunk benchmark with all three methods in one run: the attention model (original checkpoint and the
retrained full-instance model, 3 training seeds), ALNS, and the rolling horizon's solver (path cheapest arc
+ guided local search), against nearest neighbor and cheapest insertion.

Same protocol as eval_alns_chunks.py: the same 100 real held-out chunks per size (7 unseen seeds), the same
cost function (chunk_env.route_cost), the same machine and run, several wall-clock budgets per chunk for the
search methods, 3 run seeds (training seeds for the attention model), paired bootstrap 95% CIs over chunks
and the spread across instance seeds.

Usage: python -m scripts.eval_methods_chunks [--budgets 10 50 250 1000] [--seeds 0 1 2] [--workers 8]
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from mdrp import paths
from mdrp import chunk_env as E
from scripts.eval_alns_chunks import alns_job, gap_ci, seed_of, seed_spread, tuned_params

SIZES = (5, 10, 20)


def gls_job(a):
    """Rolling-horizon solver on one chunk: path cheapest arc, then guided local search for the rest of the budget."""
    n, idx, budget_ms, seed = a
    from mdrp import alns as A
    from mdrp.rolling_horizon import GLS, path_cheapest_arc
    ch = E.load_chunks(n)[idx]
    t0 = time.perf_counter()
    prob = A.chunk_model(ch)
    sol = path_cheapest_arc(prob)
    g = GLS(seed=seed)
    rem = max(0.0, budget_ms / 1000.0 - (time.perf_counter() - t0))
    best = g.run(prob, sol, rem)
    ms = 1000 * (time.perf_counter() - t0)
    seq = list(best.routes[0])
    assert E.valid(ch, seq)
    return n, idx, budget_ms, seed, E.route_cost(ch, seq) / n, ms, g.stats.get("local_minima", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", type=int, default=[10, 50, 250, 1000])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results_methods_chunks.json")
    args = ap.parse_args()
    args.out = paths.result(args.out)
    jobs = [(n, i, b, s) for n in SIZES for i in range(100) for b in args.budgets for s in args.seeds]
    jobs.sort(key=lambda j: -j[2])
    t0 = time.time()
    with Pool(args.workers) as pool:
        alns_res = pool.map(alns_job, jobs, chunksize=4)
        gls_res = pool.map(gls_job, jobs, chunksize=4)
    print(f"ALNS and GLS: {2 * len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)

    import torch
    from mdrp.attention_model import attn_routes, load_model
    torch.manual_seed(0)
    old = load_model("attn.pt")
    new = [load_model(f"attn_full_s{s}.pt") for s in args.seeds]
    rng = np.random.default_rng(0)
    results = {}
    for n in SIZES:
        chs = E.load_chunks(n)
        seeds = np.array([seed_of(c) for c in chs])
        costs, ms, extra = {}, {}, {}

        def run(name, fn):
            t = time.perf_counter()
            seqs = fn()
            ms[name] = 1000 * (time.perf_counter() - t) / len(chs)
            assert all(E.valid(c, s) for c, s in zip(chs, seqs))
            costs[name] = np.array([E.route_cost(c, s) / n for c, s in zip(chs, seqs)])

        run("nearest-nbr", lambda: [E.nn_route(c) for c in chs])
        run("insertion", lambda: [E.insertion_route(c) for c in chs])
        run("attention, original (greedy)", lambda: attn_routes(old, chs)[0])
        run("attention, original (best of 32)", lambda: attn_routes(old, chs, 32)[0])
        for mode, k in (("greedy", 0), ("best of 32", 32)):
            name = f"attention, retrained ({mode})"
            per, t_ms = [], []
            for m in new:
                t = time.perf_counter()
                seqs = attn_routes(m, chs, k)[0]
                t_ms.append(1000 * (time.perf_counter() - t) / len(chs))
                assert all(E.valid(c, s) for c, s in zip(chs, seqs))
                per.append([E.route_cost(c, s) / n for c, s in zip(chs, seqs)])
            per = np.array(per)
            costs[name], ms[name] = per.mean(0), float(np.mean(t_ms))
            extra[name] = {"run_seed_means": per.mean(1).tolist(), "run_seed_std": float(per.mean(1).std())}
        for label, res in (("ALNS", alns_res), ("RH solver (PCA + GLS)", gls_res)):
            for b in args.budgets:
                name = f"{label} ({b} ms)"
                per = np.zeros((len(args.seeds), len(chs)))
                t_ms, its = [], []
                for (nn, i, bb, s, c, m, it) in res:
                    if nn == n and bb == b:
                        per[args.seeds.index(s), i] = c
                        t_ms.append(m)
                        its.append(it)
                costs[name], ms[name] = per.mean(0), float(np.mean(t_ms))
                extra[name] = {"run_seed_means": per.mean(1).tolist(), "run_seed_std": float(per.mean(1).std()),
                               "mean_iters": float(np.mean(its))}
        opt = None
        if n == 5:
            t = time.perf_counter()
            opt = np.array([E.route_cost(c, E.optimal_route(c)) / n for c in chs])
            ms["exact optimum"] = 1000 * (time.perf_counter() - t) / len(chs)
        ref = costs["insertion"]
        print(f"\nn={n}: {len(chs)} real chunks from {len(set(seeds))} held-out seeds")
        results[n] = {}
        for name, c in costs.items():
            g, lo, hi = gap_ci(c, ref, rng)
            sm, ss = seed_spread(seeds, c, ref)
            row = {"cost_per_order": float(c.mean()), "gap_vs_insertion_pct": float(g), "ci95": [float(lo), float(hi)],
                   "seed_mean_gap": sm, "seed_std_gap": ss, "ms_per_chunk": float(ms[name]), **extra.get(name, {})}
            line = f"{name:34s} {c.mean():9.2f} {g:+7.2f}% [{lo:+5.1f},{hi:+5.1f}] seeds {sm:+6.2f} +/- {ss:4.2f}"
            if opt is not None:
                row["gap_vs_optimum_pct"] = float(100 * (c.mean() / opt.mean() - 1))
                row["at_optimum"] = int((np.abs(c - opt) < 1e-6).sum())
                line += f" | vs opt {row['gap_vs_optimum_pct']:+6.2f}% ({row['at_optimum']}/100)"
            line += f" | {ms[name]:8.1f} ms"
            if "run_seed_std" in row:
                line += f" (run-seed std {row['run_seed_std']:.3f})"
            print(line)
            results[n][name] = row
        if opt is not None:
            results[n]["exact optimum"] = {"cost_per_order": float(opt.mean()), "ms_per_chunk": ms["exact optimum"]}
    results["alns_params"] = tuned_params()
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
