"""Trains the attention router for both settings it is evaluated in: per-courier chunks (5/10/20 orders, the
chunk benchmark) and the courier states of the full-instance pipeline (online_attention.py), which include
orders already on board.

Same algorithm as train_attention.py (Kool et al., 2019): REINFORCE with a greedy-rollout baseline that is
replaced only when a one-sided paired t-test on a fixed validation set says the new policy is better. The
model has one extra input feature (on board). Training data, all from the calibration seeds only:
  * synthetic chunks from mdrp_chunks.SyntheticGen (n = 5, 10, 20), as in train_attention.py,
  * real courier states recorded on the calibration instances (attention_states.py),
  * synthetic courier states: generator chunks of 2-6 orders where the oldest orders are already on board.

Usage: python -m scripts.train_attention_full --seed 0 --steps 10000 --eval_every 250 --out attn_full_s0.pt (saved in models/)
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch

from mdrp import paths
from mdrp.attention_model import AttentionRouter, make_batch
from mdrp.mdrp_chunks import SyntheticGen, OUT

CHUNK_SIZES = (5, 10, 20)


def onboardify(ch, k, rng):
    """Marks the k oldest orders as already picked up: the courier stands at the last of their restaurants
    and their food was ready before now."""
    o = sorted(ch["orders"], key=lambda a: a["placement"])
    for a in o[:k]:
        a["ready"] = min(a["ready"], 0)
    if k:
        last = o[k - 1]
        ch["courier"] = [last["rx"] + float(rng.normal(0, 100)), last["ry"] + float(rng.normal(0, 100))]
    ch["orders"] = o
    ch["onboard"] = [1] * k + [0] * (len(o) - k)
    return ch


class Data:
    def __init__(self, seed):
        self.gen = SyntheticGen(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.pyrng = random.Random(seed)
        with open(os.path.join(OUT, "states_train.json")) as f:
            states = json.load(f)
        self.groups = {}
        for s in states:
            self.groups.setdefault((s["n"], sum(s["onboard"])), []).append(s)
        self.keys = sorted(self.groups)
        w = np.array([len(self.groups[k]) ** 0.5 for k in self.keys])     # favour the rarer, larger states
        self.kw = w / w.sum()

    def chunk(self, bs):
        n = self.pyrng.choice(CHUNK_SIZES)
        return [self.gen.sample(n) for _ in range(bs)]

    def real_state(self, bs):
        key = self.keys[self.rng.choice(len(self.keys), p=self.kw)]
        g = self.groups[key]
        return [g[i] for i in self.rng.integers(len(g), size=bs)]

    def syn_state(self, bs):
        n = int(self.rng.integers(2, 7))
        k = int(self.rng.integers(0, n))
        return [onboardify(self.gen.sample(n), k, self.rng) for _ in range(bs)]

    def batch(self, bs):
        u = self.pyrng.random()
        return self.chunk(bs) if u < 0.4 else self.real_state(bs) if u < 0.7 else self.syn_state(bs)


def val_sets(seed=12345):
    """Fixed validation batches: synthetic chunks, synthetic states, and held-out calibration states."""
    d = Data(seed)
    out = [[d.gen.sample(n) for _ in range(128)] for n in CHUNK_SIZES]
    for n in range(2, 7):
        for k in (0, 1):
            out.append([onboardify(d.gen.sample(n), k, d.rng) for _ in range(64)])
    with open(os.path.join(OUT, "states_val.json")) as f:
        vs = json.load(f)
    g = {}
    for s in vs:
        g.setdefault((s["n"], sum(s["onboard"])), []).append(s)
    out += list(g.values())
    return out


@torch.no_grad()
def greedy_costs(model, batches, dev):
    return torch.cat([model(b, greedy=True)[2] for b in batches])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="attn_full_s0.pt")
    args = ap.parse_args()
    args.out = paths.model(args.out)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = Data(args.seed)
    val = [make_batch(v, dev) for v in val_sets()]
    model = AttentionRouter(nfeat=8).to(dev)
    base = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    log = []
    for step in range(1, args.steps + 1):
        b = make_batch(data.batch(args.bs), dev)
        _, logp, cost = model(b)
        with torch.no_grad():
            bl = base(b, greedy=True)[2]
        loss = ((cost - bl).float() * logp).mean()       # REINFORCE with greedy-rollout baseline
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0:
            pol = greedy_costs(model, val, dev)
            old = greedy_costs(base, val, dev)
            diff = old - pol
            tstat = diff.mean() / (diff.std() / diff.numel() ** 0.5 + 1e-9)
            updated = tstat.item() > 1.645                 # one-sided paired t-test, as in Kool et al.
            if updated:
                base.load_state_dict(model.state_dict())
            torch.save({"state": {k: v.cpu() for k, v in base.state_dict().items()}, "nfeat": 8}, args.out)
            log.append({"step": step, "val_policy": pol.mean().item(), "val_baseline": old.mean().item(),
                        "updated": updated, "secs": time.time() - t0})
            print(f"step {step:5d} | val policy {pol.mean():8.3f} | baseline {old.mean():8.3f} "
                  f"{'UPDATED' if updated else 'kept   '} | {time.time() - t0:6.0f}s", flush=True)
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump(log, f)
    print("saved", args.out, "(the greedy-rollout baseline, i.e. the last policy that passed the t-test)")


if __name__ == "__main__":
    main()
