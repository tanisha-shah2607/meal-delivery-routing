"""Training and validation data for the full-instance attention router: the courier states the router really
faces. They are recorded while the online simulation runs on the CALIBRATION seeds only (seeds 0-2, the
same instances that calibrate the synthetic chunk generator); test seeds are never touched.

Two assignment rules are simulated (nearest available courier and cheapest insertion, both routing by
cheapest insertion) so the states cover both pipelines the model is used in. A state is one courier's open
work at the moment it receives a new order: its position, the time it can start, orders already on board
(delivery only) and orders still to pick up. States with a single possible route are skipped.

Output: data/chunks/states_train.json and data/chunks/states_val.json (one calibration instance per seed held out).
"""
import json
import os
from multiprocessing import Pool

import numpy as np

from mdrp import online_attention as OA
from mdrp.mdrp_chunks import ROOT, OUT, CAL_SEEDS, select_instances


def collect(args):
    name, assign = args
    rec = []
    OA.run(os.path.join(ROOT, name), assign, "insertion", record=rec)
    for s in rec:
        s["instance"] = name
    return name, assign, rec


def main():
    cal = [n for s, n in select_instances() if s in CAL_SEEDS]
    val_names = {cal[i] for i in (2, 5, 8)}         # one instance per calibration seed, held out for validation
    jobs = [(n, a) for n in cal for a in ("nn", "greedy")]
    train, val = [], []
    with Pool(6) as pool:
        for name, assign, rec in pool.imap_unordered(collect, jobs):
            (val if name in val_names else train).extend(rec)
            ns = np.array([s["n"] for s in rec])
            print(f"{name:18s} {assign:6s} states {len(rec):6d} | n mean {ns.mean():.2f} max {ns.max()}", flush=True)
    for nm, data in (("train", train), ("val", val)):
        ns = np.array([s["n"] for s in data])
        ob = np.array([sum(s["onboard"]) for s in data])
        print(f"{nm}: {len(data)} states | n counts {dict(zip(*np.unique(ns, return_counts=True)))} "
              f"| on-board mean {ob.mean():.2f}")
        with open(os.path.join(OUT, f"states_{nm}.json"), "w") as f:
            json.dump(data, f)


if __name__ == "__main__":
    main()
