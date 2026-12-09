"""Figures for the three-method comparison.

  figures/methods_chunks_quality_time.png  chunk benchmark, all methods (results_methods_chunks.json)
  figures/methods_full_instances.png       full instances, gap vs greedy per method (summary_full_final.json)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mdrp import paths


if os.path.exists(paths.result("results_methods_chunks.json")):
    R = json.load(open(paths.result("results_methods_chunks.json")))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, n in zip(axes, ("5", "10", "20")):
        rows = R[n]
        for label, color in (("ALNS", "#d62728"), ("RH solver (PCA + GLS)", "#2ca02c")):
            pts = sorted((v["ms_per_chunk"], v["gap_vs_insertion_pct"], v["ci95"]) for k, v in rows.items()
                         if k.startswith(label + " ("))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=color,
                    label=f"{'ALNS' if label == 'ALNS' else 'rolling-horizon solver'} (10 ms .. 1 s)", zorder=3)
            for ms, g, ci in pts:
                ax.plot([ms, ms], ci, color=color, lw=1, alpha=0.5)
        for k, c, m, filled in (("insertion", "#424242", "D", True),
                                ("attention, original (greedy)", "#9ecae1", "o", True),
                                ("attention, original (best of 32)", "#9ecae1", "^", False),
                                ("attention, retrained (greedy)", "#1f77b4", "o", True),
                                ("attention, retrained (best of 32)", "#1f77b4", "^", False)):
            v = rows[k]
            ax.errorbar(v["ms_per_chunk"], v["gap_vs_insertion_pct"],
                        yerr=[[v["gap_vs_insertion_pct"] - v["ci95"][0]], [v["ci95"][1] - v["gap_vs_insertion_pct"]]],
                        fmt=m, color=c, mfc=c if filled else "white", ms=7, capsize=2, label=k)
        if "exact optimum" in rows:
            go = 100 * (rows["exact optimum"]["cost_per_order"] / rows["insertion"]["cost_per_order"] - 1)
            ax.axhline(go, ls=":", color="black", lw=1.2, label="exact optimum")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xscale("log")
        ax.set_title(f"{n} orders per courier")
        ax.set_xlabel("ms per chunk (log scale)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cost vs cheapest insertion (%)\n(lower is better, bars = 95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.text(0.01, 0.01, "nearest neighbor (+11% to +32%) is off the scale", ha="left", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(paths.figure("methods_chunks_quality_time.png"), dpi=150)
    print("saved figures/methods_chunks_quality_time.png")

if os.path.exists(paths.result("summary_full_final.json")):
    S = json.load(open(paths.result("summary_full_final.json")))
    names_file = os.path.join(paths.CONFIGS, "method_names.json")
    names = json.load(open(names_file)) if os.path.exists(names_file) else {}
    rows = [(names.get(m, m), v) for m, v in S["summary"].items() if m != "greedy" and m in names]
    rows.sort(key=lambda r: r[1]["mean_gap_pct"])
    fig, (ax, az) = plt.subplots(1, 2, figsize=(13, 0.5 * len(rows) + 1.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    zoom = (-10.5, 6.0)
    for i, (name, v) in enumerate(rows):
        lo, hi = v["ci95"]
        g = v["mean_gap_pct"]
        color = "#d62728" if "ALNS" in name else "#2ca02c" if "olling" in name else "#1f77b4" if "ttention" in name else "#9e9e9e"
        label = f"{g:+.2f}%  ({v['wins']}/{v['n']} wins)"
        ax.barh(i, g, color=color, alpha=0.8)
        ax.plot([lo, hi], [i, i], color="black", lw=1)
        ax.text(max(hi, 0) + 1.5, i, label, va="center", fontsize=8)
        if zoom[0] < lo and hi < zoom[1]:
            az.barh(i, g, color=color, alpha=0.8)
            az.plot([lo, hi], [i, i], color="black", lw=1)
            az.text(max(hi, 0) + 0.2, i, label, va="center", fontsize=8)
        else:
            az.text(zoom[1] - 0.2, i, "off this scale", va="center", ha="right", fontsize=7, color="#888")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(min(r[1]["ci95"][0] for r in rows) - 3, max(r[1]["ci95"][1] for r in rows) + 32)
    az.set_xlim(*zoom)
    for a in (ax, az):
        a.axvline(0, color="black", lw=0.8)
        a.grid(axis="x", alpha=0.3)
    ax.set_xlabel("cost per order vs greedy insertion (%), lower is better")
    az.set_xlabel("zoom on the methods near greedy (%)")
    fig.suptitle("Full instances: 10 held-out Grubhub instances, official evaluator "
                 "(lines = 95% CI over instances; wins = instances better than greedy)", fontsize=10)
    fig.tight_layout()
    fig.savefig(paths.figure("methods_full_instances.png"), dpi=150)
    print("saved figures/methods_full_instances.png")
