"""Aggregate logged scores without running inference or querying a proposer."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np


METRICS = ("mAP50_95", "mAP50", "F1_op", "AP_small", "AP_medium", "AP_large")
CHECKPOINTS = (1, 5, 10, 15)


def load_traces(run, manifest):
    traces = {}
    for group in manifest["groups"]:
        for seed in manifest["seeds"]:
            path = run / group / f"seed{seed}"
            trace = [json.loads(file.read_bytes()) for file in path.glob("iter*.json")]
            if not trace:  # Single-seed ablations may omit the other seeds.
                continue
            trace.sort(key=lambda row: row["iteration"])
            if ([row["iteration"] for row in trace] != list(range(len(trace)))
                    or len(trace) > manifest["rounds"] + 1):
                raise ValueError(f"Missing or invalid iteration at {path}")
            traces[group, seed] = trace
    if not traces:
        raise ValueError(f"No iteration logs in {run}")
    return traces


def ap(entry):
    return entry["current"]["metrics"]["mAP50_95"]


def summarize(group, seed, trace, test, budget):
    """Costs include initialization. Early stopping carries the last retained score."""
    row = {"group": group, "seed": seed, "rounds": len(trace) - 1,
           "accepted": sum(r["accepted"] for r in trace),
           "logical": sum(r["cost"]["logical"] for r in trace),
           "actual": sum(r["cost"]["actual"] for r in trace),
           "api_calls": sum(r["api_calls"] for r in trace)}
    for split, result in (("dev", trace[-1]["current"]), ("test", test)):
        for metric in METRICS:
            row[f"{split}_{metric}"] = result["metrics"][metric] if result else None
    for t in CHECKPOINTS:
        row[f"dev_at_{t}"] = ap(trace[min(t, len(trace) - 1)]) if t <= budget else None
    return row


def aggregate(rows):
    stats = {"n": len(rows), "n_test": sum(r["test_mAP50_95"] is not None for r in rows),
             "mean": {}, "std": {}}
    for field in rows[0]:
        if field in ("group", "seed"):
            continue
        values = [r[field] for r in rows if r[field] is not None]
        stats["mean"][field] = mean(values) if values else None
        stats["std"][field] = stdev(values) if len(values) > 1 else None
    return stats


def signed_rank(traces, control):
    """Two-sided exact Wilcoxon signed-rank test on paired final dev AP."""
    seeds = sorted(s for g, s in traces if g == "full" and (control, s) in traces)
    if not seeds:
        return None
    # Remove numerical noise from subtraction before finding ties and zero pairs.
    diffs = [round(ap(traces["full", s][-1]) - ap(traces[control, s][-1]), 12)
             for s in seeds]
    nonzero = [x for x in diffs if x]
    values = [abs(x) for x in nonzero]
    # Twice the midrank is integral. Count all sign assignments by rank sum.
    ranks = [1 + sum(y < x for y in values) + sum(y <= x for y in values) for x in values]
    counts = Counter({0: 1})
    for rank in ranks:
        counts += Counter({s + rank: n for s, n in counts.items()})
    positive = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    total = sum(ranks)
    observed = min(positive, total - positive)
    extreme = sum(n for s, n in counts.items() if min(s, total - s) <= observed)
    return {"seeds": seeds, "differences": diffs, "n_nonzero": len(nonzero),
            "statistic": observed / 2, "p_two_sided": extreme / 2**len(nonzero)}


def write_tables(out, summary, datasets):
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["row", "n", "n_test", *summary["runs"][0]])
        writer.writeheader()
        for row in summary["runs"]:
            writer.writerow({"row": "seed", **row})
        for group, stats in summary["groups"].items():
            for kind in ("mean", "std"):
                writer.writerow({"row": kind, "group": group, "n": stats["n"],
                                 "n_test": stats["n_test"], **stats[kind]})

    with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "dev_frozen", "dev_full", "dev_delta",
                         "test_frozen", "test_full", "test_delta"])
        scores = [d["per_class_ap"] if d else {} for d in datasets]
        for name in sorted(set().union(*scores)):
            row = [name]
            for before, after in (scores[:2], scores[2:]):
                a, b = before.get(name), after.get(name)
                row.extend([a, b, b - a if a is not None and b is not None else None])
            writer.writerow(row)


def plot_curves(path, traces, budget, example):
    # Permit headless runs in environments with a read-only home directory.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11.8, 4.25), layout="constrained")
    left, right = fig.subplots(1, 2)
    blue, teal, orange, ink = "#2456A6", "#008272", "#C65A16", "#23324A"
    styles = {"full": ("Full", blue, "o"), "no_feedback": ("No feedback", orange, "s"),
              "random": ("Random", teal, "^")}
    if not any(g in styles for g, _ in traces):
        styles[example[0]] = (example[0], blue, "o")
    xs = np.arange(budget + 1)
    for group, (label, color, marker) in styles.items():
        scores = [[ap(trace[min(i, len(trace) - 1)]) for i in xs]
                  for (g, _), trace in traces.items() if g == group]
        if scores:
            left.plot(xs, 100 * np.mean(scores, axis=0), color=color, marker=marker,
                      ms=4, lw=1.9, label=f"{label} (n={len(scores)})")
    trace = traces[example]
    left.axhline(100 * ap(trace[0]), lw=1, color="#8994A4", ls=":", label="Frozen")
    right.step(range(len(trace)), [100 * ap(r) for r in trace], where="post",
               color=blue, lw=1.8, label="Retained")
    for accepted, marker, color in ((True, "o", teal), (False, "x", orange)):
        points = [(r["iteration"], 100 * r["candidate"]["metrics"]["mAP50_95"])
                  for r in trace[1:] if r["candidate"] and r["accepted"] == accepted]
        if points:
            right.scatter(*zip(*points), s=35, marker=marker, color=color,
                          zorder=3, label="Accepted" if accepted else "Rejected")
    group, seed = example
    label = group.replace("_", " ").capitalize()
    left.set_title("A    Mean retained score", loc="left", fontweight="bold", color=ink)
    right.set_title(f"B    {label} proposals, seed {seed}", loc="left", fontweight="bold", color=ink)
    for ax in (left, right):
        ax.set_xlabel("Iteration", color=ink)
        ax.set_ylabel("Dev mAP 50–95 (points)", color=ink)
        ax.set_xlim(-.35, budget + .35)
        ax.set_xticks(xs if budget <= 15 else np.unique(np.linspace(0, budget, 10, dtype=int)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=ink)
        ax.grid(axis="y", color="#DFE5EC", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4,
                  frameon=False, fontsize=8.5, columnspacing=1, handlelength=1.6)
    fig.savefig(path, dpi=200)


def analyze(run):
    manifest = json.loads((run / "manifest.json").read_bytes())
    budget = manifest["rounds"]
    traces = load_traces(run, manifest)
    test = json.loads((run / "test.json").read_bytes()) if (run / "test.json").exists() else {}
    example = ("full", 0) if ("full", 0) in traces else next(iter(traces))
    frozen = traces[example][0]
    rows = [summarize("frozen", None, [frozen], test.get("frozen"), budget)]
    for (group, seed), trace in traces.items():
        rows.append(summarize(group, seed, trace, test.get(f"{group}/seed{seed}"), budget))
    groups = {g: aggregate([r for r in rows if r["group"] == g])
              for g in dict.fromkeys(r["group"] for r in rows)}
    summary = {"runs": rows, "groups": groups,
               "wilcoxon": {f"full_vs_{g}": signed_rank(traces, g) for g in ("random", "no_feedback")}}
    out = run / "results"
    out.mkdir(exist_ok=True)
    full = traces.get(("full", 0))
    write_tables(out, summary, (frozen["current"], full[-1]["current"] if full else None,
                                test.get("frozen"), test.get("full/seed0")))
    plot_curves(out / "curves.png", traces, budget, example)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run)
    print("Wrote tables and curves to", args.run / "results")
