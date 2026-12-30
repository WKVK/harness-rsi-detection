"""Offline replay of proposals, selection, rollback and COCO evaluation."""
import argparse
from math import isfinite
from pathlib import Path

from src.common import (Bench, LABELS, detector, digest, evaluation_key, file_hash, read,
                        split_ids, write)
from src.harness import V0, apply_patch, views
from src.loop import ap, history_item, plan
from src.proposer import build_request, decode


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def same_scores(recorded, actual, where):
    for key in ("metrics", "per_class_ap"):
        a, b = recorded[key], actual[key]
        require(a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-6 for k in a),
                f"{where} {key} differs on replay")
    for key in ("examples", "fn", "fp"):
        require(recorded[key] == actual[key], f"{where} {key} differs on replay")


def check_signature(sig, ids):
    require(all(i in ids for example in sig["examples"].values() for i in example),
            "Non-dev image ID in diagnosis")
    require(all(0 <= x <= 1 for x in sig["metrics"].values()), "Metric out of range")


def check_trace(path, group, seed, cfg, dev_ids, bench=None, all_candidates=False, recorded=None):
    files = sorted(path.glob("iter*.json"), key=lambda p: int(p.stem[4:]))
    require(1 <= len(files) <= cfg["rounds"] + 1, f"{path} missing or over budget")
    h, history, previous, streak = V0, [], None, 0
    temperature = 0 if seed == 0 else .7
    patience = cfg["patience"]
    for step, file in enumerate(files):
        row = read(file)
        label = str(file)
        require((row["iteration"], row["group"], row["seed"], row["temperature"])
                == (step, group, seed, temperature), label + " bad provenance")
        require(row["harness_before"] == digest(h), label + " broken chain")
        require(row["api_calls"] == int(step > 0 and group != "random"), label + " call count")
        require(not patience or streak < patience, label + " after early stop")
        if step == 0:
            current = row["current"]
            candidate = h
            require(row["candidate"] is None and row["accepted"] is False
                    and row["delta"] == 0 and "request" not in row, label + " invalid v0")
            if bench:
                same_scores(current, bench.score(h)[0], label)
        else:
            # Regenerate the exact prompt and action set from the preceding dev state.
            request = build_request(group, h, current, history, seed, step)
            require(row["request"] == request, label + " unrecognized proposer input")
            if group != "random":
                response = row["response"]
                require(response["model"] == cfg["proposer"]
                        and all(isfinite(x) for x in response["logits"].values()),
                        label + " invalid LM response")
            key, edit = decode(group, request, row["response"], temperature, seed, step)
            require(row["choice"] == key and row["ops"] == edit["ops"]
                    and row["edit"] == edit["edit"], label + " invalid proposal")
            candidate = apply_patch(h, row["ops"])
            score = row["candidate"]
            check_signature(score, dev_ids)
            delta = ap(score) - ap(current)
            require(abs(delta - row["delta"]) < 1e-12 and row["accepted"] is (delta > 0),
                    label + " incorrect decision")
            if bench and (row["accepted"] or all_candidates):
                same_scores(score, bench.score(candidate)[0], label)
            if delta > 0:
                previous = h, current
                h, current, streak = candidate, score, 0
            else:
                streak += 1
            history.append(history_item(row))
        check_signature(current, dev_ids)
        cost = row["cost"]
        if recorded is not None:
            # The same effective inputs must give identical outputs across all groups.
            cache_key = evaluation_key(candidate)
            scored = row["candidate"] if step else current
            require(cost["cache_hit"] == (cache_key in recorded), label + " cache provenance")
            require(recorded.setdefault(cache_key, scored) == scored, label + " inconsistent score")
        require(cost["logical"] == len(views(candidate)) * len(dev_ids)
                and 0 <= cost["actual"] <= cost["logical"], label + " incorrect cost")
        snapshot = read(path / "snapshots" / f"harness_{step:02}.json")
        require(row["current"] == current and row["harness_after"] == digest(h)
                and snapshot == h, label + " wrong retained state")
    require(len(files) == cfg["rounds"] + 1 or (patience and streak == patience)
            or not build_request(group, h, current, history, seed, len(files))["options"],
            f"{path} truncated")
    audit = {"rounds": len(history), "accepted": sum(a["accepted"] for a in history),
             "final_dev": ap(current), "rollback": None}
    if previous:
        parent, score = previous
        require(ap(score) < ap(current), "Undo did not decrease mAP")
        # Reconstruct the predecessor and re-evaluate it independently of the final score.
        if bench:
            same_scores(score, bench.score(parent, refresh=True)[0], f"{path} rollback")
        audit["rollback"] = {"version": parent["version"], "dev": ap(score)}
    return h, audit


def audit_dev(run, bench=None, all_candidates=False):
    cfg, seal = read(run / "manifest.json"), read(run / "sealed.json")
    ids = split_ids(run / "split.json")
    require(cfg["split_sha256"] == digest(ids) and cfg["initial_sha256"] == digest(V0)
            and seal["manifest_sha256"] == digest(cfg), "split, v0 or manifest mismatch")
    if bench:
        require(cfg["dev_images_sha256"] == bench.images_sha256
                and cfg["weight_sha256"] == bench.det.weight_sha256
                and cfg["annotations_sha256"] == file_hash(LABELS), "input files differ")
    states, traces, recorded = {"frozen": V0}, {}, {}
    for group, seed in plan(cfg["groups"], cfg["seeds"]):
        key = f"{group}/seed{seed}"
        states[key], traces[key] = check_trace(run / key, group, seed, cfg, set(ids["dev"]),
                                               bench, all_candidates, recorded)
        print(key, traces[key], flush=True)
    require(states == seal["configs"], "Sealed configs do not match dev decisions")
    return states, traces


def verify(run, mode):
    ids = split_ids(run / "split.json")
    dev = None if mode == "logs" else Bench(detector(), ids["dev"])
    states, traces = audit_dev(run, dev, mode == "all")
    out = {"mode": mode, "runs": traces, "dev_distinct": len(dev.cache) if dev else None}
    results = read(run / "test.json")
    seal = read(run / "sealed.json")
    receipt = read(run / "receipt.json")
    require(results.keys() == states.keys() and receipt["seal_sha256"] == digest(seal)
            and receipt["test_sha256"] == digest(results), "Unbound test results")
    if dev:
        test = Bench(dev.det, ids["test"])
        require(receipt["test_images_sha256"] == test.images_sha256, "Test images differ")
        for name, h in states.items():
            same_scores(results[name], test.score(h)[0], name + " test")
        out["test_distinct"] = len(test.cache)
    for name in states:
        check_signature(results[name], set(ids["test"]))
    out.update(status="PASS", seal_sha256=digest(seal), test_sha256=digest(results))
    write(run / "results" / f"verification_{mode}.json", out)
    print("PASS", mode, len(traces), "traces", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/main"))
    p.add_argument("--mode", choices=("logs", "accepted", "all"), default="accepted")
    args = p.parse_args()
    verify(args.run, args.mode)
