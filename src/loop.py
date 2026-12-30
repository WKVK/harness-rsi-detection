"""Dev-only search. Final evaluation is a separate command after sealing ALL groups."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .common import (Bench, DATA, LABELS, SPLIT, detector, digest, file_hash, read, split_ids,
                     versions, write)
from .harness import V0
from .proposer import GROUPS, LocalLM, QWEN, proposal


def plan(groups, seeds):
    for group in groups:
        for seed in seeds if group in GROUPS[:3] else seeds[:1]:
            yield group, seed


def ap(result):
    return result["metrics"]["mAP50_95"]


def select(best, current, candidate, score):
    if ap(score) > ap(current):
        return candidate, score, True
    return best, current, False


def history_item(row):
    return {key: row[key] for key in ("edit", "accepted", "delta")}


def run_one(folder, group, seed, args, bench, lm):
    best, history, rejected = V0, [], 0
    temp = 0.0 if seed == 0 else 0.7
    for step in range(args.rounds + 1):
        t0 = perf_counter()
        before = digest(best)
        if step == 0:
            current, cost = bench.score(best)
            change, score, delta, accepted = {}, None, 0., False
        else:
            prop = proposal(group, best, current, history, seed, step, temp, lm)
            if prop is None:  # exhausted a finite add-only rule menu
                break
            candidate, change = prop
            score, cost = bench.score(candidate)
            delta = ap(score) - ap(current)
            best, current, accepted = select(best, current, candidate, score)
            rejected = 0 if accepted else rejected + 1
        row = dict(iteration=step, group=group, seed=seed, temperature=temp,
                   timestamp=datetime.now(timezone.utc).isoformat(), seconds=perf_counter()-t0,
                   harness_before=before, harness_after=digest(best), **change, delta=delta,
                   current=current, candidate=score, accepted=accepted, cost=cost,
                   api_calls=int(step > 0 and group != "random"))
        write(folder / "snapshots" / f"harness_{step:02}.json", best)
        write(folder / f"iter{step:02}.json", row)
        print(f"{group}/{seed} {step:02d} {change.get('edit','v0')} "
              f"{delta:+.6f} retained={ap(current):.6f} {row['seconds']:.2f}s", flush=True)
        if step:
            history.append(history_item(row))
        if args.patience and rejected >= args.patience:
            break
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/main"))
    p.add_argument("--split", type=Path, default=SPLIT)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--patience", type=int, default=0, help="0 for equal budgets, 5 for early stop")
    args = p.parse_args()
    if (args.rounds < 1 or args.patience < 0 or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.groups)) != len(args.groups)):
        p.error("check budgets and unique group/seed names")
    run = args.run
    if run.exists() and any(run.iterdir()):
        p.error("Choose an empty --run directory to preserve existing logs")
    ids = split_ids(args.split)
    det = detector()
    bench = Bench(det, ids["dev"])
    needs_lm = any(g != "random" for g in args.groups)
    manifest = dict(groups=args.groups, seeds=args.seeds, rounds=args.rounds,
                    patience=args.patience, split_sha256=digest(ids), initial_sha256=digest(V0),
                    weight_sha256=det.weight_sha256, annotations_sha256=file_hash(LABELS),
                    dev_images_sha256=bench.images_sha256, cache_id=det.cache_id,
                    versions=versions(), proposer=QWEN if needs_lm else None,
                    lm_sha256=file_hash(DATA / "qwen/model.safetensors") if needs_lm else None)
    write(run / "manifest.json", manifest)
    write(run / "split.json", ids)
    lm = LocalLM() if needs_lm else None
    frozen = {"frozen": V0}
    for group, seed in plan(args.groups, args.seeds):
        key = f"{group}/seed{seed}"
        frozen[key] = run_one(run / key, group, seed, args, bench, lm)
    write(run / "sealed.json", {"configs": frozen, "manifest_sha256": digest(manifest)})


if __name__ == "__main__":
    main()
