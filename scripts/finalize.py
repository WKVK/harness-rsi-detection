"""Evaluate pre-committed configurations together. Never select with test scores."""
import argparse
from pathlib import Path

from scripts.analyze import analyze
from scripts.verify import audit_dev, require
from src.common import Bench, LABELS, detector, digest, file_hash, read, split_ids, write
from src.evaluator import paired_bootstrap


def finalize(run):
    if (run / "test.json").exists() or (run / "receipt.json").exists():
        raise FileExistsError("Test already evaluated. Use scripts.verify for independent replay.")
    states, _ = audit_dev(run)
    manifest = read(run / "manifest.json")
    det = detector()
    require(det.weight_sha256 == manifest["weight_sha256"]
            and file_hash(LABELS) == manifest["annotations_sha256"], "Data or detector changed")
    test = Bench(det, split_ids(run / "split.json")["test"])
    seal_hash = digest(read(run / "sealed.json"))
    results = {}
    for name, h in states.items():
        results[name] = test.score(h)[0]
        print(name, results[name]["metrics"], flush=True)
    write(run / "test.json", results)
    write(run / "receipt.json", dict(seal_sha256=seal_hash, test_sha256=digest(results),
                                     test_images_sha256=test.images_sha256))
    if "full/seed0" in states:
        a = det.predict(test.gt, states["frozen"])
        b = det.predict(test.gt, states["full/seed0"])
        ci = paired_bootstrap(test.gt, a, b, n=1000, seed=42)
        expected = results["full/seed0"]["metrics"]["mAP50_95"] - results["frozen"]["metrics"]["mAP50_95"]
        require(abs(ci["delta"] - expected) < 1e-6, "Bootstrap AP disagrees with COCOeval")
        write(run / "results/bootstrap.json", ci)
        print(ci, flush=True)
    analyze(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/main"))
    finalize(parser.parse_args().run)
