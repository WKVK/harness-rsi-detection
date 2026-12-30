"""Make the submitted report's rounded numbers traceable to the actual run."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
import unittest

from scripts.verify import audit_dev
from src.common import digest, read
from src.loop import ap

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/main"
REPORT = (ROOT / "docs/report.md").read_text(encoding="utf8")


def points(values):
    return f"{100*mean(values):.2f} ± {100*stdev(values):.2f}"


class SubmittedRunTest(unittest.TestCase):
    def test_all_logs_and_main_table(self):
        with redirect_stdout(StringIO()):
            _, traces = audit_dev(RUN)
        self.assertEqual(len(traces), 14)
        self.assertEqual(sum(x["rounds"] for x in traces.values()), 210)
        self.assertEqual(sum(x["accepted"] for x in traces.values()), 44)
        results = read(RUN / "test.json")
        self.assertEqual(digest(results), read(RUN / "receipt.json")["test_sha256"])
        for group, title in [("full", "完整反馈"), ("no_feedback", "无错误签名"),
                             ("random", "Random")]:
            names = [f"{group}/seed{i}" for i in range(3)]
            row = next(s for s in REPORT.splitlines() if s.startswith(f"| {title} |")
                       and "±" in s)
            self.assertIn(points([traces[n]["final_dev"] for n in names]), row)
            self.assertIn(points([ap(results[n]) for n in names]), row)
        ci = read(RUN / "results/bootstrap.json")
        self.assertAlmostEqual(ci["delta"], ap(results["full/seed0"]) - ap(results["frozen"]))
        a, b = ci["ci95"]
        self.assertIn(f"[{a*100:+.2f}, {b*100:+.2f}]", REPORT)

    def test_every_reported_step(self):
        for step in range(1, 16):
            r = read(RUN / f"full/seed0/iter{step:02}.json")
            row = next(s for s in REPORT.splitlines() if s.startswith(f"| {step:02} |"))
            values = [x.strip() for x in row.strip("|").split("|")]
            self.assertEqual(values[2], f"{100*ap(r['candidate']):.4f}")
            self.assertEqual(values[3], f"{100*r['delta']:+.4f}")
            self.assertEqual(values[4].startswith("接受"), r["accepted"])
            self.assertEqual(values[5], f"{100*ap(r['current']):.4f}")

    def test_matched_prompt_comparisons(self):
        changed = 0
        for seed in range(3):
            result = read(RUN / f"results/counterfactual_seed{seed}.json")
            self.assertEqual(result["reproduced"], 15)
            for pair in result["pairs"]:
                trace = read(RUN / f"full/seed{seed}/iter{pair['iteration']:02}.json")
                self.assertEqual(pair["full"]["choice"], trace["choice"])
                self.assertEqual(pair["full"]["logits"].keys(), pair["no_feedback"]["logits"].keys())
                changed += pair["full"]["choice"] != pair["no_feedback"]["choice"]
        self.assertEqual(changed, 27)
        self.assertIn(f"{changed} / 45", REPORT)
