from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

from scripts.verify import audit_dev
from src.common import digest, read
from src.loop import ap

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/main"


class SubmittedRunTest(unittest.TestCase):
    def test_logs_receipt_and_bootstrap(self):
        with redirect_stdout(StringIO()):
            _, traces = audit_dev(RUN)
        self.assertEqual(len(traces), 14)
        self.assertEqual(sum(x["rounds"] for x in traces.values()), 210)
        self.assertEqual(sum(x["accepted"] for x in traces.values()), 44)
        results = read(RUN / "test.json")
        self.assertEqual(digest(results), read(RUN / "receipt.json")["test_sha256"])
        ci = read(RUN / "results/bootstrap.json")
        self.assertAlmostEqual(ci["delta"], ap(results["full/seed0"]) - ap(results["frozen"]))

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
