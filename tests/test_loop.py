"""Exercise real controller, serialization and verifier with a tiny scripted evaluator."""
import contextlib
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.verify import check_trace
from src.common import read, split_ids, write
from src.detector import views
from src.harness import V0
from src.loop import run_one
from src.proposer import build_request, decode, menu


def signature(score):
    return {"metrics": {"mAP50_95": score, "mAP50": .6, "F1_op": .4},
            "fn": {"total": 2, "by_size": {"small": 2}, "crowded": 0, "near_miss_count": 1,
                   "top_classes": [["chair", 2]]},
            "fp": {"total": 1, "background": 1, "duplicate": 0, "class_confusion": 0,
                   "localization": 0}, "examples": {"fn_small": [41]}}


class FakeBench:
    def __init__(self, values):
        self.values = iter(values)

    def score(self, h):
        return signature(next(self.values)), {"logical": len(views(h)), "actual": 0}


class LoopTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.cfg = {"rounds": 4, "patience": 0}

    def trace(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_one(self.folder, "random", 0, SimpleNamespace(**self.cfg),
                           FakeBench([.4, .5, .4, .5, .6]), None)

    def check(self):
        return check_trace(self.folder, "random", 0, self.cfg, {41})

    def test_rejection_and_equal_score_leave_no_state(self):
        final = self.trace()
        state, report = self.check()
        self.assertEqual(state, final)
        self.assertEqual(report["accepted"], 2)
        self.assertEqual(report["rollback"], {"version": "v1", "dev": .5})
        self.assertEqual(read(self.folder / "snapshots/harness_01.json"),
                         read(self.folder / "snapshots/harness_03.json"))

    def test_corruption_fails_closed(self):
        self.trace()
        for key, value in [("accepted", True), ("harness_after", "fake"),
                           ("request", {"prompt": "test id 42"}), ("ops", [])]:
            with self.subTest(key=key):
                file = self.folder / "iter02.json"
                row = read(file)
                write(file, {**row, key: value})
                with self.assertRaises(ValueError):
                    self.check()
                write(file, row)
        bad = read(file)
        bad["candidate"]["examples"]["fn_small"] = [42]
        write(file, bad)
        with self.assertRaisesRegex(ValueError, "Non-dev"):
            self.check()

    def test_missing_round_and_early_stop(self):
        self.trace()
        self.cfg["rounds"] = 5
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.check()
        self.cfg["patience"] = 2
        with self.assertRaisesRegex(ValueError, "early stop"):
            self.check()

    def test_split_must_be_disjoint(self):
        file = self.folder / "split.json"
        write(file, {"dev": [1, 2], "test": [2]})
        with self.assertRaises(ValueError):
            split_ids(file)

    def test_full_and_blind_share_menu_but_differ_in_evidence(self):
        sig = signature(.5)
        def request(group):
            return build_request(group, V0, sig, [], 1, 2)
        full, blind = request("full"), request("no_feedback")
        self.assertEqual(full["options"], blind["options"])
        self.assertIn("Missed 2", full["prompt"])
        self.assertNotIn("Missed 2", blind["prompt"])
        changed = deepcopy(sig)
        changed["fn"]["total"] = 33
        self.assertEqual(blind, build_request("no_feedback", V0, changed, [], 1, 2))
        self.assertNotEqual(full, build_request("full", V0, changed, [], 1, 2))
        logits = {k: float(k == "F") for k in full["options"]}
        self.assertEqual(decode("full", full, {"logits": logits}, 0, 0, 1)[0], "F")
        self.assertTrue(all(a[1][0]["path"] == "preprocess.imgsz" for a in menu(V0, "imgsz")))
