import unittest
from copy import deepcopy

from src.harness import ALLOWED_OPS, COCO_CLASSES, V0, apply_patch, validate


def setting(path, value):
    return {"op": "set", "path": path, "value": value}


def rule(when, then="drop"):
    return {"op": "add_rule", "value": {"when": when, "then": then}}


class HarnessTests(unittest.TestCase):
    def test_patch_is_atomic_and_has_no_shared_references(self):
        original = deepcopy(V0)
        self.assertIsNone(validate(original))
        ops = [setting("preprocess.imgsz", 960), setting("inference.tta_scales", [640, 800]),
               rule({"class": "person", "area_lt": 1024, "aspect_ratio_gt": 4.0})]
        candidate = apply_patch(original, ops)
        self.assertEqual(candidate["version"], "v1")
        self.assertEqual(candidate["preprocess"]["imgsz"], 960)
        ops[1]["value"].clear()
        ops[2]["value"]["when"].clear()
        self.assertEqual(candidate["inference"]["tta_scales"], [640, 800])
        self.assertEqual(candidate["rules"][0]["when"]["area_lt"], 1024)
        with self.assertRaises(ValueError):
            apply_patch(original, [ops[0], setting("postprocess.iou", 1.0)])
        self.assertEqual(original, V0)
        self.assertEqual(apply_patch(candidate, [ops[0]])["version"], "v2")

    def test_all_paths_and_inclusive_endpoints(self):
        self.assertEqual(len(set(COCO_CLASSES)), 80)
        valid = {
            "preprocess.imgsz": [640, 800, 960, 1280],
            "inference.tta_hflip": [True, False],
            "inference.tta_scales": [[800], [640, 800, 1024]],
            "inference.max_det": [100, 300],
            "postprocess.iou": [0.3, 0.9],
            "postprocess.agnostic_nms": [False, True],
            "postprocess.conf": [0.05, 0.9],
            "postprocess.per_class_conf": [{}, dict.fromkeys(COCO_CLASSES, 0.05)],
        }
        self.assertEqual(valid.keys(), ALLOWED_OPS["set"].keys())
        for path, values in valid.items():
            for value in values:
                with self.subTest(path=path, value=value):
                    candidate = apply_patch(V0, [setting(path, value)])
                    section, field = path.split(".")
                    self.assertEqual(candidate[section][field], value)

    def test_bad_setting_types_and_ranges(self):
        invalid = {
            "preprocess.imgsz": [640.0, "640", 1024, None],
            "inference.tta_hflip": [1, 0, "false"],
            "inference.tta_scales": [[], [640, 640], [640.0], [960], [[]], (640,), None],
            "inference.max_det": [99, 301, 100.0, True],
            "postprocess.iou": [0.29, 0.91, float("nan"), float("inf")],
            "postprocess.agnostic_nms": [0, 1, None],
            "postprocess.conf": [0.049, 0.901, True, "0.25"],
            "postprocess.per_class_conf": [
                [], {"bus": False}, {"cat": float("-inf")}, {"invalid": 0.3}, {1: 0.3}
            ],
        }
        for path, values in invalid.items():
            for value in values:
                with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                    apply_patch(V0, [setting(path, value)])

    def test_patch_format_and_write_boundary(self):
        op = setting("preprocess.imgsz", 800)
        for patch in (
            None, op, [], [op] * 4, [None], [{}], [dict(op, extra=True)],
            [setting("version", "v10")], [setting("preprocess.rect", True)],
            [setting("detector.weights", "other.pt")], [setting("rules", [])],
            [setting([], 640)], [setting("preprocess.imgsz", -1), op],
            [{"op": "delete", "path": "rules"}], [{"op": "add_rule"}]
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                apply_patch(V0, patch)

    def test_only_valid_predicates(self):
        valid = rule({"area_gt": 0, "area_lt": 64, "aspect_ratio_gt": 1})
        h = apply_patch(V0, [valid, rule({"class": "stop sign"})])
        for when in (
            {}, [], {"class": "truckk"}, {"class": []}, {"conf": 0.5}, {"area_lt": True},
            {"area_lt": 0}, {"area_gt": -1}, {"aspect_ratio_gt": float("nan")},
            {"area_gt": float("inf")}, {"area_gt": 64, "area_lt": 64}
        ):
            with self.subTest(when=when), self.assertRaises(ValueError):
                apply_patch(h, [rule(when)])
        with self.assertRaises(ValueError):
            apply_patch(h, [rule({"class": "car"}, "keep")])
        h["rules"] *= 5
        validate(h)
        with self.assertRaises(ValueError):
            apply_patch(h, [valid])
        self.assertEqual(len(h["rules"]), 10)

    def test_invalid_snapshot_cannot_be_repaired_by_patch(self):
        missing = deepcopy(V0)
        del missing["preprocess"]["rect"]
        for h in (
            None, {}, missing, dict(V0, version="v01"), dict(V0, test_ids=[]),
            dict(V0, preprocess={"rect": 1, "imgsz": 640}),
            dict(V0, inference=dict(V0["inference"], model="x")), dict(V0, rules=[{}])
        ):
            with self.subTest(h=h), self.assertRaises(ValueError):
                apply_patch(h, [setting("preprocess.imgsz", 640)])


if __name__ == "__main__":
    unittest.main()
