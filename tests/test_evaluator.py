"""Small exact examples; no model, network or COCO images required."""

import json
import unittest
from copy import deepcopy

import numpy as np

from src.evaluator import evaluate, paired_bootstrap


HARNESS = {"postprocess": {"conf": 0.25, "per_class_conf": {}}}


def dataset(n, annotations):
    return {
        "images": [{"id": i + 1} for i in range(n)],
        "categories": [{"id": 2, "name": "bike"}, {"id": 7, "name": "truck"}],
        "annotations": [dict(row, id=i) for i, row in enumerate(annotations, 1)],
    }


def label(img, cat=2, x=0, size=20, crowd=0):
    return dict(image_id=img, category_id=cat, bbox=[x, 0, size, size],
                area=size**2, iscrowd=crowd)


def det(img, score, cat=2, x=0, size=20):
    return dict(image_id=img, category_id=cat, bbox=[x, 0, size, size], score=score)


class EvaluatorTest(unittest.TestCase):
    def test_ap_ignores_operating_cutoffs_and_does_not_mutate(self):
        gt = dataset(1, [label(1), label(1, 7, 70)])
        preds = [det(1, .2), det(1, .8, 7, 70)]
        original = deepcopy((gt, preds))
        high = evaluate(gt, preds, HARNESS)
        low = evaluate(gt, preds, {"postprocess": {"conf": .25, "per_class_conf": {"bike": .1}}})
        self.assertEqual((gt, preds), original)
        self.assertEqual(high["per_class_ap"], low["per_class_ap"])
        self.assertAlmostEqual(high["metrics"]["mAP50_95"], 1)
        self.assertEqual(high["metrics"]["F1_op"], .5)
        self.assertEqual(low["metrics"]["F1_op"], 1)
        self.assertEqual(high["fn"]["near_miss_median_score"], .2)
        self.assertEqual(high["examples"]["fn_small"], [1])
        json.dumps(high, allow_nan=False)

    def test_greedy_error_types_and_crowd_ignore(self):
        gt = dataset(2, [label(1), label(1, 7, 100), label(1, 2, 300, 100, crowd=1)])
        preds = [det(1, .6), det(1, .7), det(1, .8, x=100), det(1, .5, x=12),
                 det(1, .95, x=310), det(2, .5)]
        result = evaluate(gt, preds, HARNESS)
        self.assertEqual(result["fp"], {
            "total": 4, "duplicate": 1, "class_confusion": 1, "localization": 1,
            "background": 1, "confusion_pairs": [["truck", "bike", 1]],
        })
        self.assertEqual(result["fn"]["total"], 1)
        self.assertIsNone(result["fn"]["near_miss_median_score"])
        self.assertAlmostEqual(result["metrics"]["F1_op"], (2 / 6 + 0) / 2)

    def test_empty_predictions_and_crowded_scene(self):
        gt = dataset(1, [label(1, x=200 * i, size=s)
                         for i, s in enumerate([20] * 7 + [32, 96, 120])])
        result = evaluate(gt, [], HARNESS)
        self.assertEqual(result["fn"]["crowded"], 10)
        self.assertEqual(result["fn"]["by_size"], {"small": 7, "medium": 2, "large": 1})
        self.assertEqual(result["per_class_ap"], {"bike": 0.0})
        self.assertTrue(all(x == 0 for x in result["metrics"].values()))
        with self.assertRaises(ValueError):
            evaluate(gt, [det(2, .6)], HARNESS)

    def test_bootstrap_agrees_with_explicit_coco_copies(self):
        # Tied TP and FP on one image, ignored crowd detection, class missing in some draws.
        gt = dataset(3, [label(1), label(2), label(2, x=50, crowd=1), label(3, 7)])
        preds = [det(1, .8, x=80), det(1, .8), det(2, .9, x=50), det(2, .6, x=4),
                 det(3, .7, 7), det(3, .75)]
        result = paired_bootstrap(gt, [], preds, n=12, seed=123)
        self.assertAlmostEqual(result["delta"], evaluate(gt, preds, HARNESS)["metrics"]["mAP50_95"])
        explicit = []
        for counts in np.random.default_rng(123).multinomial(3, [1/3] * 3, size=12):
            ids = np.repeat([1, 2, 3], counts)

            def copies(rows):
                return [dict(row, image_id=j) for j, old in enumerate(ids, 1)
                        for row in rows if row["image_id"] == old]

            subset = dataset(3, copies(gt["annotations"]))
            explicit.append(evaluate(subset, copies(preds), HARNESS)["metrics"]["mAP50_95"])
        self.assertAlmostEqual(result["mean_delta"], np.mean(explicit))
        np.testing.assert_allclose(result["ci95"], np.quantile(explicit, [.025, .975]))
        self.assertEqual(paired_bootstrap(gt, preds, preds, n=130)["ci95"], [0.0, 0.0])
