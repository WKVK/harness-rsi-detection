"""Detector geometry, AP policy and cache tests. No network or weights required."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import numpy as np
import torch

from src.detector import Detector, _decode, _postprocess, _prepare, views
from src.harness import V0


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.h = deepcopy(V0)

    def test_views_use_primary_and_deduplicate(self):
        self.h["preprocess"]["imgsz"] = 800
        self.assertEqual(views(self.h), [(800, False)])
        self.h["inference"].update(tta_scales=[640, 800, 1024], tta_hflip=True)
        self.assertEqual(views(self.h), [(800, False), (800, True), (1024, False), (1024, True)])

    def test_inverse_letterbox_and_flip(self):
        source = np.zeros((260, 512, 3), dtype=np.uint8)
        image, params = _prepare(source, 640, True)
        self.assertEqual(image.shape, (352, 640, 3))
        boxes = _decode(np.array([[577.5, 88, 100, 100], [1, 0, 2, 2]]),
                        [0.8, 0.9], [11, 0], params, source.shape, True)
        np.testing.assert_allclose(boxes, [[10, 20, 90, 100, 0.8, 13]])

    def test_joint_nms_and_rules_do_not_mutate_cache(self):
        raw = np.array([[1, 2, 3, 22, 0.8, 1], [1, 2, 3, 22, 0.9, 1],
                        [1, 2, 3, 22, 0.01, 2], [5, 0, 11, 6, 0.2, 1]], dtype=np.float32)
        original = raw.copy()
        names = {"person": 1, "bicycle": 2}
        predictions = _postprocess(raw, 3, self.h, names)
        self.assertEqual([p["category_id"] for p in predictions], [1, 1, 2])
        self.assertEqual(predictions[0]["bbox"], [1, 2, 2, 20])
        self.h["postprocess"]["agnostic_nms"] = True
        self.assertEqual(len(_postprocess(raw, 3, self.h, names)), 2)
        self.h["postprocess"]["agnostic_nms"] = False
        self.h["rules"] = [{"when": {"class": "person", "area_lt": 45, "aspect_ratio_gt": 9},
                            "then": "drop"}]
        result = _postprocess(raw, 3, self.h, names)
        self.assertEqual([p["category_id"] for p in result], [1, 2])
        np.testing.assert_array_equal(raw, original)

    def test_nms_searches_past_duplicate_prefix(self):
        self.h["inference"]["max_det"] = 100
        rows = [[0, 0, 1, 1, 0.95, 1]] * 500
        rows += [[i, 0, i + 1, 1, 0.9 - i * 0.001, 1] for i in range(1, 110)]
        predictions = _postprocess(np.array(rows, dtype=np.float32), 1, self.h, {})
        self.assertEqual(len(predictions), 100)
        self.assertEqual(predictions[-1]["bbox"][0], 99)

    def test_frozen_inference_and_cache_across_runs(self):
        def fake_net(x):
            self.assertTrue(torch.is_inference_mode_enabled())
            out = torch.zeros((1, 84, 2))
            out[0, :4] = torch.tensor([[320], [160], [64], [32]])
            out[0, 4] = torch.tensor([0.002, 0.0005])
            return out, None

        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            weights = root / "test.pt"
            weights.write_bytes(b"mock")
            cv2.imencode(".png", np.zeros((32, 64, 3), np.uint8))[1].tofile(root / "x.png")
            gt = {"images": [{"file_name": "x.png", "id": 5, "width": 64, "height": 32}],
                  "categories": [{"name": "person", "id": 1}]}
            detector = Detector(weights, root, root)
            detector.model = Mock(side_effect=fake_net)
            first = detector.predict(gt, self.h)
            self.assertEqual((detector.last_cost, detector.last_forwards), (1, 1))
            self.assertEqual(len(first), 1)
            self.assertAlmostEqual(first[0]["score"], 0.002)
            self.h["postprocess"].update(conf=0.9, per_class_conf={"person": 0.75})
            self.h["inference"]["tta_hflip"] = True
            self.assertEqual(detector.predict(gt, self.h), first)
            self.assertEqual((detector.last_cost, detector.last_forwards), (2, 1))
            replay = Detector(weights, root, root)
            self.assertEqual(replay.predict(gt, self.h), first)
            self.assertEqual((replay.last_cost, replay.last_forwards), (2, 0))
            self.assertIsNone(replay.model)
            weights.write_bytes(b"changed")
            self.assertNotEqual(Detector(weights, root, root).cache_id, replay.cache_id)
