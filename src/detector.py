"""Frozen YOLOv8n. Cache pre-NMS candidates, never annotations or scores from evaluation."""

import hashlib
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import cv2
import numpy as np
from torchvision.ops import nms
from .harness import views


# The dense YOLO class index is not the COCO category_id.
COCO_IDS = np.array([
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
])
AP_CONF = 0.001


def _prepare(rgb, size, flip):
    """Resize, then apply symmetric padding to the next multiple of stride 32."""
    h, w = rgb.shape[:2]
    gain = size / max(h, w)
    rw, rh = round(w * gain), round(h * gain)
    img = cv2.resize(rgb[:, ::-1] if flip else rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    dx, dy = -rw % 32, -rh % 32
    lpad, top = dx // 2, dy // 2
    img = cv2.copyMakeBorder(img, top, dy - top, lpad, dx - lpad,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, (gain, lpad, top)


def _decode(xywh, scores, classes, geometry, shape, flip):
    """Undo letterbox and flip. Output columns are xyxy, score, COCO id."""
    gain, left, top = geometry
    h, w = shape[:2]
    centers = xywh[:, :2] - np.array([left, top], dtype=np.float32)
    radius = xywh[:, 2:] / 2
    boxes = np.column_stack((centers - radius, centers + radius)) / gain
    if flip:
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    np.clip(boxes[:, ::2], 0, w, out=boxes[:, ::2])
    np.clip(boxes[:, 1::2], 0, h, out=boxes[:, 1::2])
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return np.column_stack((boxes, scores, COCO_IDS[classes]))[valid].astype(np.float32)


def _postprocess(raw, image_id, harness, category_ids):
    """One NMS across all views, followed by max_det and original-pixel drop rules."""
    if not len(raw):
        return []
    post = harness["postprocess"]
    boxes = raw[:, :4].astype(np.float64)
    if not post["agnostic_nms"]:
        boxes += raw[:, 5:6] * (boxes.max() + 1)
    limit = harness["inference"]["max_det"]
    # Greedy NMS never revises earlier decisions. For large TTA pools we can stop
    # once a score-sorted prefix has supplied max_det survivors.
    order = np.argsort(-raw[:, 4], kind="stable")
    end = 4 * limit
    while True:
        idx = order[:end]
        keep = nms(torch.from_numpy(boxes[idx]), torch.from_numpy(raw[idx, 4].astype(np.float64)),
                   post["iou"]).numpy()
        if len(keep) >= limit or end >= len(order):
            break
        end *= 2

    selected = raw[idx[keep[:limit]]]
    selected[:, 2:4] -= selected[:, :2]
    for rule in harness["rules"]:
        cond = rule["when"]
        w, h = selected[:, 2], selected[:, 3]
        match = (w * h < cond.get("area_lt", np.inf)) & (w * h > cond.get("area_gt", 0))
        match &= np.maximum(w / h, h / w) > cond.get("aspect_ratio_gt", 0)
        if "class" in cond:
            match &= selected[:, 5] == category_ids[cond["class"]]
        selected = selected[~match]
    return [{"image_id": image_id, "category_id": int(cat), "score": score,
             "bbox": [x, y, w, h]} for x, y, w, h, score, cat in selected.tolist()]


class Detector:
    def __init__(self, weights, image_dir, cache_dir, device="cpu"):
        self.weights = Path(weights).resolve(strict=True)
        self.image_dir = Path(image_dir)
        self.device = torch.device(device)
        self.model = None
        if self.device.type == "cpu":
            torch.set_num_threads(int(os.getenv("RSI_THREADS", "4")))
        self.weight_sha256 = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        signature = ("raw-v1", AP_CONF, self.weight_sha256, str(self.device), torch.get_num_threads(),
                     torch.__version__, version("ultralytics"), cv2.__version__, np.__version__)
        self.cache_id = hashlib.sha256(repr(signature).encode()).hexdigest()
        self.cache = Path(cache_dir) / self.cache_id[:20]
        self.cache.mkdir(parents=True, exist_ok=True)
        self._digests = {}
        self._raw = {}
        self.last_forwards = self.last_cost = 0

    def _load_model(self):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(self.cache.resolve()))
        from ultralytics import YOLO

        model = YOLO(str(self.weights), task="detect").model.float().eval()
        model.fuse(verbose=False)
        model.requires_grad_(False)
        self.model = model.to(self.device, memory_format=torch.channels_last)

    def _forward(self, rgb, size, flip):
        if self.model is None:
            self._load_model()
        img, geometry = _prepare(rgb, size, flip)
        with torch.inference_mode():
            x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            output = self.model(x.to(self.device, dtype=torch.float32).div_(255))
            y = (output[0] if isinstance(output, tuple) else output)[0]
            if y.shape[0] != 84:
                raise ValueError("Expected YOLOv8n decoded output with 4+80 channels")
            scores, classes = y[4:].max(dim=0)
            keep = scores > AP_CONF
            return _decode(y[:4, keep].T.cpu().numpy(), scores[keep].cpu().numpy(),
                           classes[keep].cpu().numpy(), geometry, rgb.shape, flip)

    def _candidates(self, image, pairs):
        path = self.image_dir / image["file_name"]
        stat = path.stat()
        key = path, stat.st_size, stat.st_mtime_ns
        data = rgb = None
        if key not in self._digests:
            data = path.read_bytes()
            self._digests[key] = hashlib.sha256(data).hexdigest()
        for size, flip in pairs:
            self.last_cost += 1
            file = self.cache / f"{self._digests[key]}_{size}_{int(flip)}.npy"
            if file not in self._raw:
                if file.exists():
                    raw = np.load(file, allow_pickle=False)
                else:
                    if rgb is None:
                        buf = np.frombuffer(data or path.read_bytes(), dtype=np.uint8)
                        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                        if bgr is None or bgr.shape[:2] != (image["height"], image["width"]):
                            raise ValueError(f"Invalid image or dimensions: {path}")
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    raw = self._forward(rgb, size, flip)
                    self.last_forwards += 1
                    with NamedTemporaryFile(dir=self.cache, delete=False) as tmp:
                        np.save(tmp, raw, allow_pickle=False)
                    os.replace(tmp.name, file)
                self._raw[file] = raw
            yield self._raw[file]

    def warm(self, gt, pairs):
        """Precompute requested (size, flip) views for a single split."""
        self.last_forwards = self.last_cost = 0
        for image in gt["images"]:
            list(self._candidates(image, pairs))

    def predict(self, gt, harness):
        """Only images and category names are read. Operating thresholds are applied in evaluation."""
        self.last_forwards = self.last_cost = 0
        pairs = views(harness)
        category_ids = {c["name"]: c["id"] for c in gt["categories"]}
        results = []
        for image in gt["images"]:
            raw = np.concatenate(list(self._candidates(image, pairs)))
            results.extend(_postprocess(raw, image["id"], harness, category_ids))
        return results
