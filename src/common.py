"""Dataset boundary and evidence serialization shared by the loop and replay."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from importlib.metadata import version

from .harness import validate, views

DATA = Path("data")
LABELS = DATA / "instances_val2017.json"
MODEL = DATA / "yolov8n.pt"
SPLIT = Path("configs/split.json")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf8")
    tmp.replace(path)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def split_ids(path=SPLIT):
    split = read(path)
    ids = split["dev"] + split["test"]
    if (not split["dev"] or not split["test"] or len(set(ids)) != len(ids)
            or not all(type(i) is int for i in ids)):
        raise ValueError("Both splits must be non-empty, disjoint and free of duplicates")
    return split


def subset(ids):
    # Give the evaluator only the selected images and their annotations.
    gt = read(LABELS)
    image_ids = set(ids)
    ims = [im for im in gt["images"] if im["id"] in image_ids]
    if len(ims) != len(ids):
        raise ValueError("Missing COCO image ID")
    return {"images": ims, "categories": gt["categories"],
            "annotations": [a for a in gt["annotations"] if a["image_id"] in image_ids]}


def versions():
    libs = ("torch", "torchvision", "ultralytics", "pycocotools", "numpy", "opencv-python",
            "transformers", "tokenizers", "scipy")
    return {"python": platform.python_version(), **{lib: version(lib) for lib in libs}}


def detector():
    from .detector import Detector
    return Detector(MODEL, DATA / "val2017", ".cache/boxes")


def evaluation_key(harness):
    # Two configurations may induce exactly the same views, e.g. imgsz=800 + [640,800].
    return digest([views(harness), harness["inference"]["max_det"], harness["postprocess"],
                   harness["rules"]])


class Bench:
    """Memoization lives only for this split in this process, never reuses logged scores."""
    def __init__(self, det, ids):
        self.det = det
        self.gt = subset(ids)
        self.images_sha256 = digest([(i["id"], file_hash(det.image_dir / i["file_name"]))
                                     for i in self.gt["images"]])
        self.cache = {}

    def score(self, h, *, refresh=False):
        from .evaluator import evaluate
        validate(h)
        key = evaluation_key(h)
        cost = {"logical": len(views(h)) * len(self.gt["images"]), "actual": 0,
                "cache_hit": False}
        if key in self.cache and not refresh:
            cost["cache_hit"] = True
            return self.cache[key], cost
        pred = self.det.predict(self.gt, h)
        cost["actual"] = self.det.last_forwards
        res = evaluate(self.gt, pred, h)
        self.cache[key] = res
        return res, cost
