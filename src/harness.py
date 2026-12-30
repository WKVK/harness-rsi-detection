"""Validate the complete detection harness and apply atomic, whitelisted edits."""

import json
import re
import sys
from copy import deepcopy
from pathlib import Path


_CONFIG = Path(__file__).resolve().parents[1] / "configs"
V0 = json.loads((_CONFIG / "harness_v0.json").read_text(encoding="utf-8"))
ALLOWED_OPS = json.loads((_CONFIG / "allowed_ops.json").read_text(encoding="utf-8"))
_FIELDS = {
    "preprocess": {"imgsz", "rect"},
    "inference": {"tta_hflip", "tta_scales", "max_det"},
    "postprocess": {"agnostic_nms", "conf", "iou", "per_class_conf"},
}
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def views(harness):
    """640 is a reference to imgsz. Other TTA scales are absolute pixels."""
    if harness["preprocess"]["rect"] is not True:
        raise ValueError("Only rectangular letterboxing is supported")
    main = harness["preprocess"]["imgsz"]
    inf = harness["inference"]
    sizes = sorted({main if s == 640 else s for s in inf["tta_scales"]})
    flips = [False, True] if inf["tta_hflip"] else [False]
    return [(s, flip) for s in sizes for flip in flips]


def _keys(obj, expected, name):
    if type(obj) is not dict or obj.keys() != expected:
        raise ValueError(f"{name} requires exactly {sorted(expected)}")


def _number(value, low, high, name):
    # Exact type checks exclude JSON booleans. The interval excludes NaN and infinities.
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")


def _check_class(name):
    if type(name) is not str or name not in COCO_CLASSES:
        raise ValueError("Expected a COCO class name")


def _check_setting(path, value):
    settings = ALLOWED_OPS["set"]
    if type(path) is not str or path not in settings:
        raise ValueError("Unknown or read-only set path")
    spec = settings[path]
    if "enum" in spec:
        if type(value) is not int or value not in spec["enum"]:
            raise ValueError(f"{path} requires one of {spec['enum']}")
    elif "nonempty_unique_subset" in spec:
        choices = spec["nonempty_unique_subset"]
        if (type(value) is not list or not 1 <= len(value) <= len(choices)
                or any(type(s) is not int or s not in choices for s in value)
                or len(set(value)) != len(value)):
            raise ValueError(f"{path} requires a nonempty unique subset of {choices}")
    elif spec["type"] == "boolean":
        if type(value) is not bool:
            raise ValueError(f"{path} requires a boolean")
    elif path == "postprocess.per_class_conf":
        if type(value) is not dict:
            raise ValueError(f"{path} requires an object")
        for name, threshold in value.items():
            _check_class(name)
            _check_setting("postprocess.conf", threshold)
    else:
        if spec["type"] == "integer" and type(value) is not int:
            raise ValueError(f"{path} requires an integer")
        _number(value, spec["min"], spec["max"], path)


def _check_rule(rule):
    _keys(rule, {"when", "then"}, "rule")
    when = rule["when"]
    spec = ALLOWED_OPS["add_rule"]
    if rule["then"] != spec["then"]:
        raise ValueError("Only drop is allowed")
    if type(when) is not dict or not when or not when.keys() <= spec["when"].keys():
        raise ValueError(f"Use one or more conditions from {list(spec['when'])}")
    if "class" in when:
        _check_class(when["class"])
    for key in when.keys() - {"class"}:
        _number(when[key], 1 if key == "aspect_ratio_gt" else 0, sys.float_info.max, key)
    if "area_lt" in when and when["area_lt"] <= when.get("area_gt", 0):
        raise ValueError("area_lt must exceed area_gt and zero")


def validate(harness: dict) -> None:
    """Raise ValueError for invalid snapshots, including unknown or missing keys."""
    _keys(harness, {"version", "rules", *_FIELDS}, "harness")
    version = harness["version"]
    if type(version) is not str or not re.fullmatch(r"v(0|[1-9][0-9]*)", version):
        raise ValueError("Expected a version such as v0 or v1")
    for section, fields in _FIELDS.items():
        _keys(harness[section], fields, section)
        for field, value in harness[section].items():
            path = f"{section}.{field}"
            if path == "preprocess.rect":
                if value is not True:
                    raise ValueError("rect must stay true")
            else:
                _check_setting(path, value)
    rules = harness["rules"]
    if type(rules) is not list or len(rules) > ALLOWED_OPS["max_rules"]:
        raise ValueError(f"Expected a list of at most {ALLOWED_OPS['max_rules']} rules")
    for rule in rules:
        _check_rule(rule)


def apply_patch(harness: dict, ops: list) -> dict:
    """Build a candidate without mutating the accepted state or sharing patch values."""
    validate(harness)
    if type(ops) is not list or not 1 <= len(ops) <= ALLOWED_OPS["max_ops"]:
        raise ValueError(f"Expected a list of 1 to {ALLOWED_OPS['max_ops']} operations")
    candidate = deepcopy(harness)
    for op in ops:
        if type(op) is not dict:
            raise ValueError("Each operation must be an object")
        if op.get("op") == "set":
            _keys(op, {"op", "path", "value"}, "set")
            _check_setting(op["path"], op["value"])
            section, field = op["path"].split(".")
            candidate[section][field] = deepcopy(op["value"])
        elif op.get("op") == "add_rule":
            _keys(op, {"op", "value"}, "add_rule")
            _check_rule(op["value"])
            candidate["rules"].append(deepcopy(op["value"]))
        else:
            raise ValueError("Expected set or add_rule")
    candidate["version"] = f"v{int(harness['version'][1:]) + 1}"
    validate(candidate)
    return candidate
