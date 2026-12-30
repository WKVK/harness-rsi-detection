"""Operating-point error signature. All boxes use COCO [x, y, w, h]."""

from collections import Counter, defaultdict
from statistics import median

import numpy as np
from pycocotools.mask import iou


def diagnose(gt, predictions, harness):
    """Match same-class boxes greedily at IoU 0.5, then classify errors."""
    names = {c["id"]: c["name"] for c in gt["categories"]}
    post = harness["postprocess"]
    thresholds = {
        cat: post.get("per_class_conf", {}).get(name, post["conf"])
        for cat, name in names.items()
    }
    labels, detections = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        labels[a["image_id"]].append(a)
    for p in predictions:
        detections[p["image_id"]].append(p)

    tp, fp, fn, confusion = Counter(), Counter(), Counter(), Counter()
    by_size = dict.fromkeys(("small", "medium", "large"), 0)
    errors = dict.fromkeys(("background", "duplicate", "class_confusion", "localization"), 0)
    examples = defaultdict(list)
    crowded = 0
    near = []

    def example(key, image_id):
        ids = examples[key]
        if len(ids) < 5 and image_id not in ids:
            ids.append(image_id)

    for im in gt["images"]:
        image_id = im["id"]
        g = labels[image_id]
        d = sorted(detections[image_id], key=lambda p: -p["score"])
        crowd = np.array([bool(x.get("iscrowd")) for x in g], dtype=bool)
        cats = np.array([x["category_id"] for x in g], dtype=int)
        det_cats = np.array([x["category_id"] for x in d], dtype=int)
        scores = np.array([x["score"] for x in d])
        keep = np.array([s >= thresholds[c] for s, c in zip(scores, det_cats)], dtype=bool)
        # pycocotools uses intersection / detection area for crowd regions.
        overlaps = np.asarray(iou([p["bbox"] for p in d], [a["bbox"] for a in g],
                                  crowd.tolist())).reshape(len(d), len(g))
        unmatched = ~crowd
        for j in np.flatnonzero(keep):
            c, ov = det_cats[j], overlaps[j]
            same = (cats == c) & (ov >= 0.5)
            eligible = np.flatnonzero(same & unmatched)
            if eligible.size:
                unmatched[eligible[ov[eligible].argmax()]] = False
                tp[c] += 1
                continue
            if (same & crowd).any():
                continue
            fp[c] += 1
            regular = np.where(crowd, 0, ov)
            if same.any():
                kind = "duplicate"
            elif regular.max(initial=0) >= 0.5:
                kind = "class_confusion"
                confusion[names[cats[regular.argmax()]], names[c]] += 1
            elif regular.max(initial=0) >= 0.1:
                kind = "localization"
            else:
                kind = "background"
            errors[kind] += 1
            example("fp_" + kind, image_id)

        congested = int((~crowd).sum() >= 10)
        for k in np.flatnonzero(unmatched):
            c = cats[k]
            fn[c] += 1
            area = g[k]["area"]
            size = "small" if area < 32**2 else "large" if area > 96**2 else "medium"
            by_size[size] += 1
            crowded += congested
            example("fn_" + size, image_id)
            # An FN without a lower-scored matching box has no near-miss score.
            candidates = scores[(~keep) & (det_cats == c) & (overlaps[:, k] >= 0.5)]
            if candidates.size:
                near.append(float(candidates.max()))

    # Use the same set of classes with valid GT as the AP macro average.
    f1 = [2 * tp[c] / (2 * tp[c] + fp[c] + fn[c]) for c in names if tp[c] + fn[c]]
    return {
        "F1_op": float(np.mean(f1)) if f1 else 0.0,
        "fn": {
            "total": sum(fn.values()), "by_size": by_size, "crowded": crowded,
            "top_classes": [[names[c], n] for c, n in fn.most_common(5)],
            "near_miss_count": len(near),
            "near_miss_median_score": median(near) if near else None,
        },
        "fp": {
            "total": sum(fp.values()), **errors,
            "confusion_pairs": [[a, b, n] for (a, b), n in confusion.most_common(5)],
        },
        "examples": dict(examples),
    }
