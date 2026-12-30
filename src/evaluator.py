"""Read-only COCO bbox evaluation and image-paired uncertainty estimates."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .diagnose import diagnose


def _match(gt, predictions, *, all_sizes=True):
    """Build private annotation records because COCOeval writes ignore flags."""
    images = {im["id"] for im in gt["images"]}
    classes = {cat["id"] for cat in gt["categories"]}
    if not images or len(images) != len(gt["images"]):
        raise ValueError("COCO split must contain distinct image IDs")

    def index(rows):
        if any(a["image_id"] not in images or a["category_id"] not in classes for a in rows):
            raise ValueError("Image or category outside the evaluated split")
        coco = COCO()
        coco.dataset = {"images": gt["images"], "categories": gt["categories"],
                        "annotations": rows}
        coco.createIndex()
        return coco

    labels = [dict(a, id=i, iscrowd=a.get("iscrowd", 0))
              for i, a in enumerate(gt["annotations"], 1)]
    # For bbox evaluation only box area is needed. This also handles zero detections.
    boxes = [dict(p, id=i, iscrowd=0, area=p["bbox"][2] * p["bbox"][3])
             for i, p in enumerate(predictions, 1)]
    with redirect_stdout(StringIO()):
        ev = COCOeval(index(labels), index(boxes), "bbox")
        if not all_sizes:
            ev.params.areaRng = ev.params.areaRng[:1]
            ev.params.areaRngLbl = ["all"]
        ev.evaluate()
    return ev


def evaluate(gt, predictions, harness):
    """Score all low-threshold detections for AP. Apply operating cutoffs only to F1."""
    ev = _match(gt, predictions)
    with redirect_stdout(StringIO()):
        ev.accumulate()
        ev.summarize()

    names = {c["id"]: c["name"] for c in gt["categories"]}
    # Precision axes: IoU threshold, recall threshold, category, size, maxDets.
    per_class = {}
    for k, cat in enumerate(ev.params.catIds):
        precision = ev.eval["precision"][:, :, k, 0, -1]
        valid = precision[precision >= 0]
        if valid.size:
            per_class[names[cat]] = float(valid.mean())
    signature = diagnose(gt, predictions, harness)
    positions = {"mAP50_95": 0, "mAP50": 1, "AP_small": 3, "AP_medium": 4, "AP_large": 5}
    # COCO uses -1 for a stratum without GT. The report uses zero for empty strata.
    metrics = {key: max(0.0, float(ev.stats[i])) for key, i in positions.items()}
    metrics["F1_op"] = signature.pop("F1_op")
    return {"metrics": metrics, "per_class_ap": per_class, **signature}


def _ordered_events(entries, counts):
    """Sort each class once. Keep COCO's stable ordering when scores tie."""
    scores = np.concatenate([e["dtScores"] for e in entries])
    ids = np.repeat(np.arange(len(entries)), [len(e["dtScores"]) for e in entries])
    order = np.argsort(-scores, kind="stable")
    # Two equal-scoring boxes from one image must repeat AB,AB rather than AA,BB.
    # Only these tie groups require explicit copies. Other boxes keep a multiplicity.
    ties = (np.diff(scores[order]) == 0) & (np.diff(ids[order]) == 0)
    if ties.any():
        edges = np.r_[0, np.flatnonzero(~ties) + 1, order.size]
        widths = np.diff(edges)
        group_images = ids[order[edges[:-1]]]
        copies = np.where(widths > 1, counts.max(axis=1)[group_images], 1)
        lengths = widths * copies
        group = np.repeat(np.arange(widths.size), lengths)
        offset = np.arange(group.size) - (lengths.cumsum() - lengths)[group]
        order = order[edges[group] + offset % widths[group]]
        weights = counts[ids[order]]
        tied = widths[group] > 1
        weights[tied] = weights[tied] > (offset[tied] // widths[group[tied]])[:, None]
    else:
        weights = counts[ids[order]]
    hits = np.concatenate([e["dtMatches"] for e in entries], axis=1)[:, order] > 0
    ignore = np.concatenate([e["dtIgnore"] for e in entries], axis=1)[:, order]
    return weights, hits & ~ignore, ignore


def _resampled_ap(ev, counts):
    """Accumulate COCO AP for columns of image multiplicities, including duplicates."""
    params = ev.params
    n_images = len(params.imgIds)
    sums = np.zeros(counts.shape[1])
    n_classes = np.zeros_like(sums)
    for start in range(0, len(ev.evalImgs), n_images):
        rows = ev.evalImgs[start:start + n_images]
        ids = [i for i, e in enumerate(rows) if e is not None]
        entries = [rows[i] for i in ids]
        positives = np.array([(e["gtIgnore"] == 0).sum() for e in entries], dtype=int)
        if not positives.sum():
            continue
        gt_counts = positives @ counts[ids]
        n_classes += gt_counts > 0
        weights, hits, ignore = _ordered_events(entries, counts[ids])
        ranks = weights.cumsum(axis=0, dtype=np.int32)
        for hit, ignored in zip(hits, ignore):
            if not hit.any():
                continue
            rank = ranks[hit]
            if ignored.any():
                rank -= (weights * ignored[:, None]).cumsum(axis=0, dtype=np.int32)[hit]
            tp = weights[hit].cumsum(axis=0, dtype=np.int32)
            # Precision can reach a new maximum only at a TP. For repeated TPs
            # only the last copy is needed for the interpolated precision envelope.
            precision = tp / (rank + np.spacing(1))
            envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
            recall = tp / np.maximum(gt_counts, 1)
            bins = np.searchsorted(params.recThrs, recall, side="right")
            gains = np.diff(bins, axis=0, prepend=0)
            sums += (gains * envelope).sum(axis=0)
    scale = len(params.iouThrs) * len(params.recThrs)
    return np.divide(sums, n_classes * scale, out=np.full_like(sums, np.nan), where=n_classes > 0)


def paired_bootstrap(gt, before_preds, after_preds, n=1000, seed=42):
    """Percentile CI for after minus before, with shared image draws and fixed models.

    Sort image IDs as COCOeval does. The first column scores the original sample.
    Resamples with no non-crowd GT have undefined AP and are excluded.
    """
    size = len(gt["images"])
    if n < 1 or not size:
        raise ValueError("Bootstrap requires at least one image and one resample")
    rng = np.random.default_rng(seed)
    counts = np.ones((size, n + 1), dtype=np.int32)
    counts[:, 1:] = rng.multinomial(size, np.full(size, 1 / size), size=n).T

    def score(preds):
        ev = _match(gt, preds, all_sizes=False)
        # Bound peak memory for high-frequency classes on large splits.
        return np.concatenate([_resampled_ap(ev, counts[:, i:i + 128])
                               for i in range(0, n + 1, 128)])

    diffs = score(after_preds) - score(before_preds)
    draws = diffs[1:][np.isfinite(diffs[1:])]
    if not draws.size:
        raise ValueError("No bootstrap sample with non-crowd ground truth")
    return {"n": n, "seed": seed, "valid_draws": int(draws.size), "delta": float(diffs[0]),
            "mean_delta": float(draws.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}
