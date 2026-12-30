"""Constrained one-token decoding. The local LM ranks legal, testable edits."""
from math import exp
import random
from string import ascii_uppercase

from .harness import apply_patch

GROUPS = ("full", "no_feedback", "random", "no_memory", "imgsz", "tta", "nms", "rules")
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


def menu(h, group):
    """A common, finite action space. Each entry is a patch, never executable code."""
    items = []

    def change(slot, key, values, description):
        if group in GROUPS[4:] and group != slot:
            return
        a, b = key.split(".")
        for v in values:
            if h[a][b] != v:
                op = {"op": "set", "path": key, "value": v}
                items.append((f"{description}={v}", [op]))

    change("imgsz", "preprocess.imgsz", [640, 800, 960, 1280], "resolution")
    change("tta", "inference.tta_hflip", [True, False], "horizontal flip TTA")
    change("tta", "inference.tta_scales",
           [[640], [640, 800], [640, 1024], [640, 800, 1024]], "TTA sizes")
    change("nms", "postprocess.iou", [.4, .5, .55, .6, .65, .7, .75, .8], "NMS IoU")
    change("nms", "postprocess.agnostic_nms", [True, False], "class-agnostic NMS")
    change("nms", "inference.max_det", [100, 300], "max detections")
    if group not in GROUPS[4:] or group == "rules":
        for cond in [{"area_lt": 16}, {"aspect_ratio_gt": 10},
                     {"class": "car", "area_lt": 64}, {"class": "person", "area_lt": 64}]:
            rule = {"when": cond, "then": "drop"}
            if rule not in h["rules"] and len(h["rules"]) < 10:
                items.append((f"drop {cond}", [{"op": "add_rule", "value": rule}]))
    return items


def build_request(group, h, sig, history, seed, step):
    choices = menu(h, group)
    memory = [] if group == "no_memory" else history[-5:]
    # Skip recently tried actions when possible. History is shared with random search.
    unexplored = [i for i in choices if i[0] not in {a["edit"] for a in memory}]
    choices = unexplored or choices
    rng = random.Random(10000 * seed + step)
    rng.shuffle(choices)
    options = {k: {"edit": name, "ops": ops} for k, (name, ops) in zip(ascii_uppercase, choices)}
    if group == "random":
        return {"options": options, "history": memory}
    pre, inf, post = (h[k] for k in ("preprocess", "inference", "postprocess"))
    lines = [
        "Optimize COCO box mAP for frozen YOLOv8n. Choose one edit, all others stay fixed.",
        f"Resolution {pre['imgsz']}, flip {inf['tta_hflip']}, TTA {inf['tta_scales']} "
        f"(640 means current resolution), max detections {inf['max_det']}, "
        f"NMS IoU {post['iou']}, class-agnostic {post['agnostic_nms']}, rules {h['rules']}.",
        f"Dev mAP {sig['metrics']['mAP50_95']:.5f}, AP50 {sig['metrics']['mAP50']:.5f}, "
        f"F1 {sig['metrics']['F1_op']:.5f}."
    ]
    if group != "no_feedback":
        f, p = sig["fn"], sig["fp"]
        lines.extend([
            f"Missed {f['total']}, sizes {f['by_size']}, crowded {f['crowded']}, "
            f"near misses {f['near_miss_count']}, most missed {f['top_classes'][:3]}.",
            f"False positives {p['total']}, background {p['background']}, duplicates "
            f"{p['duplicate']}, confusion {p['class_confusion']}, localization {p['localization']}."
        ])
    for a in memory:
        lines.append(f"Tried {a['edit']}, delta mAP {a['delta']:+.5f}, accepted {a['accepted']}.")
    lines.append("Higher resolution can help small objects. TTA can improve recall. "
                 "Lower NMS IoU reduces duplicates but may suppress crowded objects.")
    lines += [f"{k}. {v['edit']}" for k, v in options.items()]
    lines.append("Which option will improve mAP most? Reply with one letter only.")
    return {"prompt": "\n".join(lines), "options": options, "history": memory}


class LocalLM:
    def __init__(self, directory="data/qwen"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.bfloat16).eval()
        # Quantize one layer at a time to keep CPU memory bounded. YOLO is not quantized.
        for layer in self.lm.model.layers:
            torch.ao.quantization.quantize_dynamic(layer.float(), {torch.nn.Linear},
                                                  dtype=torch.qint8, inplace=True)
        self.lm.model.norm.float()

    def score(self, request):
        import torch
        t = self.tokenizer
        prompt = t.apply_chat_template([{"role": "user", "content": request["prompt"]}],
                                       tokenize=False, add_generation_prompt=True)
        ids = t.encode(prompt, return_tensors="pt")
        letters = list(request["options"])
        tokens = [t.encode(k, add_special_tokens=False) for k in letters]
        if not all(len(x) == 1 for x in tokens):
            raise ValueError("Expected single-token option labels")
        with torch.inference_mode():
            network = self.lm.model
            state = network(inputs_embeds=network.embed_tokens(ids).float(),
                            use_cache=False).last_hidden_state[0, -1]
            logits = self.lm.lm_head.weight[[x[0] for x in tokens]].float() @ state
        return {"model": QWEN, "tokens": ids.shape[1], "logits": dict(zip(letters, logits.tolist()))}


def decode(group, request, response, temperature, seed, step):
    options = request["options"]
    rng = random.Random(seed * 10000 + step + 1000000)
    if group == "random":
        key = rng.choice(list(options))
    else:
        scores = response["logits"]
        if list(scores) != list(options):
            raise ValueError("Invalid constrained response")
        key = max(scores, key=scores.get)
        if temperature > 0:
            weights = [exp((s - scores[key]) / temperature) for s in scores.values()]
            key = rng.choices(list(options), weights=weights)[0]
    return key, options[key]


def proposal(group, h, sig, history, seed, step, temperature, lm):
    request = build_request(group, h, sig, history, seed, step)
    if not request["options"]:
        return None
    response = {} if group == "random" else lm.score(request)
    key, edit = decode(group, request, response, temperature, seed, step)
    candidate = apply_patch(h, edit["ops"])
    return candidate, {"request": request, "response": response, "choice": key, **edit}
