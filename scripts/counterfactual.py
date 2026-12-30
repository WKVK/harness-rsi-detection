"""Controlled dev-only ablation at exactly the states on the observed trajectory."""
import argparse
from pathlib import Path
import torch

from src.common import DATA, file_hash, read, write
from src.loop import history_item
from src.proposer import LocalLM, build_request, decode
from scripts.verify import require


def compare(run, seed):
    manifest = read(run / "manifest.json")
    require(manifest["lm_sha256"] == file_hash(DATA / "qwen/model.safetensors"),
            "Proposer weights changed")
    folder = run / "full" / f"seed{seed}"
    torch.set_num_threads(4)
    lm = LocalLM()
    previous = read(folder / "iter00.json")
    history, records = [], []
    for step in range(1, manifest["rounds"] + 1):
        file = folder / f"iter{step:02}.json"
        if not file.exists() and manifest["patience"]:
            break
        observed = read(file)
        h = read(folder / "snapshots" / f"harness_{step-1:02}.json")
        pair = {}
        for group in ("full", "no_feedback"):
            request = build_request(group, h, previous["current"], history, seed, step)
            require(request["options"] == observed["request"]["options"]
                    and request["history"] == observed["request"]["history"], "Menu or history changed")
            if group == "full":
                require(request == observed["request"], "Not the observed state")
            response = lm.score(request)
            token, edit = decode(group, request, response, observed["temperature"], seed, step)
            pair[group] = dict(choice=token, edit=edit["edit"], logits=response["logits"])
        ref = observed["response"]["logits"]
        max_error = max(abs(v - ref[k]) for k, v in pair["full"]["logits"].items())
        records.append(dict(iteration=step, **pair, max_logit_error=max_error,
                            reproduced=pair["full"]["choice"] == observed["choice"],
                            changed=pair["full"]["choice"] != pair["no_feedback"]["choice"]))
        previous = observed
        history.append(history_item(observed))
    result = dict(seed=seed, observations=len(records),
                  reproduced=sum(x["reproduced"] for x in records),
                  changed=sum(x["changed"] for x in records), pairs=records)
    write(run / "results" / f"counterfactual_seed{seed}.json", result)
    print("Observed choices reproduced:", result["reproduced"], "changed:", result["changed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs/main"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    compare(args.run, args.seed)
