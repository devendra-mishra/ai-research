#!/usr/bin/env python3
"""Publish the fine-tuned model and the Q&A dataset to the Hugging Face Hub.

Usage: publish_hf.py --model-repo NS/NAME --dataset-repo NS/NAME [--private] [--dry-run]
Token: HF_TOKEN env var, or ~/.cache/huggingface/token
"""
import argparse, json, os, shutil, tempfile
from huggingface_hub import HfApi

SDG = "/shared/slinky-slurm-894/home/admin-894/sdg"
ap = argparse.ArgumentParser()
ap.add_argument("--model-repo", required=True)
ap.add_argument("--dataset-repo", required=True)
ap.add_argument("--model-dir", default=f"{SDG}/ft/runs/qwen3-8b-e2edocs-ep2/hf")
ap.add_argument("--private", action="store_true")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

token = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
api = HfApi(token=token)
print("authenticated as:", api.whoami()["name"])


def card(path):
    return (open(path).read().replace("{{MODEL_REPO}}", args.model_repo)
            .replace("{{DATASET_REPO}}", args.dataset_repo))


here = os.path.dirname(os.path.abspath(__file__))

# ---- dataset: split out/full/train.jsonl into train/test using the held-out ids
eval_ids = {json.loads(l)["id"] for l in open(f"{SDG}/data/eval.jsonl")}
ds_dir = tempfile.mkdtemp()
os.makedirs(f"{ds_dir}/data")
n = {"train": 0, "test": 0}
with open(f"{ds_dir}/data/train.jsonl", "w") as tr, open(f"{ds_dir}/data/test.jsonl", "w") as te:
    for line in open(f"{SDG}/out/full/train.jsonl"):
        split = "test" if json.loads(line)["id"] in eval_ids else "train"
        (te if split == "test" else tr).write(line)
        n[split] += 1
open(f"{ds_dir}/README.md", "w").write(card(f"{here}/DATASET_CARD.md"))
print("dataset rows:", n)

# ---- model: weights + tokenizer + card (skip the backup template)
open(f"{args.model_dir}/README.md", "w").write(card(f"{here}/MODEL_CARD.md"))
print("model files:", sorted(f for f in os.listdir(args.model_dir) if not f.endswith(".orig")))

if args.dry_run:
    print("dry run: nothing uploaded"); raise SystemExit

for repo, rtype, folder, ignore in ((args.dataset_repo, "dataset", ds_dir, None),
                                   (args.model_repo, "model", args.model_dir, ["*.orig"])):
    api.create_repo(repo, repo_type=rtype, private=args.private, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type=rtype, folder_path=folder, ignore_patterns=ignore,
                      commit_message="Upload E2E Cloud docs assistant " + rtype)
    print(f"uploaded {rtype}: https://huggingface.co/{'datasets/' if rtype == 'dataset' else ''}{repo}")
shutil.rmtree(ds_dir)
