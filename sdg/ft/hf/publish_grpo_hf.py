#!/usr/bin/env python3
"""Publish the GRPO (RAG) model to the Hugging Face Hub and point the SFT model card at it.

Usage: publish_grpo_hf.py --model-repo NS/NAME --sft-repo NS/NAME --dataset-repo NS/NAME [--model-dir DIR] [--dry-run]
Token: HF_TOKEN env var, or ~/.cache/huggingface/token
"""
import argparse, os
from huggingface_hub import HfApi, hf_hub_download

SDG = "/shared/slinky-slurm-894/home/admin-894/sdg"
ap = argparse.ArgumentParser()
ap.add_argument("--model-repo", required=True)
ap.add_argument("--sft-repo", required=True)
ap.add_argument("--dataset-repo", required=True)
ap.add_argument("--model-dir", default=f"{SDG}/ft/runs/grpo-long/ckpt-200/hf")
ap.add_argument("--private", action="store_true")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

token = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
api = HfApi(token=token)
print("authenticated as:", api.whoami()["name"])

here = os.path.dirname(os.path.abspath(__file__))
card = (open(f"{here}/MODEL_CARD_GRPO.md").read().replace("{{MODEL_REPO}}", args.model_repo)
        .replace("{{SFT_REPO}}", args.sft_repo).replace("{{DATASET_REPO}}", args.dataset_repo))
open(f"{args.model_dir}/README.md", "w").write(card)
print("model files:", sorted(os.listdir(args.model_dir)))

# note on the SFT card pointing to the RAG/GRPO model (inserted once, after the title)
sft_card = open(hf_hub_download(args.sft_repo, "README.md", token=token)).read()
note = (f"> **Newer, RAG version:** [{args.model_repo}](https://huggingface.co/{args.model_repo}) was further trained "
        "with GRPO to answer from retrieved documentation excerpts. With retrieval it scores 4.44 / 5 "
        "(83.7% scored 4–5) on the same held-out questions.\n\n")
if args.model_repo not in sft_card:
    i = sft_card.index("\n", sft_card.index("\n# ")+1) + 1
    sft_card = sft_card[:i] + "\n" + note + sft_card[i:].lstrip("\n")
    print("SFT card: note added")

if args.dry_run:
    print("dry run: nothing uploaded"); raise SystemExit

api.create_repo(args.model_repo, private=args.private, exist_ok=True)
api.upload_folder(repo_id=args.model_repo, folder_path=args.model_dir,
                  commit_message="Upload E2E Cloud docs assistant (RAG + GRPO, step 200)")
print(f"uploaded model: https://huggingface.co/{args.model_repo}")
api.upload_file(path_or_fileobj=sft_card.encode(), path_in_repo="README.md", repo_id=args.sft_repo,
                commit_message="Link the RAG + GRPO version")
print(f"updated card: https://huggingface.co/{args.sft_repo}")
