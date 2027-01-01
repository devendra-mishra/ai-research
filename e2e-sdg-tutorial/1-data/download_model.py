import os, sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]; dest = sys.argv[2]
p = snapshot_download(repo, local_dir=dest, max_workers=16)
print("done", p)
