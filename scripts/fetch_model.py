import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

repo, revision, directory = sys.argv[1:]
target = Path(directory)
snapshot_download(repo, revision=revision, local_dir=target, max_workers=8)
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
for sibling in info.siblings:
    path = target / sibling.rfilename
    if sibling.size is not None and path.stat().st_size != sibling.size:
        raise RuntimeError(f"Incomplete file: {sibling.rfilename}")
index = target / "model.safetensors.index.json"
if index.exists():
    shards = set(json.loads(index.read_text())["weight_map"].values())
    missing = [name for name in shards if not (target / name).exists()]
    if missing:
        raise RuntimeError(f"Missing shards: {missing}")
(target / ".installed-revision").write_text(revision + "\n")
print(f"Installed {repo}@{revision} ({len(info.siblings)} files) into {target}")
