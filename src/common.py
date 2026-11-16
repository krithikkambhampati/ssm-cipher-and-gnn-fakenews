import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if value and key not in os.environ:
                os.environ[key] = value
    if os.environ.get("WANDB_KEY") and not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_API_KEY"] = os.environ["WANDB_KEY"]
    if os.environ.get("HUGGINGFACE_KEY") and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_KEY"]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def init_wandb(enabled, project, name, config, group=None, run_id=None):
    if not enabled or not os.environ.get("WANDB_API_KEY"):
        return None
    import wandb

    return wandb.init(
        project=project,
        entity=os.environ.get("WANDB_ENTITY") or None,
        name=name,
        group=group,
        config=config,
        id=run_id,
        resume="allow" if run_id else None,
        reinit="finish_previous",
    )


def hf_repo_id(name):
    return f"{os.environ.get('HF_USER', 'krithik3001')}/{name}"


def push_folder_to_hub(folder, repo_name, path_in_repo):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    repo_id = hf_repo_id(repo_name)
    api.create_repo(repo_id, exist_ok=True, private=False)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, path_in_repo=path_in_repo, ignore_patterns=[".gitkeep", "resume.pt"])
    return f"{repo_id}/{path_in_repo}"


def pull_folder_from_hub(repo_name, subfolder, local_dir):
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=hf_repo_id(repo_name), allow_patterns=[f"{subfolder}/*"], local_dir=str(local_dir), token=os.environ.get("HF_TOKEN"))
    return Path(path) / subfolder
