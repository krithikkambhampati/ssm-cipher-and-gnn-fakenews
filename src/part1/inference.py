import json
from pathlib import Path

import numpy as np
import torch

from src.common import pull_folder_from_hub
from src.part1.data import BOS, PAD, Vocab
from src.part1.hybrid import HybridDecoder
from src.part1.model import CipherDecoder

MODEL_CLASSES = {"transformer": CipherDecoder, "mamba": CipherDecoder, "deltanet": CipherDecoder, "hybrid": HybridDecoder}


def build_model(model_cfg):
    return MODEL_CLASSES[model_cfg["arch"]](model_cfg)


def save_checkpoint(directory, model, meta):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, directory / "model.pt")
    (directory / "config.json").write_text(json.dumps(meta, indent=2))


def load_checkpoint(directory, device):
    directory = Path(directory)
    meta = json.loads((directory / "config.json").read_text())
    model = build_model(meta["model"])
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), meta


def resolve_model_dir(arch, source, root, repo_name, subfolder):
    if source == "local":
        return Path(root) / "models" / "part1" / arch
    return pull_folder_from_hub(repo_name, subfolder, Path(root) / "models" / "hub")


def decode_rows(model, meta, rows, device, batch_tokens=32768):
    cipher_vocab, plain_vocab = Vocab(meta["cipher_chars"]), Vocab(meta["plain_chars"])
    whole_lines = meta["data"].get("segments", "all") == "prefix"
    max_len = max((len(c) for _, c, _ in rows), default=1) if whole_lines else meta["data"]["max_len"]
    max_len = max(max_len, 1)
    segments = []
    for row, (_, cipher, _) in enumerate(rows):
        encoded = cipher_vocab.encode(cipher)
        for start in range(0, len(encoded), max_len):
            segments.append((row, start, encoded[start : start + max_len]))
    order = sorted(range(len(segments)), key=lambda i: len(segments[i][2]), reverse=True)
    allowed = torch.tensor(plain_vocab.output_ids(), device=device)
    outputs = {}
    i = 0
    while i < len(order):
        longest = len(segments[order[i]][2])
        group = order[i : i + max(1, batch_tokens // max(longest, 1))]
        batch = np.full((len(group), longest), PAD, np.int64)
        for r, g in enumerate(group):
            batch[r, : len(segments[g][2])] = segments[g][2]
        decoded = model.greedy_decode(torch.from_numpy(batch).to(device), BOS, allowed).cpu().numpy()
        for r, g in enumerate(group):
            row, start, piece = segments[g]
            outputs[(row, start)] = plain_vocab.decode(decoded[r, : len(piece)].tolist())
        i += len(group)
    return ["".join(outputs[(row, s)] for s in range(0, len(cipher), max_len)) for row, (_, cipher, _) in enumerate(rows)]


def write_predictions(path, rows, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for (idx, _, _), text in zip(rows, predictions):
            f.write(json.dumps({"id": idx, "text": text}) + "\n")
