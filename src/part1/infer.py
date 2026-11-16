import argparse
import json
import time

import torch

from src.common import ROOT, get_device, load_config, load_env, write_json
from src.part1.data import load_split
from src.part1.inference import decode_rows, load_checkpoint, resolve_model_dir, write_predictions
from src.part1.metrics import decryption_metrics

ALIASES = {"combo": "hybrid"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "part1" / "infer.yaml"))
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--model", choices=["transformer", "mamba", "deltanet", "hybrid", "combo"])
    parser.add_argument("--source", choices=["hub", "local"])
    parser.add_argument("--max-lines", type=int)
    return parser.parse_args()


def run_heldout(cfg, arch, source, device, max_lines):
    model, meta = load_checkpoint(resolve_model_dir(arch, source, ROOT, cfg["hub_repo"], cfg["models"][arch]), device)
    heldout_dir = ROOT / cfg["heldout_dir"]
    rows, _ = load_split(heldout_dir, meta["data"]["noise_chars"], require_plain=False, max_lines=max_lines)
    predictions = decode_rows(model, meta, rows, device, cfg["decode_batch_tokens"])
    out_path = ROOT / "output" / "part1" / f"heldout_result_{cfg['roll_number']}.jsonl"
    write_predictions(out_path, rows, predictions)
    scored = [(p, r[2]) for p, r in zip(predictions, rows) if r[2] is not None]
    if scored:
        metrics = decryption_metrics(*map(list, zip(*scored)))
        write_json(ROOT / "results" / "part1" / f"heldout_{arch}.json", metrics)
        print(json.dumps(metrics, indent=2))
    print(f"wrote {out_path} ({len(rows)} lines, model={arch})")


def run_eval(cfg, archs, source, device, max_lines):
    summary = {}
    for arch in archs:
        model, meta = load_checkpoint(resolve_model_dir(arch, source, ROOT, cfg["hub_repo"], cfg["models"][arch]), device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        summary[arch] = {}
        for split in cfg["splits"]:
            rows, skipped = load_split(ROOT / "data" / "part1" / split, meta["data"]["noise_chars"], True, max_lines)
            start = time.time()
            predictions = decode_rows(model, meta, rows, device, cfg["decode_batch_tokens"])
            metrics = decryption_metrics(predictions, [r[2] for r in rows])
            metrics.update(skipped_misaligned=skipped, decode_seconds=time.time() - start)
            write_predictions(ROOT / "output" / "part1" / arch / f"{split}_decrypt.jsonl", rows, predictions)
            if arch == cfg["primary"]:
                write_predictions(ROOT / "output" / "part1" / f"{split}_decrypt.jsonl", rows, predictions)
            summary[arch][split] = metrics
            print(arch, split, json.dumps(metrics), flush=True)
        if device.type == "cuda":
            summary[arch]["inference_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        del model
    write_json(ROOT / "results" / "part1" / "eval_summary.json", summary)


def main():
    args = parse_args()
    load_env()
    cfg = load_config(args.config)
    device = get_device()
    source = args.source or cfg["source"]
    chosen = [ALIASES.get(m, m) for m in ([args.model] if args.model else args.models or [])]
    if args.heldout:
        run_heldout(cfg, (chosen or [cfg["primary"]])[0], source, device, args.max_lines)
    else:
        run_eval(cfg, chosen or list(cfg["models"]), source, device, args.max_lines)


if __name__ == "__main__":
    main()
