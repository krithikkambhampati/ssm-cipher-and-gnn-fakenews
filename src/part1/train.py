import argparse
import json
import math
import resource
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from src.common import ROOT, count_parameters, get_device, init_wandb, load_config, load_env, push_folder_to_hub, seed_everything, write_json
from src.part1.data import CIPHER_CHARS, PLAIN_CHARS, EncodedCorpus, SegmentBatcher, Vocab, load_split
from src.part1.inference import build_model, decode_rows, load_checkpoint, save_checkpoint, write_predictions
from src.part1.metrics import count_flops, decryption_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-train-lines", type=int)
    parser.add_argument("--max-eval-lines", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--scan", choices=["torch", "triton"])
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--max-mem-gb", type=float)
    return parser.parse_args()


def memory_gb():
    try:
        rel = next(line.split(":", 2)[2].strip() for line in open("/proc/self/cgroup") if line.startswith("0::"))
        return int(open(f"/sys/fs/cgroup{rel}/memory.current").read()) / 2**30
    except (OSError, StopIteration, ValueError):
        pass
    try:
        rel = next(line.split(":", 2)[2].strip() for line in open("/proc/self/cgroup") if ":memory:" in line)
        return int(open(f"/sys/fs/cgroup/memory{rel}/memory.usage_in_bytes").read()) / 2**30
    except (OSError, StopIteration, ValueError):
        return int(open("/proc/self/statm").read().split()[1]) * resource.getpagesize() / 2**30


RESTART_CODE = 3


def build_meta(cfg):
    data = cfg["data"]
    cipher_chars = data.get("cipher_chars", CIPHER_CHARS)
    plain_chars = data.get("plain_chars", PLAIN_CHARS)
    model_cfg = {**cfg["model"], "arch": cfg["arch"], "cipher_vocab": len(Vocab(cipher_chars)), "plain_vocab": len(Vocab(plain_chars))}
    return {
        "arch": cfg["arch"],
        "name": cfg.get("run_name", cfg["arch"]),
        "model": model_cfg,
        "data": {"noise_chars": data["noise_chars"], "max_len": data["max_len"], "segments": data.get("segments", "all")},
        "cipher_chars": cipher_chars,
        "plain_chars": plain_chars,
    }


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim < 2 or getattr(param, "_no_weight_decay", False) or "embed" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def pick_precision(train_cfg, device):
    if device.type != "cuda" or not train_cfg.get("bf16", True):
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    if torch.cuda.get_device_capability(device)[0] >= 7:
        return torch.float16
    return None


def lr_at(step, train_cfg):
    warmup, total, peak = train_cfg["warmup_steps"], train_cfg["max_steps"], train_cfg["lr"]
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    floor = train_cfg.get("min_lr_ratio", 0.1)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def teacher_forced_eval(model, batcher, device, autocast, max_batches=None):
    model.eval()
    loss_sum = correct = total = 0.0
    for i, (cipher, prev, target) in enumerate(batcher):
        if max_batches and i >= max_batches:
            break
        cipher, prev, target = cipher.to(device), prev.to(device), target.to(device)
        with autocast():
            logits = model(cipher, prev)
        mask = target != -100
        loss_sum += F.cross_entropy(logits.float()[mask], target[mask], reduction="sum").item()
        correct += (logits.argmax(-1)[mask] == target[mask]).sum().item()
        total += mask.sum().item()
    model.train()
    return {"loss": loss_sum / max(total, 1), "tf_char_accuracy": correct / max(total, 1)}


def evaluate_split(model, meta, split, cfg, device, max_lines):
    rows, skipped = load_split(ROOT / cfg["data"]["root"] / split, meta["data"]["noise_chars"], True, max_lines)
    start = time.time()
    predictions = decode_rows(model, meta, rows, device, cfg["eval"].get("decode_batch_tokens", 32768))
    metrics = decryption_metrics(predictions, [r[2] for r in rows])
    metrics.update(skipped_misaligned=skipped, decode_seconds=time.time() - start)
    write_predictions(ROOT / "output" / "part1" / meta["name"] / f"{split}_decrypt.jsonl", rows, predictions)
    return metrics


def main():
    args = parse_args()
    load_env()
    cfg = load_config(args.config)
    if args.scan:
        cfg["model"]["scan"] = args.scan
    train_cfg = cfg["train"]
    if args.max_steps:
        train_cfg["max_steps"] = args.max_steps
        train_cfg["warmup_steps"] = min(train_cfg["warmup_steps"], max(1, args.max_steps // 10))
        train_cfg["eval_every"] = min(train_cfg["eval_every"], args.max_steps)
    seed_everything(cfg.get("seed", 0))
    device = get_device()
    meta = build_meta(cfg)
    cipher_vocab, plain_vocab = Vocab(meta["cipher_chars"]), Vocab(meta["plain_chars"])
    data_root = ROOT / cfg["data"]["root"]
    noise, max_len = meta["data"]["noise_chars"], meta["data"]["max_len"]
    prefix_only = meta["data"]["segments"] == "prefix"
    max_lines = args.max_train_lines or cfg["data"].get("max_train_lines")
    cache = data_root / "cache" / f"train_{max_lines or 'all'}_{(data_root / 'train' / 'cipher.jsonl').stat().st_size}.npz"
    train_corpus = EncodedCorpus.cached(cache, lambda: load_split(data_root / "train", noise, True, max_lines)[0], cipher_vocab, plain_vocab)
    val_corpus = EncodedCorpus.build(load_split(data_root / "validation", noise, True)[0], cipher_vocab, plain_vocab)
    micro_tokens = train_cfg.get("micro_batch_tokens") or train_cfg["batch_tokens"]
    accum = max(1, train_cfg["batch_tokens"] // micro_tokens)
    train_batches = SegmentBatcher(train_corpus, max_len, micro_tokens, True, cfg.get("seed", 0), prefix_only=prefix_only)
    val_batches = SegmentBatcher(val_corpus, max_len, micro_tokens, False, prefix_only=prefix_only)

    model = build_model(meta["model"]).to(device)
    n_params = count_parameters(model)
    flops = count_flops(model, max_len, device)
    forward = torch.compile(model) if train_cfg.get("compile", False) else model
    optimizer = torch.optim.AdamW(param_groups(model, train_cfg["weight_decay"]), lr=train_cfg["lr"], betas=(0.9, 0.95), fused=device.type == "cuda")
    amp_dtype = pick_precision(train_cfg, device)
    autocast = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if amp_dtype is not None else nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    ckpt_dir = ROOT / "models" / "part1" / meta["name"]
    resume_path = ckpt_dir / "resume.pt"
    best_loss, tokens_seen, first_step, consumed, prior_seconds, run_id = float("inf"), 0, 0, 0, 0.0, None
    if resume_path.exists() and not args.fresh:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best_loss, tokens_seen, first_step, consumed = state["best_loss"], state["tokens_seen"], state["step"], state["consumed"]
        prior_seconds, run_id = state["train_seconds"], state.get("wandb_id")
        torch.set_rng_state(state["rng_cpu"])
        if device.type == "cuda" and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(state["rng_cuda"])
        print(f"resumed from step {first_step}", flush=True)

    run = init_wandb(cfg["wandb"]["enabled"] and not args.no_wandb, cfg["wandb"]["project"], meta["name"], {**cfg, "params": n_params, **flops}, run_id=run_id)
    print(f"{meta['name']}: {n_params} params, {flops['forward_flops_per_token']:.3e} FLOPs/token, {int(train_corpus.lengths.sum())} train chars, precision {amp_dtype}, accum {accum}", flush=True)

    def save_resume(next_step):
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": next_step,
            "consumed": consumed,
            "best_loss": best_loss,
            "tokens_seen": tokens_seen,
            "train_seconds": time.time() - start,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            "wandb_id": run.id if run else None,
        }
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, resume_path.with_suffix(".tmp"))
        resume_path.with_suffix(".tmp").replace(resume_path)

    start = time.time() - prior_seconds
    stream = train_batches.forever(skip=consumed)
    model.train()
    for step in range(first_step, train_cfg["max_steps"]):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, train_cfg)
        micro = [next(stream) for _ in range(accum)]
        consumed += accum
        step_tokens = sum(int((target != -100).sum()) for _, _, target in micro)
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for cipher, prev, target in micro:
            cipher, prev, target = cipher.to(device, non_blocking=True), prev.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with autocast():
                logits = forward(cipher, prev)
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), target.view(-1), ignore_index=-100, reduction="sum") / max(step_tokens, 1)
            scaler.scale(loss).backward()
            loss_value += loss.item()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        tokens_seen += step_tokens
        if step % train_cfg["log_every"] == 0:
            elapsed = time.time() - start
            log = {"train/loss": loss_value, "train/lr": optimizer.param_groups[0]["lr"], "train/grad_norm": grad_norm.item(), "train/tokens": tokens_seen, "train/tokens_per_sec": tokens_seen / max(elapsed, 1e-9)}
            log["train/mem_gb"] = memory_gb()
            print(f"step {step} loss {log['train/loss']:.4f} tok/s {log['train/tokens_per_sec']:.0f} mem {log['train/mem_gb']:.1f}GB", flush=True)
            if run:
                run.log(log, step=step)
            if args.max_mem_gb and log["train/mem_gb"] > args.max_mem_gb and step + 1 < train_cfg["max_steps"]:
                save_resume(step + 1)
                print(f"memory {log['train/mem_gb']:.1f}GB above {args.max_mem_gb}GB, saved state at step {step + 1}, restarting", flush=True)
                if run:
                    run.finish()
                raise SystemExit(RESTART_CODE)
        if (step + 1) % train_cfg["eval_every"] == 0 or step + 1 == train_cfg["max_steps"]:
            val = teacher_forced_eval(model, val_batches, device, autocast, train_cfg.get("eval_batches"))
            print(f"step {step + 1} val {val}", flush=True)
            if run:
                run.log({f"val/{k}": v for k, v in val.items()}, step=step)
            if val["loss"] < best_loss:
                best_loss = val["loss"]
                save_checkpoint(ckpt_dir, model, {**meta, "step": step + 1, "val_loss": best_loss})
            save_resume(step + 1)
    train_seconds = time.time() - start

    model, meta = load_checkpoint(ckpt_dir, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    eval_lines = args.max_eval_lines or cfg["eval"].get("max_eval_lines")
    results = {split: evaluate_split(model, meta, split, cfg, device, eval_lines) for split in ("validation", "test")}
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
    summary = {
        "arch": cfg["arch"],
        "name": meta["name"],
        "params": n_params,
        **flops,
        "best_val_loss": best_loss,
        "best_step": meta.get("step"),
        "train_tokens": tokens_seen,
        "train_seconds": train_seconds,
        "inference_peak_gib": peak,
        "results": results,
    }
    write_json(ROOT / "results" / "part1" / f"{meta['name']}.json", summary)
    print(json.dumps(summary, indent=2))
    if run:
        run.log({f"{split}/{k}": v for split, m in results.items() for k, v in m.items()})
        run.summary.update({"params": n_params, "forward_flops_per_token": flops["forward_flops_per_token"], "inference_peak_gib": peak})
        run.finish()
    if args.push:
        try:
            print("pushed", push_folder_to_hub(ckpt_dir, cfg["hub"]["repo"], cfg["hub"]["path"]))
        except Exception as error:
            print(f"push to HuggingFace failed: {error}")


if __name__ == "__main__":
    main()
