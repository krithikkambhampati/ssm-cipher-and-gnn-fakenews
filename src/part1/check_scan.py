import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

from src.common import ROOT, load_config, write_json
from src.part1.mamba import selective_scan
from src.part1.train import build_meta
from src.part1.inference import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--d-inner", type=int, default=512)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    return parser.parse_args()


def scan_inputs(batch, length, d_inner, d_state, device):
    u = torch.randn(batch, length, d_inner, device=device)
    delta = F.softplus(torch.randn(batch, length, d_inner, device=device) - 3)
    A = -torch.arange(1, d_state + 1, device=device, dtype=torch.float32).repeat(d_inner, 1)
    B = torch.randn(batch, length, d_state, device=device)
    C = torch.randn(batch, length, d_state, device=device)
    D = torch.ones(d_inner, device=device)
    return [t.requires_grad_() for t in (u, delta, A, B, C, D)]


def relative_error(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp(min=1e-12)).item()


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000, torch.cuda.max_memory_allocated() / 2**30


def check_kernel(args, device):
    inputs = scan_inputs(args.batch, args.length, args.d_inner, args.d_state, device)
    weight = torch.randn(args.batch, args.length, args.d_inner, device=device)
    results = {}
    for backend in ("torch", "triton"):
        for t in inputs:
            t.grad = None
        y = selective_scan(*inputs, backend=backend)
        (y * weight).sum().backward()
        results[backend] = [y.detach()] + [t.grad.detach().clone() for t in inputs]
    names = ["y", "du", "ddelta", "dA", "dB", "dC", "dD"]
    errors = {name: relative_error(tr, ref) for name, tr, ref in zip(names, results["triton"], results["torch"])}

    def step(backend):
        def run():
            for t in inputs:
                t.grad = None
            (selective_scan(*inputs, backend=backend) * weight).sum().backward()
        return run

    timing = {}
    for backend in ("torch", "triton"):
        ms, peak = timed(step(backend), args.iters)
        timing[backend] = {"fwd_bwd_ms": ms, "peak_gib": peak}
    return errors, timing


def check_model(args, device):
    cfg = load_config(ROOT / "config" / "part1" / "mamba.yaml")
    meta = build_meta(cfg)
    torch.manual_seed(0)
    cipher = torch.randint(3, meta["model"]["cipher_vocab"], (args.batch, args.length), device=device)
    target = torch.randint(3, meta["model"]["plain_vocab"], (args.batch, args.length), device=device)
    models, losses = {}, {}
    for backend in ("torch", "triton"):
        torch.manual_seed(0)
        models[backend] = build_model({**meta["model"], "scan": backend, "dropout": 0.0}).to(device)

    def step(backend):
        def run():
            model = models[backend]
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(cipher, target)
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), target.view(-1))
            loss.backward()
            losses[backend] = loss.item()
        return run

    timing = {}
    for backend in ("torch", "triton"):
        ms, peak = timed(step(backend), max(3, args.iters // 4))
        timing[backend] = {"train_step_ms": ms, "peak_gib": peak}
    grad_error = max(
        relative_error(p_t.grad, p_r.grad)
        for p_t, p_r in zip(models["triton"].parameters(), models["torch"].parameters())
    )
    return {"loss_torch": losses["torch"], "loss_triton": losses["triton"], "max_param_grad_rel_error": grad_error}, timing


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is required for the Triton scan check")
    device = torch.device("cuda")
    kernel_errors, kernel_timing = check_kernel(args, device)
    model_check, model_timing = check_model(args, device)
    passed = max(kernel_errors.values()) < args.tolerance and model_check["max_param_grad_rel_error"] < 5e-2
    report = {
        "shape": {"batch": args.batch, "length": args.length, "d_inner": args.d_inner, "d_state": args.d_state},
        "gpu": torch.cuda.get_device_name(),
        "kernel_relative_errors": kernel_errors,
        "kernel_timing": kernel_timing,
        "kernel_speedup": kernel_timing["torch"]["fwd_bwd_ms"] / kernel_timing["triton"]["fwd_bwd_ms"],
        "model_check": model_check,
        "model_timing": model_timing,
        "model_speedup": model_timing["torch"]["train_step_ms"] / model_timing["triton"]["train_step_ms"],
        "passed": passed,
    }
    write_json(ROOT / "results" / "part1" / "triton_scan_check.json", report)
    print(json.dumps(report, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
