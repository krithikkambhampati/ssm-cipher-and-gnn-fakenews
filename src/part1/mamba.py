import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.part1.layers import CausalDepthwiseConv


def inclusive_scan(a, b):
    length = a.shape[1]
    offset = 1
    while offset < length:
        b = torch.cat([b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]], dim=1)
        a = torch.cat([a[:, :offset], a[:, offset:] * a[:, :-offset]], dim=1)
        offset *= 2
    return b


class LinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        with torch.no_grad():
            h = inclusive_scan(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        a_next = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1)
        grad_b = inclusive_scan(a_next.flip(1), grad_h.flip(1)).flip(1)
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        return grad_b * h_prev, grad_b


def selective_scan(u, delta, A, B, C, D, backend="torch"):
    if backend == "triton" and u.is_cuda:
        from src.part1.triton_scan import selective_scan_triton

        return selective_scan_triton(u, delta, A, B, C, D)
    decay = torch.exp(delta.unsqueeze(-1) * A)
    drive = (delta * u).unsqueeze(-1) * B.unsqueeze(2)
    h = LinearRecurrence.apply(decay.contiguous(), drive.contiguous())
    return (h * C.unsqueeze(2)).sum(-1) + u * D


class MambaMixer(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2, d_conv=4, dt_rank=None, scan="torch", dt_min=1e-3, dt_max=1e-1, dt_floor=1e-4):
        super().__init__()
        self.scan = scan
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = dt_rank or math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = CausalDepthwiseConv(self.d_inner, d_conv)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        for p in (self.dt_proj.bias, self.A_log, self.D):
            p._no_weight_decay = True

    def _ssm_params(self, u):
        dt, B, C = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt).float())
        return delta, B.float(), C.float(), -torch.exp(self.A_log.float())

    def forward(self, x):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv(u))
        delta, B, C, A = self._ssm_params(u)
        y = selective_scan(u.float(), delta, A, B, C, self.D.float(), self.scan).to(x.dtype)
        return self.out_proj(y * F.silu(z))

    def init_state(self, batch, device, dtype):
        conv_state = self.conv.init_state(batch, device, torch.float32)
        ssm_state = torch.zeros(batch, self.d_inner, self.d_state, device=device, dtype=torch.float32)
        return conv_state, ssm_state

    def step(self, x, state):
        conv_state, ssm_state = state
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u, conv_state = self.conv.step(u, conv_state)
        u = F.silu(u)
        delta, B, C, A = self._ssm_params(u)
        ssm_state = torch.exp(delta.unsqueeze(-1) * A) * ssm_state + (delta * u.float()).unsqueeze(-1) * B.unsqueeze(1)
        y = (ssm_state * C.unsqueeze(1)).sum(-1) + u.float() * self.D.float()
        return self.out_proj(y.to(x.dtype) * F.silu(z)), (conv_state, ssm_state)

    def recurrence_flops_per_token(self, seq_len):
        return 7 * self.d_inner * self.d_state
