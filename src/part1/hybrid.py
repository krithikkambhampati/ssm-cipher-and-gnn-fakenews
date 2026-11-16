import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.part1.layers import CausalDepthwiseConv, RMSNorm, SwiGLU

LAYER_CODES = {"M": "mamba", "D": "deltanet"}


def hybrid_inclusive_scan(a, b):
    length = a.shape[1]
    offset = 1
    while offset < length:
        b = torch.cat([b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]], dim=1)
        a = torch.cat([a[:, :offset], a[:, offset:] * a[:, :-offset]], dim=1)
        offset *= 2
    return b


class HybridLinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        with torch.no_grad():
            h = hybrid_inclusive_scan(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        a_next = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1)
        grad_b = hybrid_inclusive_scan(a_next.flip(1), grad_h.flip(1)).flip(1)
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        return grad_b * h_prev, grad_b


def hybrid_selective_scan(u, delta, A, B, C, D, backend="torch"):
    if backend == "triton" and u.is_cuda:
        from src.part1.triton_scan import selective_scan_triton

        return selective_scan_triton(u, delta, A, B, C, D)
    decay = torch.exp(delta.unsqueeze(-1) * A)
    drive = (delta * u).unsqueeze(-1) * B.unsqueeze(2)
    h = HybridLinearRecurrence.apply(decay.contiguous(), drive.contiguous())
    return (h * C.unsqueeze(2)).sum(-1) + u * D


class HybridMambaMixer(nn.Module):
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
        y = hybrid_selective_scan(u.float(), delta, A, B, C, self.D.float(), self.scan).to(x.dtype)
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


def hybrid_chunk_delta_rule(q, k, v, beta, chunk_size):
    batch, heads, length, _ = q.shape
    d_v = v.shape[-1]
    pad = (-length) % chunk_size
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        beta = F.pad(beta, (0, pad))
    n_chunks = (length + pad) // chunk_size
    q, k, v = (t.reshape(batch, heads, n_chunks, chunk_size, -1) for t in (q, k, v))
    beta = beta.reshape(batch, heads, n_chunks, chunk_size, 1)
    k_beta, v_beta = k * beta, v * beta
    eye = torch.eye(chunk_size, device=q.device, dtype=q.dtype)
    system = eye + (k_beta @ k.transpose(-1, -2)).tril(-1)
    w = torch.linalg.solve_triangular(system, k_beta, upper=False, unitriangular=True)
    u = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    causal = torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool).tril()
    state = q.new_zeros(batch, heads, k.shape[-1], d_v)
    outputs = []
    for i in range(n_chunks):
        q_i, k_i = q[:, :, i], k[:, :, i]
        u_i = u[:, :, i] - w[:, :, i] @ state
        scores = (q_i @ k_i.transpose(-1, -2)).masked_fill(~causal, 0.0)
        outputs.append(q_i @ state + scores @ u_i)
        state = state + k_i.transpose(-1, -2) @ u_i
    return torch.stack(outputs, dim=2).reshape(batch, heads, -1, d_v)[:, :, :length]


def hybrid_delta_rule_step(q, k, v, beta, state):
    u = beta.unsqueeze(-1) * (v - (k.unsqueeze(-2) @ state).squeeze(-2))
    state = state + k.unsqueeze(-1) @ u.unsqueeze(-2)
    return (q.unsqueeze(-2) @ state).squeeze(-2), state


class HybridDeltaNetMixer(nn.Module):
    def __init__(self, d_model, n_heads, d_conv=4, chunk_size=64):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.b_proj = nn.Linear(d_model, n_heads, bias=False)
        self.q_conv = CausalDepthwiseConv(d_model, d_conv)
        self.k_conv = CausalDepthwiseConv(d_model, d_conv)
        self.v_conv = CausalDepthwiseConv(d_model, d_conv)
        self.o_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def _heads(self, x):
        return x.view(*x.shape[:-1], self.n_heads, self.head_dim)

    def _prepare(self, q, k, v, x):
        q = F.normalize(self._heads(F.silu(q)).float(), dim=-1) * self.head_dim ** -0.5
        k = F.normalize(self._heads(F.silu(k)).float(), dim=-1)
        v = self._heads(F.silu(v)).float()
        beta = torch.sigmoid(self.b_proj(x).float())
        return q, k, v, beta

    def _output(self, o, dtype):
        return self.o_proj(self.o_norm(o).to(dtype).flatten(-2))

    def forward(self, x):
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = self.v_conv(self.v_proj(x))
        q, k, v, beta = self._prepare(q, k, v, x)
        with torch.autocast(x.device.type, enabled=False):
            o = hybrid_chunk_delta_rule(*(t.transpose(1, 2) for t in (q, k, v)), beta.transpose(1, 2), self.chunk_size)
        return self._output(o.transpose(1, 2), x.dtype)

    def init_state(self, batch, device, dtype):
        convs = tuple(c.init_state(batch, device, torch.float32) for c in (self.q_conv, self.k_conv, self.v_conv))
        memory = torch.zeros(batch, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32)
        return convs, memory

    def step(self, x, state):
        (q_state, k_state, v_state), memory = state
        q, q_state = self.q_conv.step(self.q_proj(x), q_state)
        k, k_state = self.k_conv.step(self.k_proj(x), k_state)
        v, v_state = self.v_conv.step(self.v_proj(x), v_state)
        q, k, v, beta = self._prepare(q, k, v, x)
        o, memory = hybrid_delta_rule_step(q, k, v, beta, memory)
        return self._output(o, x.dtype), ((q_state, k_state, v_state), memory)

    def recurrence_flops_per_token(self, seq_len):
        chunk = min(self.chunk_size, max(seq_len, 1))
        return self.n_heads * 2 * chunk * 2 * self.head_dim


class HybridBlock(nn.Module):
    def __init__(self, mixer, d_model, mlp_hidden, dropout):
        super().__init__()
        self.mixer_norm = RMSNorm(d_model)
        self.mixer = mixer
        self.mlp_norm = RMSNorm(d_model) if mlp_hidden else None
        self.mlp = SwiGLU(d_model, mlp_hidden, dropout) if mlp_hidden else None
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.mixer(self.mixer_norm(x)))
        if self.mlp is not None:
            x = x + self.mlp(self.mlp_norm(x))
        return x

    def init_state(self, batch, device, dtype):
        return self.mixer.init_state(batch, device, dtype)

    def step(self, x, state):
        y, state = self.mixer.step(self.mixer_norm(x), state)
        x = x + y
        if self.mlp is not None:
            x = x + self.mlp(self.mlp_norm(x))
        return x, state


def hybrid_layer(code, cfg):
    d_model, dropout = cfg["d_model"], cfg.get("dropout", 0.0)
    if LAYER_CODES[code] == "mamba":
        mixer = HybridMambaMixer(d_model, cfg.get("d_state", 16), cfg.get("expand", 2), cfg.get("d_conv", 4), cfg.get("dt_rank"), cfg.get("scan", "torch"))
        return HybridBlock(mixer, d_model, 0, dropout)
    mixer = HybridDeltaNetMixer(d_model, cfg["n_heads"], cfg.get("d_conv", 4), cfg.get("chunk_size", 64))
    return HybridBlock(mixer, d_model, cfg["mlp_hidden"], dropout)


class HybridDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d_model, dropout = cfg["d_model"], cfg.get("dropout", 0.0)
        self.cipher_embed = nn.Embedding(cfg["cipher_vocab"], d_model)
        self.prev_embed = nn.Embedding(cfg["plain_vocab"], d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(self.build_blocks(cfg))
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, cfg["plain_vocab"], bias=False)
        for embedding in (self.cipher_embed, self.prev_embed):
            nn.init.normal_(embedding.weight, std=0.02)

    def build_blocks(self, cfg):
        pattern = cfg["pattern"].replace(" ", "").upper()
        if not pattern or set(pattern) - set(LAYER_CODES):
            raise ValueError(f"invalid hybrid pattern {cfg['pattern']!r}")
        return [hybrid_layer(code, cfg) for code in pattern]

    def _embed(self, cipher, prev):
        return self.embed_dropout(self.cipher_embed(cipher) + self.prev_embed(prev))

    def forward(self, cipher, prev):
        x = self._embed(cipher, prev)
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.training and self.cfg.get("checkpoint", False) else block(x)
        return self.head(self.norm(x))

    def init_state(self, batch, device, dtype=torch.float32):
        return [block.init_state(batch, device, dtype) for block in self.blocks]

    def step(self, cipher_t, prev_t, states):
        x = self._embed(cipher_t, prev_t)
        new_states = []
        for block, state in zip(self.blocks, states):
            x, state = block.step(x, state)
            new_states.append(state)
        return self.head(self.norm(x)), new_states

    @torch.no_grad()
    def greedy_decode(self, cipher, bos_id, allowed):
        batch, length = cipher.shape
        states = self.init_state(batch, cipher.device)
        prev = torch.full((batch,), bos_id, dtype=torch.long, device=cipher.device)
        blocked = torch.ones(self.cfg["plain_vocab"], dtype=torch.bool, device=cipher.device)
        blocked[allowed] = False
        outputs = []
        for t in range(length):
            logits, states = self.step(cipher[:, t], prev, states)
            prev = logits.float().masked_fill(blocked, float("-inf")).argmax(-1)
            outputs.append(prev)
        return torch.stack(outputs, dim=1)

    def recurrence_flops_per_token(self, seq_len):
        return sum(block.mixer.recurrence_flops_per_token(seq_len) for block in self.blocks)
