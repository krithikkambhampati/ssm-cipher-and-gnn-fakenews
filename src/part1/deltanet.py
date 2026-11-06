import torch
import torch.nn as nn
import torch.nn.functional as F

from src.part1.layers import CausalDepthwiseConv, RMSNorm


def chunk_delta_rule(q, k, v, beta, chunk_size):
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


def recurrent_delta_rule_step(q, k, v, beta, state):
    u = beta.unsqueeze(-1) * (v - (k.unsqueeze(-2) @ state).squeeze(-2))
    state = state + k.unsqueeze(-1) @ u.unsqueeze(-2)
    return (q.unsqueeze(-2) @ state).squeeze(-2), state


class DeltaNetMixer(nn.Module):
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
            o = chunk_delta_rule(*(t.transpose(1, 2) for t in (q, k, v)), beta.transpose(1, 2), self.chunk_size)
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
        o, memory = recurrent_delta_rule_step(q, k, v, beta, memory)
        return self._output(o, x.dtype), ((q_state, k_state, v_state), memory)

    def recurrence_flops_per_token(self, seq_len):
        chunk = min(self.chunk_size, max(seq_len, 1))
        return self.n_heads * 2 * chunk * 2 * self.head_dim
