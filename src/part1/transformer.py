import math

import torch
import torch.nn as nn

from src.part1.layers import apply_rope, rope_frequencies


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0, rope_base=10000.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def _split(self, x):
        batch, length, _ = x.shape
        return self.qkv(x).view(batch, length, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)

    def _rotate(self, q, k, positions):
        cos, sin = rope_frequencies(self.head_dim, positions, self.rope_base)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin)

    def _attend(self, q, k, v, mask):
        scores = (q @ k.transpose(-1, -2)).float() / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        weights = self.attn_dropout(torch.softmax(scores, dim=-1)).to(v.dtype)
        return weights @ v

    def _merge(self, x):
        batch, _, length, _ = x.shape
        return self.out(x.transpose(1, 2).reshape(batch, length, -1))

    def forward(self, x):
        length = x.shape[1]
        q, k, v = self._split(x)
        q, k = self._rotate(q, k, torch.arange(length, device=x.device))
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        return self._merge(self._attend(q, k, v, mask))

    def init_state(self, batch, device, dtype):
        empty = torch.zeros(batch, self.n_heads, 0, self.head_dim, device=device, dtype=dtype)
        return empty, empty.clone()

    def step(self, x, state):
        k_cache, v_cache = state
        q, k, v = self._split(x.unsqueeze(1))
        q, k = self._rotate(q, k, torch.tensor([k_cache.shape[2]], device=x.device))
        k_cache = torch.cat([k_cache, k.to(k_cache.dtype)], dim=2)
        v_cache = torch.cat([v_cache, v.to(v_cache.dtype)], dim=2)
        y = self._merge(self._attend(q, k_cache.to(q.dtype), v_cache.to(q.dtype), None))
        return y.squeeze(1), (k_cache, v_cache)

    def recurrence_flops_per_token(self, seq_len):
        return 0
