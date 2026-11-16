import math

import torch
import torch.nn as nn

from src.part1.layers import apply_rope, rope_frequencies


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0, rope_base=10000.0, block_size=512):
        super().__init__()
        self.block_size = block_size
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
        outputs = []
        for start in range(0, length, self.block_size):
            end = min(start + self.block_size, length)
            mask = torch.ones(end - start, end, dtype=torch.bool, device=x.device).triu(start + 1)
            outputs.append(self._attend(q[:, :, start:end], k[:, :, :end], v[:, :, :end], mask))
        return self._merge(torch.cat(outputs, dim=2))

    def init_state(self, batch, device, dtype):
        empty = torch.zeros(batch, self.n_heads, 256, self.head_dim, device=device, dtype=dtype)
        return empty, empty.clone(), 0

    def step(self, x, state):
        k_cache, v_cache, length = state
        if length == k_cache.shape[2]:
            k_cache = torch.cat([k_cache, torch.zeros_like(k_cache)], dim=2)
            v_cache = torch.cat([v_cache, torch.zeros_like(v_cache)], dim=2)
        q, k, v = self._split(x.unsqueeze(1))
        q, k = self._rotate(q, k, torch.tensor([length], device=x.device))
        k_cache[:, :, length] = k[:, :, 0].to(k_cache.dtype)
        v_cache[:, :, length] = v[:, :, 0].to(v_cache.dtype)
        keys, values = k_cache[:, :, : length + 1], v_cache[:, :, : length + 1]
        y = self._merge(self._attend(q, keys.to(q.dtype), values.to(q.dtype), None))
        return y.squeeze(1), (k_cache, v_cache, length + 1)

    def recurrence_flops_per_token(self, seq_len):
        return 0
