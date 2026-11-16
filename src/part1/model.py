import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.part1.deltanet import DeltaNetMixer
from src.part1.layers import RMSNorm, SwiGLU
from src.part1.mamba import MambaMixer
from src.part1.transformer import CausalSelfAttention


class Block(nn.Module):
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


def build_mixer(kind, cfg):
    d_model = cfg["d_model"]
    if kind == "transformer":
        return CausalSelfAttention(d_model, cfg["n_heads"], cfg.get("dropout", 0.0), cfg.get("rope_base", 10000.0), cfg.get("attn_block", 512))
    if kind == "mamba":
        return MambaMixer(d_model, cfg.get("d_state", 16), cfg.get("expand", 2), cfg.get("d_conv", 4), cfg.get("dt_rank"), cfg.get("scan", "torch"))
    if kind == "deltanet":
        return DeltaNetMixer(d_model, cfg["n_heads"], cfg.get("d_conv", 4), cfg.get("chunk_size", 64))
    raise ValueError(kind)


def mlp_hidden_for(kind, cfg):
    return 0 if kind == "mamba" else cfg.get("mlp_hidden", 0)


class CipherDecoder(nn.Module):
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
        kind = cfg["arch"]
        return [Block(build_mixer(kind, cfg), cfg["d_model"], mlp_hidden_for(kind, cfg), cfg.get("dropout", 0.0)) for _ in range(cfg["n_layers"])]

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
