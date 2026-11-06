from src.part1.deltanet import DeltaNetMixer
from src.part1.mamba import MambaMixer
from src.part1.model import Block, CipherDecoder

LAYER_CODES = {"M": "mamba", "D": "deltanet"}


def hybrid_layer(code, cfg):
    d_model, dropout = cfg["d_model"], cfg.get("dropout", 0.0)
    if LAYER_CODES[code] == "mamba":
        mixer = MambaMixer(d_model, cfg.get("d_state", 16), cfg.get("expand", 2), cfg.get("d_conv", 4), cfg.get("dt_rank"), cfg.get("scan", "torch"))
        return Block(mixer, d_model, 0, dropout)
    mixer = DeltaNetMixer(d_model, cfg["n_heads"], cfg.get("d_conv", 4), cfg.get("chunk_size", 64))
    return Block(mixer, d_model, cfg["mlp_hidden"], dropout)


class HybridDecoder(CipherDecoder):
    def build_blocks(self, cfg):
        pattern = cfg["pattern"].replace(" ", "").upper()
        if not pattern or set(pattern) - set(LAYER_CODES):
            raise ValueError(f"invalid hybrid pattern {cfg['pattern']!r}")
        return [hybrid_layer(code, cfg) for code in pattern]
