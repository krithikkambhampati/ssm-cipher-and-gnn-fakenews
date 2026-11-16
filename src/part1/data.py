import json
import random
from pathlib import Path

import numpy as np
import torch

PAD, BOS, UNK = 0, 1, 2
SPECIALS = ["<pad>", "<bos>", "<unk>"]
PLAIN_CHARS = " abcdefghijklmnopqrstuvwxyz"
CIPHER_CHARS = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CIPHER_KEYS = ("ciphertext", "cipher", "text")


class Vocab:
    def __init__(self, chars):
        self.chars = list(chars)
        self.itos = SPECIALS + self.chars
        self.table = {ord(ch): i for i, ch in enumerate(self.itos) if i >= len(SPECIALS)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        unknown = set(text) - set(self.chars)
        table = self.table if not unknown else {**self.table, **{ord(ch): UNK for ch in unknown}}
        return np.frombuffer(text.translate(table).encode("latin-1"), dtype=np.uint8)

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i >= len(SPECIALS))

    def output_ids(self):
        return list(range(len(SPECIALS), len(self.itos)))


def read_jsonl(path, keys, limit=None, keep=None):
    rows = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if keep is not None and obj["id"] not in keep:
                continue
            rows[obj["id"]] = next(obj[k] for k in keys if k in obj)
            if limit and len(rows) >= limit:
                break
    return rows


def strip_noise(text, noise_chars):
    return text.translate({ord(ch): None for ch in noise_chars})


def load_split(directory, noise_chars, require_plain=True, max_lines=None):
    directory = Path(directory)
    cipher = read_jsonl(directory / "cipher.jsonl", CIPHER_KEYS, limit=max_lines)
    plain_path = directory / "cleaned.jsonl"
    plain = read_jsonl(plain_path, ("text",), keep=set(cipher)) if plain_path.exists() else {}
    if require_plain and not plain:
        raise FileNotFoundError(plain_path)
    rows, skipped = [], 0
    for idx, text in cipher.items():
        stripped = strip_noise(text, noise_chars)
        reference = plain.get(idx)
        if require_plain and (reference is None or len(reference) != len(stripped)):
            skipped += 1
            continue
        rows.append((idx, stripped, reference))
    return rows, skipped


class EncodedCorpus:
    def __init__(self, cipher, plain, offsets, lengths):
        self.cipher = cipher
        self.plain = plain
        self.offsets = offsets
        self.lengths = lengths

    @classmethod
    def build(cls, rows, cipher_vocab, plain_vocab):
        lengths = np.array([len(c) for _, c, _ in rows], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        cipher = np.concatenate([cipher_vocab.encode(c) for _, c, _ in rows])
        plain = np.concatenate([plain_vocab.encode(p) for _, _, p in rows])
        return cls(cipher, plain, offsets, lengths)

    @classmethod
    def cached(cls, path, rows_fn, cipher_vocab, plain_vocab):
        path = Path(path)
        if path.exists():
            data = np.load(path)
            return cls(data["cipher"], data["plain"], data["offsets"], data["lengths"])
        corpus = cls.build(rows_fn(), cipher_vocab, plain_vocab)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, cipher=corpus.cipher, plain=corpus.plain, offsets=corpus.offsets, lengths=corpus.lengths)
        return corpus

    def segments(self, max_len, prefix_only=False):
        starts, sizes = [], []
        for offset, length in zip(self.offsets.tolist(), self.lengths.tolist()):
            for start in range(0, 1 if prefix_only else length, max_len):
                starts.append(offset + start)
                sizes.append(min(max_len, length - start))
        return np.array(starts, np.int64), np.array(sizes, np.int64)


class SegmentBatcher:
    def __init__(self, corpus, max_len, batch_tokens, shuffle=True, seed=0, pool_batches=64, prefix_only=False):
        self.corpus = corpus
        self.batch_tokens = batch_tokens
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        self.pool_batches = pool_batches
        self.starts, self.sizes = corpus.segments(max_len, prefix_only)

    def _batches(self):
        order = list(range(len(self.starts)))
        if self.shuffle:
            self.rng.shuffle(order)
        pool = max(1, self.batch_tokens // max(int(self.sizes.mean()), 1)) * self.pool_batches
        batches = []
        for p in range(0, len(order), pool):
            current, longest = [], 0
            for i in sorted(order[p : p + pool], key=lambda j: self.sizes[j]):
                size = int(self.sizes[i])
                if current and max(longest, size) * (len(current) + 1) > self.batch_tokens:
                    batches.append(current)
                    current, longest = [], 0
                current.append(i)
                longest = max(longest, size)
            if current:
                batches.append(current)
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches

    def collate(self, indices):
        width = int(max(self.sizes[i] for i in indices))
        cipher = np.full((len(indices), width), PAD, np.int64)
        prev = np.full((len(indices), width), PAD, np.int64)
        target = np.full((len(indices), width), -100, np.int64)
        for row, i in enumerate(indices):
            start, n = int(self.starts[i]), int(self.sizes[i])
            cipher[row, :n] = self.corpus.cipher[start : start + n]
            target[row, :n] = self.corpus.plain[start : start + n]
            prev[row, 0] = BOS
            prev[row, 1:n] = self.corpus.plain[start : start + n - 1]
        return torch.from_numpy(cipher), torch.from_numpy(prev), torch.from_numpy(target)

    def __iter__(self):
        for batch in self._batches():
            yield self.collate(batch)

    def forever(self, skip=0):
        while True:
            for batch in self._batches():
                if skip:
                    skip -= 1
                    continue
                yield self.collate(batch)
