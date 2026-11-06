import torch
from torch_geometric.datasets import UPFD
from torch_geometric.loader import DataLoader

SPLITS = ("train", "val", "test")


def load_splits(root, name, feature):
    return {split: UPFD(str(root), name, feature, split) for split in SPLITS}


def make_loaders(splits, batch_size, seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        split: DataLoader(dataset, batch_size=batch_size, shuffle=split == "train", generator=generator if split == "train" else None)
        for split, dataset in splits.items()
    }
