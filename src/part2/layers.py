import torch
import torch.nn as nn
import torch.nn.functional as F


def scatter_sum(src, index, size):
    return src.new_zeros(size, *src.shape[1:]).index_add_(0, index, src)


def scatter_mean(src, index, size):
    total = scatter_sum(src, index, size)
    count = scatter_sum(torch.ones_like(index, dtype=src.dtype), index, size).clamp(min=1)
    return total / count.view(-1, *([1] * (src.dim() - 1)))


def scatter_max(src, index, size):
    out = src.new_full((size, *src.shape[1:]), float("-inf"))
    out = out.scatter_reduce(0, index.view(-1, *([1] * (src.dim() - 1))).expand_as(src), src, reduce="amax", include_self=True)
    return out.masked_fill(torch.isinf(out), 0.0)


def segment_softmax(scores, index, size):
    shifted = scores - scatter_max(scores, index, size).index_select(0, index)
    weights = shifted.exp()
    return weights / scatter_sum(weights, index, size).index_select(0, index).clamp(min=1e-16)


def add_self_loops(edge_index, num_nodes):
    loops = torch.arange(num_nodes, device=edge_index.device)
    return torch.cat([edge_index, torch.stack([loops, loops])], dim=1)


def to_undirected(edge_index):
    return torch.cat([edge_index, edge_index.flip(0)], dim=1)


def gcn_norm(edge_index, num_nodes):
    edge_index = add_self_loops(edge_index, num_nodes)
    src, dst = edge_index
    deg = scatter_sum(torch.ones(src.numel(), device=src.device), dst, num_nodes)
    inv_sqrt = deg.pow(-0.5).masked_fill(deg == 0, 0.0)
    return edge_index, inv_sqrt[src] * inv_sqrt[dst]


def propagate(x, edge_index, weight, num_nodes):
    src, dst = edge_index
    return scatter_sum(x.index_select(0, src) * weight.unsqueeze(-1), dst, num_nodes)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, edge_index):
        num_nodes = x.shape[0]
        edge_index, weight = gcn_norm(edge_index, num_nodes)
        return propagate(self.linear(x), edge_index, weight, num_nodes) + self.bias


class SAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neigh_linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index):
        src, dst = edge_index
        neighbours = scatter_mean(x.index_select(0, src), dst, x.shape[0])
        return self.self_linear(x) + self.neigh_linear(neighbours)


class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, concat=True, dropout=0.0, negative_slope=0.2):
        super().__init__()
        self.heads = heads
        self.concat = concat
        self.head_dim = out_dim // heads if concat else out_dim
        self.linear = nn.Linear(in_dim, heads * self.head_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.head_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(heads * self.head_dim if concat else self.head_dim))
        self.dropout = dropout
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, edge_index):
        num_nodes = x.shape[0]
        src, dst = add_self_loops(edge_index, num_nodes)
        h = self.linear(x).view(num_nodes, self.heads, self.head_dim)
        scores = (h * self.att_src).sum(-1).index_select(0, src) + (h * self.att_dst).sum(-1).index_select(0, dst)
        alpha = segment_softmax(F.leaky_relu(scores, self.negative_slope), dst, num_nodes)
        alpha = F.dropout(alpha, self.dropout, self.training)
        out = scatter_sum(h.index_select(0, src) * alpha.unsqueeze(-1), dst, num_nodes)
        out = out.flatten(1) if self.concat else out.mean(1)
        return out + self.bias


class BiDirectionalFilterLayer(nn.Module):
    def __init__(self, in_dim, out_dim, iterations=2, p=3.0, lam1=1.0, lam2=1.0):
        super().__init__()
        self.iterations = iterations
        self.p = p
        self.lam1 = lam1
        self.lam2 = lam2
        self.feature_logits = nn.Parameter(torch.zeros(in_dim, in_dim))
        self.linear = nn.Linear(in_dim, out_dim)

    def feature_adjacency(self):
        upper = torch.sigmoid(self.feature_logits).triu(1)
        return upper + upper.T

    def normalized_feature_adjacency(self):
        adjacency = self.feature_adjacency()
        inv_sqrt = adjacency.sum(1).clamp(min=1e-12).pow(-0.5)
        return inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]

    def node_filter(self, y, edge_index, weight):
        return (1 - self.lam1) * y + self.lam1 * propagate(y, edge_index, weight, y.shape[0])

    def feature_filter(self, y, feature_adj):
        return (1 - self.lam2) * y + self.lam2 * (y @ feature_adj)

    def admm(self, f, edge_index):
        edge_index, weight = gcn_norm(edge_index, f.shape[0])
        feature_adj = self.normalized_feature_adjacency()
        y2, z = f, torch.zeros_like(f)
        for _ in range(self.iterations):
            y1 = self.node_filter(f + self.p * y2 + z, edge_index, weight) / (1 + self.p)
            y2 = self.feature_filter(f + self.p * y1 - z, feature_adj) / (1 + self.p)
            z = z + self.p * (y2 - y1)
        return 0.5 * (y1 + y2)

    def forward(self, x, edge_index):
        return self.linear(self.admm(x, edge_index))

    def sparsity_penalty(self):
        return self.feature_adjacency().mean()
