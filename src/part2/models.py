import torch
import torch.nn as nn
import torch.nn.functional as F

from src.part2.layers import BiDirectionalFilterLayer, GATLayer, GCNLayer, SAGELayer, scatter_max, scatter_mean, to_undirected


def root_index(batch):
    return batch.ptr[:-1]


class RootMLP(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        hidden, dropout = cfg["hidden"], cfg["dropout"]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, batch):
        return self.net(batch.x[root_index(batch)])

    def regularization(self):
        return 0.0


def make_conv(kind, in_dim, out_dim, cfg):
    if kind == "gcn":
        return GCNLayer(in_dim, out_dim)
    if kind == "sage":
        return SAGELayer(in_dim, out_dim)
    if kind == "gat":
        return GATLayer(in_dim, out_dim, cfg["gat_heads"], True, cfg["gat_attention_dropout"])
    if kind == "bigcn":
        b = cfg["bigcn"]
        return BiDirectionalFilterLayer(in_dim, out_dim, b["iterations"], b["p"], b["lam1"], b["lam2"])
    raise ValueError(kind)


class GraphClassifier(nn.Module):
    def __init__(self, kind, in_dim, cfg):
        super().__init__()
        hidden = cfg["hidden"]
        dims = [in_dim] + [hidden] * cfg["layers"]
        self.convs = nn.ModuleList(make_conv(kind, dims[i], dims[i + 1], cfg) for i in range(cfg["layers"]))
        self.dropout = cfg["dropout"]
        self.readout = cfg["readout"]
        self.root_linear = nn.Linear(in_dim, hidden) if cfg["root_concat"] else None
        width = hidden * (2 if cfg["root_concat"] else 1)
        self.classifier = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(hidden, 2))
        self.penalty = cfg["bigcn"]["feature_graph_l1"] if kind == "bigcn" else 0.0

    def forward(self, batch):
        x, edge_index = batch.x, to_undirected(batch.edge_index)
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, edge_index)), self.dropout, self.training)
        pool = scatter_max if self.readout == "max" else scatter_mean
        h = pool(x, batch.batch, batch.num_graphs)
        if self.root_linear is not None:
            h = torch.cat([h, F.relu(self.root_linear(batch.x[root_index(batch)]))], dim=-1)
        return self.classifier(h)

    def regularization(self):
        if not self.penalty:
            return 0.0
        return self.penalty * sum(conv.sparsity_penalty() for conv in self.convs)


class PropagationBranch(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout):
        super().__init__()
        self.conv1 = GCNLayer(in_dim, hidden)
        self.conv2 = GCNLayer(hidden + in_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index, graph_of_node, roots, num_graphs):
        h1 = self.conv1(x, edge_index)
        h = torch.cat([h1, x[roots][graph_of_node]], dim=-1)
        h = F.dropout(F.relu(h), self.dropout, self.training)
        h2 = F.relu(self.conv2(h, edge_index))
        h = torch.cat([h2, h1[roots][graph_of_node]], dim=-1)
        return scatter_mean(h, graph_of_node, num_graphs)


class BianBiGCN(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        hidden = cfg["hidden"]
        self.drop_edge = cfg["bian"]["drop_edge"]
        self.top_down = PropagationBranch(in_dim, hidden, hidden, cfg["dropout"])
        self.bottom_up = PropagationBranch(in_dim, hidden, hidden, cfg["dropout"])
        self.classifier = nn.Linear(4 * hidden, 2)

    def _drop(self, edge_index):
        if not self.training or self.drop_edge <= 0:
            return edge_index
        keep = torch.rand(edge_index.shape[1], device=edge_index.device) >= self.drop_edge
        return edge_index[:, keep]

    def forward(self, batch):
        roots, graph_of_node, n = root_index(batch), batch.batch, batch.num_graphs
        td = self.top_down(batch.x, self._drop(batch.edge_index), graph_of_node, roots, n)
        bu = self.bottom_up(batch.x, self._drop(batch.edge_index).flip(0), graph_of_node, roots, n)
        return self.classifier(torch.cat([td, bu], dim=-1))

    def regularization(self):
        return 0.0


def build_model(name, in_dim, cfg):
    if name == "mlp":
        return RootMLP(in_dim, cfg)
    if name == "bigcn_bian":
        return BianBiGCN(in_dim, cfg)
    return GraphClassifier(name, in_dim, cfg)
