"""Test-4 hierarchical SBM dataset.

3-level nested/chained community structure (4 L3 super-blocks x 3 L2 blocks x 2 L1
communities = 24 communities x 20 nodes = 480 nodes). Communities are dense (p1) and
chained with link strength decreasing by level boundary (padj1 > padj2 > padj3), giving
diameter ~32 (>> the C=8 PE budget) with 3 Leiden-recoverable levels (NMI L1/L2/L3 =
0.95/0.99/0.95 at resolutions 8.0/1.0/0.05). Unconditional generation. Featureless
nodes (1 type), binary edges (2 types). Ground-truth level labels stored per node for
the hierarchy metrics / G1 overfit NMI.
"""
import os
import os.path as osp
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
from torch_geometric.data import Data, InMemoryDataset

from src.datasets.abstract_dataset import AbstractDataModule, AbstractDatasetInfos

# Calibrated params (D1). n=240 pivot: 24 communities x 10 nodes (chain), avg_deg~6.3,
# diameter~33 (>> C=8, from the 24-community chain length), NMI L1/L2/L3 ~0.98/0.99/0.84.
# (n=480 predecessor was COMM_SIZE=20, p1=0.30, padj 0.06/0.018/0.010 -- now retired.)
COMM_SIZE = 10
N_L3, L2_PER_L3, COMM_PER_L2 = 4, 3, 2
P1, PADJ1, PADJ2, PADJ3 = 0.55, 0.10, 0.04, 0.03
# Leiden/Louvain resolutions that recover each level (single source of truth for metrics)
LEVEL_RES = {"L3": 0.05, "L2": 1.0, "L1": 8.0}


def make_hsbm_graph(seed):
    """Returns (G, L1, L2, L3) with L* = per-node ground-truth level labels."""
    r = np.random.default_rng(seed)
    K = N_L3 * L2_PER_L3 * COMM_PER_L2
    nodes = [list(range(i * COMM_SIZE, (i + 1) * COMM_SIZE)) for i in range(K)]
    G = nx.Graph()
    G.add_nodes_from(range(K * COMM_SIZE))
    L1, L2, L3 = {}, {}, {}
    for c in range(K):
        for u in nodes[c]:
            L1[u] = c
            L2[u] = c // COMM_PER_L2
            L3[u] = (c // COMM_PER_L2) // L2_PER_L3
        for a in range(len(nodes[c])):
            for b in range(a + 1, len(nodes[c])):
                if r.random() < P1:
                    G.add_edge(nodes[c][a], nodes[c][b])
    for c in range(K - 1):
        same2 = (c // COMM_PER_L2) == ((c + 1) // COMM_PER_L2)
        same3 = ((c // COMM_PER_L2) // L2_PER_L3) == (((c + 1) // COMM_PER_L2) // L2_PER_L3)
        p = PADJ1 if same2 else (PADJ2 if same3 else PADJ3)
        for u in nodes[c]:
            for v in nodes[c + 1]:
                if r.random() < p:
                    G.add_edge(u, v)
    return G, L1, L2, L3


def gen_split(count, seed):
    """Connected hSBM graphs (resample disconnected)."""
    out, s = [], seed * 100000
    while len(out) < count:
        G, L1, L2, L3 = make_hsbm_graph(s)
        s += 1
        if nx.is_connected(G):
            out.append((G, L1, L2, L3))
    return out


class HSBMDataset(InMemoryDataset):
    def __init__(self, root, counts, split="train", overfit=False, transform=None,
                 pre_transform=None, pre_filter=None):
        self.counts = counts
        self.overfit = overfit
        assert split in ["train", "val", "test"]
        self.split = split
        super().__init__(root, transform, pre_transform, pre_filter)
        self.file_idx = {"train": 0, "val": 1, "test": 2}[split]
        self.data, self.slices = torch.load(self.processed_paths[self.file_idx])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ["train.pt", "val.pt", "test.pt"]

    def download(self):
        pass

    def process(self):
        seeds = {"train": 0, "val": 10, "test": 20}
        n = N_L3 * L2_PER_L3 * COMM_PER_L2 * COMM_SIZE
        for split_i, split in enumerate(["train", "val", "test"]):
            if self.overfit:
                # G1: a SINGLE fixed hSBM graph repeated (memorize its 3-level structure).
                g = make_hsbm_graph(7)
                graphs = [g] * self.counts[split]
            else:
                graphs = gen_split(self.counts[split], seeds[split])
            data_list = []
            for idx, (G, L1, L2, L3) in enumerate(graphs):
                A = nx.to_numpy_array(G)
                ei = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)
                edge_attr = F.one_hot(torch.ones(ei.shape[1], dtype=torch.long),
                                      num_classes=2).float()
                x = F.one_hot(torch.zeros(n, dtype=torch.long), num_classes=1).float()
                ns = sorted(G.nodes())
                lab = lambda L: torch.tensor([L[u] for u in ns], dtype=torch.long)
                data = Data(x=x, edge_index=ei, edge_attr=edge_attr,
                            y=torch.zeros((1, 0), dtype=torch.float), idx=idx, n_nodes=n,
                            node_L1=lab(L1), node_L2=lab(L2), node_L3=lab(L3))
                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)
            torch.save(self.collate(data_list), self.processed_paths[split_i])


class HSBMDataModule(AbstractDataModule):
    def __init__(self, cfg):
        self.cfg = cfg
        counts = {"train": int(cfg.dataset.count_train),
                  "val": int(cfg.dataset.count_val),
                  "test": int(cfg.dataset.count_test)}
        base = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root = os.path.join(base, cfg.dataset.datadir)
        overfit = getattr(cfg.dataset, "overfit", False)
        datasets = {s: HSBMDataset(root=root, counts=counts, split=s, overfit=overfit)
                    for s in ["train", "val", "test"]}
        print(f"hsbm sizes: train {len(datasets['train'])}, "
              f"val {len(datasets['val'])}, test {len(datasets['test'])}")
        super().__init__(cfg, datasets)


class HSBMInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        self.name = "hsbm"
        self.n_nodes = datamodule.node_counts()
        self.node_types = datamodule.node_types()
        self.edge_types = datamodule.edge_counts()
        super().complete_infos(self.n_nodes, self.node_types)
