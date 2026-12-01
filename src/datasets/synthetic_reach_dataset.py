"""Test-1 synthetic reach diagnostic dataset.

Each graph: an n-cycle backbone + ONE planted span-d shortcut chord + a few
short-range decoy chords (spans != d). Conditioning label y = log2(d). The task
tests how PE budget to place a span-d shortcut scales with d (RRWP ~ d, wavelets
~ log d). Featureless nodes (1 type), binary edges (2 types).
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
from src.datasets.dataset_utils import DistributionNodes

# d sweep + per-split counts (per d). Kept here so dataset + evaluator agree.
D_VALUES = [2, 4, 8, 16, 32]
N_DECOYS = 4


def make_reach_graph(n, d, rng, n_decoys=N_DECOYS):
    """n-cycle + planted span-d chord + decoys whose spans are drawn UNIFORMLY over
    [2, n/2] (excluding d). Uniform-distance decoys kill the "always place a short
    chord" shortcut, forcing the model to actually condition on d. Returns (G, ok);
    ok = deleting the planted chord leaves its endpoints exactly distance d apart."""
    G = nx.cycle_graph(n)
    i = int(rng.integers(0, n))
    u, v = i, (i + d) % n
    G.add_edge(u, v)
    pool = [s for s in range(2, n // 2 + 1) if s != d]  # full distance range, not short
    placed = 0
    for _ in range(n_decoys * 8):
        if placed >= n_decoys:
            break
        s = int(rng.choice(pool))
        a = int(rng.integers(0, n)); b = (a + s) % n
        if not G.has_edge(a, b) and (a, b) != (u, v):
            G.add_edge(a, b); placed += 1
    G.remove_edge(u, v)
    ok = nx.has_path(G, u, v) and nx.shortest_path_length(G, u, v) == d
    G.add_edge(u, v)
    return G, ok


def gen_split(n, count_per_d, seed):
    rng = np.random.default_rng(seed)
    out = []  # (G, d)
    for d in D_VALUES:
        got, tries = 0, 0
        while got < count_per_d and tries < count_per_d * 30:
            tries += 1
            G, ok = make_reach_graph(n, d, rng)
            if ok:
                out.append((G, d)); got += 1
    return out


class ReachDataset(InMemoryDataset):
    def __init__(self, root, n, counts, split="train", overfit_d=None, transform=None,
                 pre_transform=None, pre_filter=None):
        self.n = n
        self.counts = counts  # dict split -> count per d
        self.overfit_d = overfit_d  # if set: memorize ONE fixed ring+chord(0,d) graph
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
        # Generate ALL splits in one call (file_idx isn't set yet during super().__init__).
        seeds = {"train": 0, "val": 1000, "test": 2000}
        for split_i, split in enumerate(["train", "val", "test"]):
            if self.overfit_d is not None:
                # Overfit test: a SINGLE fixed graph (ring + one chord at (0, d), no
                # decoys), repeated. Tests whether the model can even memorize one
                # long-range placement -> isolates PE-ingestion from generalization.
                G0 = nx.cycle_graph(self.n)
                G0.add_edge(0, self.overfit_d % self.n)
                graphs = [(G0, self.overfit_d)] * self.counts[split]
            else:
                graphs = gen_split(self.n, self.counts[split], seeds[split])
            data_list = []
            for idx, (G, d) in enumerate(graphs):
                A = nx.to_numpy_array(G)
                ei = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)  # (2, E)
                edge_attr = F.one_hot(torch.ones(ei.shape[1], dtype=torch.long),
                                      num_classes=2).float()
                x = F.one_hot(torch.zeros(self.n, dtype=torch.long), num_classes=1).float()
                y = torch.tensor([[float(np.log2(d))]], dtype=torch.float)  # condition
                data = Data(x=x, edge_index=ei, edge_attr=edge_attr, y=y,
                            idx=idx, n_nodes=self.n)
                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)
            torch.save(self.collate(data_list), self.processed_paths[split_i])


class RemoveYTransform:
    """Drop the conditioning label (y -> dim 0) for unconditional runs, so the
    inferred input_dims['y'] matches the forward path (DeFoG's convention)."""

    def __call__(self, data):
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


class ReachDataModule(AbstractDataModule):
    def __init__(self, cfg):
        self.cfg = cfg
        self.n = int(cfg.dataset.n_nodes)
        counts = {"train": int(cfg.dataset.count_train),
                  "val": int(cfg.dataset.count_val),
                  "test": int(cfg.dataset.count_test)}
        base = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root = os.path.join(base, cfg.dataset.datadir)
        transform = None if cfg.general.conditional else RemoveYTransform()
        overfit_d = getattr(cfg.dataset, "overfit_d", None)
        datasets = {s: ReachDataset(root=root, n=self.n, counts=counts, split=s,
                                    overfit_d=overfit_d, transform=transform)
                    for s in ["train", "val", "test"]}
        print(f"reach sizes: train {len(datasets['train'])}, "
              f"val {len(datasets['val'])}, test {len(datasets['test'])}")
        super().__init__(cfg, datasets)


class ReachInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        self.name = "reach"
        self.n_nodes = datamodule.node_counts()
        self.node_types = datamodule.node_types()
        self.edge_types = datamodule.edge_counts()
        super().complete_infos(self.n_nodes, self.node_types)
