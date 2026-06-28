"""Recompute BBAB dataset statistics WITHOUT a GPU / the full training stack.

Reproduces DeFoG's abstract_dataset formulas (node_counts / node_types /
edge_counts / valency_count) on the seed-42 80/10/10 BBAB train split, matching
the values hardcoded in src/datasets/bbab_dataset.py::BBABinfos.

Usage:
    python scripts/bbab_compute_stats.py [path/to/BBAB.npy]
Default path: data/bbab/raw/BBAB.npy (PyG raw dir convention).

The split logic here MUST stay identical to bbab_dataset.bbab_splits().
"""
import sys
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT

RDLogger.DisableLog("rdApp.*")

TYPES = {"C": 0, "O": 1, "N": 2, "S": 3, "F": 4, "Cl": 5,
         "P": 6, "Br": 7, "B": 8, "I": 9, "Sn": 10, "Si": 11}
BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}
N_ATOM, N_EDGE = len(TYPES), len(BONDS) + 1
SEED, TRAIN_FRAC, VAL_FRAC = 42, 0.8, 0.1


def splits(smiles):
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(smiles))
    n = len(smiles)
    nt, nv = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
    return ([smiles[i] for i in perm[:nt]],
            [smiles[i] for i in perm[nt:nt + nv]],
            [smiles[i] for i in perm[nt + nv:]])


def to_graph(s):
    m = Chem.MolFromSmiles(s, sanitize=False)
    if m is None:
        return None
    try:
        m = Chem.RemoveHs(m)
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        return None
    tix = []
    for a in m.GetAtoms():
        if a.GetSymbol() not in TYPES:
            return None
        tix.append(TYPES[a.GetSymbol()])
    edges = []
    for b in m.GetBonds():
        if b.GetBondType() not in BONDS:
            return None
        c = BONDS[b.GetBondType()] + 1
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges += [(i, j, c), (j, i, c)]
    return tix, edges


def main(path):
    d = np.load(path, allow_pickle=True).item()
    tr, va, te = splits(list(d.keys()))
    G = {n: [g for g in (to_graph(s) for s in lst) if g] for n, lst in
         [("train", tr), ("val", va), ("test", te)]}
    sizes = [len(g[0]) for n in G for g in G[n]]
    max_n = max(sizes)

    nc = torch.zeros(max_n + 1)
    for n in ("train", "val"):
        for tix, _ in G[n]:
            nc[len(tix)] += 1
    nc /= nc.sum()

    nt = torch.zeros(N_ATOM)
    for tix, _ in G["train"]:
        for t in tix:
            nt[t] += 1
    nt /= nt.sum()

    ec = torch.zeros(N_EDGE)
    for tix, edges in G["train"]:
        n = len(tix)
        ec[0] += n * (n - 1) - len(edges)
        for _, _, c in edges:
            ec[c] += 1
    ec /= ec.sum()

    val = torch.zeros(3 * max_n - 2)
    mult = torch.tensor([0.0, 1.0, 2.0, 3.0])
    for tix, edges in G["train"]:
        per = torch.zeros(len(tix), N_EDGE)
        for i, _, c in edges:
            per[i, c] += 1
        for a in range(len(tix)):
            val[int((per[a] * mult).sum())] += 1
    val /= val.sum()

    f = lambda t: "torch.tensor([" + ", ".join(f"{x:.6e}" for x in t.tolist()) + "])"
    print(f"max_n_nodes = {max_n}")
    print(f"atom order  = {list(TYPES)}")
    print(f"n_nodes = {f(nc)}")
    print(f"node_types = {f(nt)}")
    print(f"edge_types = {f(ec)}")
    last = int(max(val.nonzero())) if val.nonzero().numel() else 0
    print(f"valency_distribution[:{last + 1}] = {f(val[:last + 1])}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/bbab/raw/BBAB.npy")
