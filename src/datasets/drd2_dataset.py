"""DRD2 molecular dataset for DeFoG (unconditional generation).

Mirrors DeFoG's MOSES / GuacaMol dataset class. Supports two bond
representations, selected by cfg.dataset.aromatic:

  aromatic: True  (default, MOSES / GuacaMol style)
        SMILES parsed with aromaticity preserved -> single/double/triple/aromatic
        bond classes (5 edge classes incl. no-bond).
  aromatic: False (ZINC / BBAB style)
        SMILES kekulized (RemoveHs + Kekulize) -> single/double/triple bond
        classes only (4 edge classes incl. no-bond).

The representation matters: on DRD2 the round-trip validity ceiling is ~87%
strict under the aromatic representation (kekulization-on-rebuild failures) but
~99% under the kekulized one -- see scripts/drd2_gt_ceiling.py.

The atom-type vocabulary, per-atom valencies / weights, and all marginal
statistics are AUTO-DERIVED from the data (no hardcoded tables), so the module is
self-contained given only the raw SMILES file at

    <datadir>/raw/DRD2_max50_smiles.txt        (one canonical SMILES per line)

Split: 70 / 15 / 15, seed 42 (numpy RandomState permutation), matching the
SCULPT FBD baseline this run is being compared against.

Registered from src/main.py for cfg.dataset.name == "drd2".
"""
import json
import os
import os.path as osp
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT
from tqdm import tqdm
from torch_geometric.data import Data, InMemoryDataset

import src.utils as utils
from src.datasets.abstract_dataset import MolecularDataModule, AbstractDatasetInfos
from src.analysis.rdkit_functions import mol2smiles

AROMATIC_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
KEKULIZED_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}

SMILES_FILE_DEFAULT = "DRD2_max50_smiles.txt"
SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # test = remaining 0.15

# Per-atom "normal" valency (used only by the ExtraMolecularFeatures charge/valency
# channel) and atomic weight. Follows DeFoG's MOSES conventions; extended to the
# wider drug-like atom set DRD2 may contain. Any atom not listed falls back to the
# RDKit periodic table at derive time.
_VALENCY = {"C": 4, "N": 3, "O": 2, "S": 4, "F": 1, "Cl": 1, "Br": 1, "I": 1,
            "P": 5, "B": 3, "Si": 4, "Se": 4, "H": 1}
_WEIGHT = {"C": 12, "N": 14, "O": 16, "S": 32, "F": 19, "Cl": 35.5, "Br": 80,
           "I": 127, "P": 31, "B": 11, "Si": 28, "Se": 79, "H": 1}


class RemoveYTransform:
    def __call__(self, data, return_y=False):
        if return_y:
            return torch.zeros((1, 0), dtype=torch.float)
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


def read_smiles(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def drd2_splits(smiles):
    """Deterministic 70/15/15 split, seed 42. Must match the GT-ceiling script so
    the marginals and the reported ceiling refer to the same split."""
    rng = np.random.RandomState(SPLIT_SEED)
    perm = rng.permutation(len(smiles))
    n = len(smiles)
    n_train = int(TRAIN_FRAC * n)
    n_val = int(VAL_FRAC * n)
    idx = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
    }
    return {k: [smiles[i] for i in v] for k, v in idx.items()}


def bonds_for(aromatic):
    return AROMATIC_BONDS if aromatic else KEKULIZED_BONDS


def parse_mol(smi, aromatic):
    """SMILES -> RDKit mol in the chosen representation, or None on failure."""
    if aromatic:
        return Chem.MolFromSmiles(smi)  # sanitizes, keeps aromaticity
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return None
    try:
        mol = Chem.RemoveHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    return mol


def _valency_for(sym):
    if sym in _VALENCY:
        return _VALENCY[sym]
    v = Chem.GetPeriodicTable().GetDefaultValence(sym)
    return int(v) if v is not None and v > 0 else 4


def _weight_for(sym):
    if sym in _WEIGHT:
        return _WEIGHT[sym]
    return round(float(Chem.GetPeriodicTable().GetAtomicWeight(sym)), 1)


def derive_meta(smiles_list, aromatic):
    """Scan every SMILES once (in the chosen representation) to auto-derive the
    atom-type vocabulary (descending frequency, ties alphabetical), per-atom
    valencies/weights, max heavy-atom count and max molecular weight."""
    RDLogger.DisableLog("rdApp.*")
    counts, max_n, max_w = {}, 0, 0.0
    for smi in smiles_list:
        mol = parse_mol(smi, aromatic)
        if mol is None:
            continue
        max_n = max(max_n, mol.GetNumAtoms())
        w = 0.0
        for atom in mol.GetAtoms():
            s = atom.GetSymbol()
            counts[s] = counts.get(s, 0) + 1
            w += _weight_for(s)
        max_w = max(max_w, w)
    atom_types = sorted(counts, key=lambda s: (-counts[s], s))
    return {
        "atom_types": atom_types,
        "valencies": [_valency_for(s) for s in atom_types],
        "atom_weights": {str(i): _weight_for(s) for i, s in enumerate(atom_types)},
        "max_n_nodes": int(max_n),
        "max_weight": int(np.ceil(max_w / 50.0) * 50),
        "atom_counts": counts,
        "aromatic": bool(aromatic),
    }


def build_or_load_meta(root, smiles_path, aromatic, atom_types_override=None):
    tag = "arom" if aromatic else "kek"
    meta_path = osp.join(root, f"drd2_meta_{tag}.json")
    if osp.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    meta = derive_meta(read_smiles(smiles_path), aromatic)
    if atom_types_override:
        meta["atom_types"] = list(atom_types_override)
        meta["valencies"] = [_valency_for(s) for s in meta["atom_types"]]
        meta["atom_weights"] = {str(i): _weight_for(s)
                                for i, s in enumerate(meta["atom_types"])}
    os.makedirs(root, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[DRD2] derived meta ({tag}): {len(meta['atom_types'])} atom types "
          f"{meta['atom_types']}, max_n_nodes={meta['max_n_nodes']}, "
          f"max_weight={meta['max_weight']}")
    return meta


class DRD2Dataset(InMemoryDataset):
    """DRD2 actives (<=50 heavy atoms). Graphs built by parsing the canonical
    SMILES with RDKit in the chosen bond representation."""

    def __init__(self, root, smiles_file, atom_types, aromatic, split="train",
                 transform=None, pre_transform=None, pre_filter=None):
        assert split in ["train", "val", "test"]
        self.smiles_file = smiles_file
        self.aromatic = aromatic
        self.tag = "arom" if aromatic else "kek"
        self.types = {s: i for i, s in enumerate(atom_types)}
        super().__init__(root, transform, pre_transform, pre_filter)
        self.file_idx = {"train": 0, "val": 1, "test": 2}[split]
        self.data, self.slices = torch.load(self.processed_paths[self.file_idx])

    @property
    def raw_file_names(self):
        return [self.smiles_file]

    @property
    def processed_file_names(self):
        t = "arom" if self.aromatic else "kek"
        return [f"train_{t}.pt", f"val_{t}.pt", f"test_{t}.pt"]

    def download(self):
        raw = osp.join(self.raw_dir, self.smiles_file)
        if not osp.exists(raw):
            raise FileNotFoundError(
                f"DRD2 raw SMILES not found at {raw}. Place the "
                f"{self.smiles_file} file (one canonical SMILES per line) there.")

    def process(self):
        RDLogger.DisableLog("rdApp.*")
        smiles = read_smiles(osp.join(self.raw_dir, self.smiles_file))
        splits = drd2_splits(smiles)
        bonds = bonds_for(self.aromatic)
        n_bond_classes = len(bonds) + 1

        for split in ["train", "val", "test"]:
            smiles_list = splits[split]
            print(f"Processing DRD2 {split} [{self.tag}]: {len(smiles_list)} molecules")
            data_list, kept_smiles, dropped = [], [], 0

            for idx, smi in enumerate(tqdm(smiles_list)):
                mol = parse_mol(smi, self.aromatic)
                if mol is None:
                    dropped += 1
                    continue

                type_idx, ok = [], True
                for atom in mol.GetAtoms():
                    s = atom.GetSymbol()
                    if s not in self.types:
                        ok = False
                        break
                    type_idx.append(self.types[s])
                if not ok:
                    dropped += 1
                    continue

                row, col, edge_type, bond_ok = [], [], [], True
                for bond in mol.GetBonds():
                    bt = bond.GetBondType()
                    if bt not in bonds:
                        bond_ok = False
                        break
                    a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    row += [a, b]
                    col += [b, a]
                    edge_type += 2 * [bonds[bt] + 1]
                if not bond_ok:
                    dropped += 1
                    continue

                N = mol.GetNumAtoms()
                edge_index = torch.tensor([row, col], dtype=torch.long)
                edge_type = torch.tensor(edge_type, dtype=torch.long)
                edge_attr = F.one_hot(edge_type, num_classes=n_bond_classes).to(torch.float)
                if edge_index.numel() > 0:
                    perm = (edge_index[0] * N + edge_index[1]).argsort()
                    edge_index, edge_attr = edge_index[:, perm], edge_attr[perm]

                x = F.one_hot(torch.tensor(type_idx), num_classes=len(self.types)).float()
                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                            y=torch.zeros((1, 0), dtype=torch.float), idx=idx)

                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)
                cs = mol2smiles(mol)
                kept_smiles.append(cs if cs is not None else smi)

            print(f"  kept {len(data_list)}, dropped {dropped}")
            torch.save(self.collate(data_list),
                       osp.join(self.processed_dir, f"{split}_{self.tag}.pt"))
            np.save(osp.join(self.root, f"{split}_smiles_{self.tag}.npy"),
                    np.array(kept_smiles))


class DRD2DataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.datadir = cfg.dataset.datadir
        self.remove_h = cfg.dataset.remove_h
        self.aromatic = bool(getattr(cfg.dataset, "aromatic", True))
        self.smiles_file = getattr(cfg.dataset, "smiles_file", SMILES_FILE_DEFAULT)
        override = getattr(cfg.dataset, "atom_types", None)
        base = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root = os.path.join(base, self.datadir)
        smiles_path = os.path.join(root, "raw", self.smiles_file)

        self.meta = build_or_load_meta(
            root, smiles_path, self.aromatic,
            atom_types_override=list(override) if override else None)
        self.atom_types = self.meta["atom_types"]

        transform = RemoveYTransform()
        datasets = {
            sp: DRD2Dataset(root=root, smiles_file=self.smiles_file,
                            atom_types=self.atom_types, aromatic=self.aromatic,
                            split=sp, transform=transform)
            for sp in ["train", "val", "test"]
        }
        print(f"DRD2 [{'aromatic' if self.aromatic else 'kekulized'}] sizes: "
              f"train {len(datasets['train'])}, val {len(datasets['val'])}, "
              f"test {len(datasets['test'])}")
        super().__init__(cfg, datasets)


class DRD2infos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        self.remove_h = cfg.dataset.remove_h
        self.need_to_strip = False
        self.compute_fcd = cfg.dataset.compute_fcd
        self.name = cfg.dataset.name
        self.aromatic = datamodule.aromatic

        meta = datamodule.meta
        self.atom_decoder = list(meta["atom_types"])
        self.atom_encoder = {s: i for i, s in enumerate(self.atom_decoder)}
        self.num_atom_types = len(self.atom_decoder)
        self.valencies = list(meta["valencies"])
        self.atom_weights = {int(k): v for k, v in meta["atom_weights"].items()}
        self.max_n_nodes = int(meta["max_n_nodes"])
        self.max_weight = int(meta["max_weight"])

        # Marginal statistics computed LIVE from the train split (DeFoG formulas).
        # zinc=(not aromatic): kekulized uses valency multiplier [0,1,2,3];
        # aromatic uses [0,1,2,3,1.5] over its 5 edge classes.
        self.n_nodes = datamodule.node_counts()
        self.node_types = datamodule.node_types()
        self.edge_types = datamodule.edge_counts()
        self.valency_distribution = datamodule.valency_count(
            self.max_n_nodes, zinc=not self.aromatic)

        super().complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)


def get_smiles(cfg, datamodule, dataset_infos, evaluate_datasets=False):
    datadir = cfg.dataset.datadir
    tag = "arom" if datamodule.aromatic else "kek"
    root = pathlib.Path(os.path.realpath(__file__)).parents[2]
    out = {}
    for split in ["train", "val", "test"]:
        p = os.path.join(root, datadir, f"{split}_smiles_{tag}.npy")
        if os.path.exists(p):
            out[split] = np.load(p).tolist()
        else:
            out[split] = _smiles_from_loader(
                dataset_infos.atom_decoder,
                getattr(datamodule, f"{split}_dataloader")())
            np.save(p, np.array(out[split]))
    return out


def _smiles_from_loader(atom_decoder, dataloader):
    from src.analysis.rdkit_functions import build_molecule_with_partial_charges
    mols = []
    for data in dataloader:
        dense, node_mask = utils.to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        dense = dense.mask(node_mask, collapse=True)
        X, E = dense.X, dense.E
        for k in range(X.size(0)):
            n = int(torch.sum((X != -1)[k, :]))
            mol = build_molecule_with_partial_charges(X[k, :n].cpu(), E[k, :n, :n].cpu(),
                                                      atom_decoder)
            sm = mol2smiles(mol)
            if sm is not None:
                mols.append(sm)
    return mols
