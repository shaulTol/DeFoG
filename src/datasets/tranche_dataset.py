"""Generic ZINC-tranche molecular dataset (e.g. JBCD, FBAB).

Like bbab_dataset.py but config-driven: atom set, npy file, and max_n_nodes come
from the dataset config, and the marginal statistics are computed LIVE from the
train split (DeFoG's own node_counts/node_types/edge_counts/valency_count), so a
new tranche needs only a config + the .npy file -- no hardcoded stats.
"""
import os
import os.path as osp
import pathlib

import torch
import torch.nn.functional as F

from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT
from tqdm import tqdm
import numpy as np
from torch_geometric.data import Data, InMemoryDataset

import src.utils as utils
from src.datasets.abstract_dataset import MolecularDataModule, AbstractDatasetInfos
from src.analysis.rdkit_functions import mol2smiles, build_molecule_with_partial_charges

# Kekulized -> single/double/triple bond classes (matches DeFoG ZINC/BBAB).
TRANCHE_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}
SPLIT_SEED, TRAIN_FRAC, VAL_FRAC = 42, 0.8, 0.1

# valency / weight tables covering all atoms seen across ZINC tranches.
VALENCY = {"C": 4, "O": 2, "N": 3, "S": 6, "F": 1, "Cl": 1, "P": 5,
           "Br": 1, "B": 3, "I": 1, "Sn": 4, "Si": 4, "Se": 2}
WEIGHT = {"C": 12, "O": 16, "N": 14, "S": 32, "F": 19, "Cl": 35.5, "P": 31,
          "Br": 80, "B": 11, "I": 127, "Sn": 119, "Si": 28, "Se": 79}


class RemoveYTransform:
    def __call__(self, data, return_y=False):
        if return_y:
            return torch.zeros((1, 0), dtype=torch.float)
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


def tranche_splits(smiles):
    rng = np.random.RandomState(SPLIT_SEED)
    perm = rng.permutation(len(smiles))
    n = len(smiles)
    nt, nv = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
    idx = {"train": perm[:nt], "val": perm[nt:nt + nv], "test": perm[nt + nv:]}
    return {k: [smiles[i] for i in v] for k, v in idx.items()}


def mol_from_smiles(smile):
    mol = Chem.MolFromSmiles(smile, sanitize=False)
    if mol is None:
        return None
    try:
        mol = Chem.RemoveHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    return mol


class TrancheDataset(InMemoryDataset):
    def __init__(self, root, npy_name, atom_types, split="train",
                 transform=None, pre_transform=None, pre_filter=None):
        assert split in ["train", "val", "test"]
        self.npy_name = npy_name
        self.types = {s: i for i, s in enumerate(atom_types)}
        super().__init__(root, transform, pre_transform, pre_filter)
        self.file_idx = {"train": 0, "val": 1, "test": 2}[split]
        self.data, self.slices = torch.load(self.processed_paths[self.file_idx])

    @property
    def raw_file_names(self):
        return [self.npy_name]

    @property
    def processed_file_names(self):
        return ["train.pt", "val.pt", "test.pt"]

    def download(self):
        raw = osp.join(self.raw_dir, self.npy_name)
        if not osp.exists(raw):
            raise FileNotFoundError(
                f"Tranche raw file not found at {raw}. Copy {self.npy_name} there first."
            )

    def process(self):
        RDLogger.DisableLog("rdApp.*")
        data_dict = np.load(osp.join(self.raw_dir, self.npy_name), allow_pickle=True).item()
        splits = tranche_splits(list(data_dict.keys()))
        n_bond_classes = len(TRANCHE_BONDS) + 1

        for split in ["train", "val", "test"]:
            print(f"Processing {self.npy_name} {split}: {len(splits[split])} molecules")
            data_list, kept_smiles, dropped = [], [], 0
            for idx, smile in enumerate(tqdm(splits[split])):
                mol = mol_from_smiles(smile)
                if mol is None:
                    dropped += 1
                    continue
                ok = True
                type_idx = []
                for atom in mol.GetAtoms():
                    sym = atom.GetSymbol()
                    if sym not in self.types:
                        ok = False
                        break
                    type_idx.append(self.types[sym])
                if not ok:
                    dropped += 1
                    continue
                row, col, edge_type, bond_ok = [], [], [], True
                for bond in mol.GetBonds():
                    bt = bond.GetBondType()
                    if bt not in TRANCHE_BONDS:
                        bond_ok = False
                        break
                    s, e = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    row += [s, e]
                    col += [e, s]
                    edge_type += 2 * [TRANCHE_BONDS[bt] + 1]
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
                kept_smiles.append(cs if cs is not None else smile)
            print(f"  kept {len(data_list)}, dropped {dropped}")
            torch.save(self.collate(data_list), osp.join(self.processed_dir, f"{split}.pt"))
            np.save(osp.join(self.root, f"{split}_smiles_no_h.npy"), np.array(kept_smiles))


class TrancheDataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.datadir = cfg.dataset.datadir
        self.remove_h = cfg.dataset.remove_h
        self.npy_name = cfg.dataset.tranche_npy
        self.atom_types = list(cfg.dataset.atom_types)
        base = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root = os.path.join(base, self.datadir)
        transform = RemoveYTransform()
        datasets = {
            sp: TrancheDataset(root=root, npy_name=self.npy_name,
                               atom_types=self.atom_types, split=sp, transform=transform)
            for sp in ["train", "val", "test"]
        }
        print(f"{cfg.dataset.name} sizes: train {len(datasets['train'])}, "
              f"val {len(datasets['val'])}, test {len(datasets['test'])}")
        super().__init__(cfg, datasets)


class TrancheInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        self.remove_h = cfg.dataset.remove_h
        self.need_to_strip = False
        self.compute_fcd = cfg.dataset.compute_fcd
        self.name = cfg.dataset.name
        atom_types = list(cfg.dataset.atom_types)
        self.atom_encoder = {s: i for i, s in enumerate(atom_types)}
        self.atom_decoder = atom_types
        self.num_atom_types = len(atom_types)
        self.valencies = [VALENCY[s] for s in atom_types]
        self.atom_weights = {i: WEIGHT[s] for i, s in enumerate(atom_types)}
        self.max_n_nodes = int(cfg.dataset.max_n_nodes)
        self.max_weight = 1000

        # Marginal statistics computed LIVE from the train split (DeFoG formulas).
        self.n_nodes = datamodule.node_counts()
        self.node_types = datamodule.node_types()
        self.edge_types = datamodule.edge_counts()
        self.valency_distribution = datamodule.valency_count(self.max_n_nodes, zinc=True)

        super().complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)


def get_smiles(cfg, datamodule, dataset_infos, evaluate_datasets=False):
    datadir = cfg.dataset.datadir
    root = pathlib.Path(os.path.realpath(__file__)).parents[2]
    out = {}
    for split in ["train", "val", "test"]:
        p = os.path.join(root, datadir, f"{split}_smiles_no_h.npy")
        if os.path.exists(p):
            out[split] = np.load(p).tolist()
        else:
            out[split] = _smiles_from_loader(
                dataset_infos.atom_decoder,
                getattr(datamodule, f"{split}_dataloader")(),
            )
            np.save(p, np.array(out[split]))
    return out


def _smiles_from_loader(atom_decoder, dataloader):
    mols = []
    for data in dataloader:
        dense, node_mask = utils.to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        dense = dense.mask(node_mask, collapse=True)
        X, E = dense.X, dense.E
        for k in range(X.size(0)):
            n = int(torch.sum((X != -1)[k, :]))
            mol = build_molecule_with_partial_charges(X[k, :n].cpu(), E[k, :n, :n].cpu(), atom_decoder)
            sm = mol2smiles(mol)
            if sm is not None:
                mols.append(sm)
    return mols
