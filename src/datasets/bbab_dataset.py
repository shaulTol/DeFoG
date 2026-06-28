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
from src.analysis.rdkit_functions import compute_molecular_metrics


# Atom / bond tables. BBAB (a ZINC tranche) contains 12 heavy-atom types.
# Order is fixed here and mirrored by BBABinfos; the local stats in BBABinfos
# were computed against exactly this ordering (see scripts/bbab_stats).
BBAB_TYPES = {"C": 0, "O": 1, "N": 2, "S": 3, "F": 4, "Cl": 5,
              "P": 6, "Br": 7, "B": 8, "I": 9, "Sn": 10, "Si": 11}
BBAB_ATOM_DECODER = ["C", "O", "N", "S", "F", "Cl", "P", "Br", "B", "I", "Sn", "Si"]
# Kekulized -> single/double/triple only (no aromatic class), matching DeFoG ZINC.
BBAB_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}

# Split fractions / seed. Mirrors the SCULPT-side BBAB convention (80/10/10, seed 42).
BBAB_NPY = "BBAB.npy"
SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.8, 0.1


class RemoveYTransform:
    def __call__(self, data, return_y=False):
        if return_y:
            return torch.zeros((1, 0), dtype=torch.float)
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


def bbab_splits(smiles):
    """Deterministic 80/10/10 split, seed 42. Identical logic must be used by the
    stats script so the hardcoded distributions match the train split exactly."""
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


def mol_from_smiles(smile):
    """SMILES -> kekulized, H-stripped RDKit mol. Returns None on failure.
    Same sequence as DeFoG's ZINC loader."""
    mol = Chem.MolFromSmiles(smile, sanitize=False)
    if mol is None:
        return None
    try:
        mol = Chem.RemoveHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    return mol


class BBABDataset(InMemoryDataset):
    """ZINC-BBAB tranche (~13.4k drug-like molecules, 7-19 heavy atoms).

    The raw data is a dict keyed by SMILES (``BBAB.npy``); graphs are built by
    parsing those SMILES with RDKit (same path as the ZINC loader). Place
    ``BBAB.npy`` under ``<root>/raw/`` before first run.
    """

    def __init__(self, root, split="train", remove_h=True, aromatic=False,
                 transform=None, pre_transform=None, pre_filter=None):
        assert split in ["train", "val", "test"]
        self.remove_h = remove_h
        self.aromatic = aromatic
        super().__init__(root, transform, pre_transform, pre_filter)
        self.file_idx = {"train": 0, "val": 1, "test": 2}[split]
        self.data, self.slices = torch.load(self.processed_paths[self.file_idx])

    @property
    def raw_file_names(self):
        return [BBAB_NPY]

    @property
    def processed_file_names(self):
        return ["train.pt", "val.pt", "test.pt"]

    def download(self):
        raw_npy = osp.join(self.raw_dir, BBAB_NPY)
        if not osp.exists(raw_npy):
            raise FileNotFoundError(
                f"BBAB raw file not found at {raw_npy}. Copy BBAB.npy there first "
                f"(e.g. from GRASSY-Net/datasets/ZINC_tranches/BBAB/BBAB.npy)."
            )

    def process(self):
        RDLogger.DisableLog("rdApp.*")
        raw_npy = osp.join(self.raw_dir, BBAB_NPY)
        data_dict = np.load(raw_npy, allow_pickle=True).item()
        all_smiles = list(data_dict.keys())
        splits = bbab_splits(all_smiles)

        n_bond_classes = len(BBAB_BONDS) + 1  # +1 for the no-bond class (index 0)

        for split in ["train", "val", "test"]:
            smiles_list = splits[split]
            print(f"Processing BBAB {split}: {len(smiles_list)} molecules")

            data_list = []
            kept_smiles = []
            dropped = 0
            for idx, smile in enumerate(tqdm(smiles_list)):
                mol = mol_from_smiles(smile)
                if mol is None:
                    dropped += 1
                    continue

                N = mol.GetNumAtoms()
                type_idx = []
                ok = True
                for atom in mol.GetAtoms():
                    sym = atom.GetSymbol()
                    if sym not in BBAB_TYPES:
                        ok = False
                        break
                    type_idx.append(BBAB_TYPES[sym])
                if not ok:
                    dropped += 1
                    continue

                row, col, edge_type = [], [], []
                bond_ok = True
                for bond in mol.GetBonds():
                    bt = bond.GetBondType()
                    if bt not in BBAB_BONDS:
                        bond_ok = False
                        break
                    start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    row += [start, end]
                    col += [end, start]
                    edge_type += 2 * [BBAB_BONDS[bt] + 1]
                if not bond_ok:
                    dropped += 1
                    continue

                edge_index = torch.tensor([row, col], dtype=torch.long)
                edge_type = torch.tensor(edge_type, dtype=torch.long)
                edge_attr = F.one_hot(edge_type, num_classes=n_bond_classes).to(torch.float)

                if edge_index.numel() > 0:
                    perm = (edge_index[0] * N + edge_index[1]).argsort()
                    edge_index = edge_index[:, perm]
                    edge_attr = edge_attr[perm]

                x = F.one_hot(torch.tensor(type_idx), num_classes=len(BBAB_TYPES)).float()
                y = torch.zeros(size=(1, 0), dtype=torch.float)

                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                            idx=idx)

                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)

                data_list.append(data)
                # canonical SMILES of the kekulized/parsed graph for FCD/novelty
                csmile = mol2smiles(mol)
                kept_smiles.append(csmile if csmile is not None else smile)

            print(f"  kept {len(data_list)}, dropped {dropped}")
            torch.save(self.collate(data_list),
                       osp.join(self.processed_dir, f"{split}.pt"))
            # cache split SMILES next to the processed dir for get_smiles()
            np.save(osp.join(self.root, f"{split}_smiles_no_h.npy"),
                    np.array(kept_smiles))


class BBABDataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.datadir = cfg.dataset.datadir
        self.remove_h = cfg.dataset.remove_h
        self.aromatic = getattr(cfg.dataset, "aromatic", False)
        transform = RemoveYTransform()

        base_path = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root_path = os.path.join(base_path, self.datadir)
        datasets = {
            split: BBABDataset(
                split=split, root=root_path, remove_h=self.remove_h,
                aromatic=self.aromatic, transform=transform,
            )
            for split in ["train", "val", "test"]
        }
        train_len = len(datasets["train"])
        val_len = len(datasets["val"])
        test_len = len(datasets["test"])
        print(f"BBAB sizes: train {train_len}, val {val_len}, test {test_len}")
        super().__init__(cfg, datasets)


class BBABinfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg, recompute_statistics=False):
        self.remove_h = cfg.dataset.remove_h
        self.aromatic = getattr(cfg.dataset, "aromatic", False)
        self.need_to_strip = False
        self.compute_fcd = cfg.dataset.compute_fcd
        self.name = "bbab"

        self.atom_encoder = dict(BBAB_TYPES)
        self.atom_decoder = list(BBAB_ATOM_DECODER)
        self.num_atom_types = len(BBAB_TYPES)  # 12

        # max valencies by atom (C O N S F Cl P Br B I Sn Si)
        self.valencies = [4, 2, 3, 6, 1, 1, 5, 1, 3, 1, 4, 4]
        self.atom_weights = {
            0: 12, 1: 16, 2: 14, 3: 32, 4: 19, 5: 35.5,
            6: 31, 7: 80, 8: 11, 9: 127, 10: 119, 11: 28,
        }
        self.max_n_nodes = 19
        self.max_weight = 500

        # --- statistics computed on the train split (seed-42 80/10/10), via the
        #     same formulas as abstract_dataset.{node_counts,node_types,
        #     edge_counts,valency_count}. Recompute with recompute_statistics=True. ---
        self.n_nodes = torch.tensor([
            0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00,
            0.000000e+00, 0.000000e+00, 8.264463e-05, 2.479339e-04, 6.611570e-04,
            5.785124e-04, 2.809917e-03, 8.099173e-03, 6.694215e-02, 1.357851e-01,
            2.540496e-01, 2.691736e-01, 2.180992e-01, 4.330578e-02, 1.652893e-04,
        ])
        self.node_types = torch.tensor([
            6.111584e-01, 1.855474e-01, 1.778330e-01, 1.968136e-02, 4.378294e-03,
            5.450407e-04, 3.234308e-04, 2.216100e-04, 2.216100e-04, 4.192621e-05,
            2.994729e-05, 1.796838e-05,
        ])
        self.edge_types = torch.tensor([
            8.579313e-01, 1.147489e-01, 2.730587e-02, 1.390777e-05,
        ])
        self.valency_distribution = torch.zeros(3 * self.max_n_nodes - 2)
        self.valency_distribution[:7] = torch.tensor([
            0.000000e+00, 1.412614e-01, 4.363620e-01, 2.507008e-01, 1.576905e-01,
            3.234308e-04, 1.366195e-02,
        ])

        super().complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)

        if recompute_statistics:
            np.set_printoptions(suppress=True, precision=6)
            self.n_nodes = datamodule.node_counts()
            print("Distribution of number of nodes", self.n_nodes)
            np.savetxt("n_counts.txt", self.n_nodes.numpy())
            self.node_types = datamodule.node_types()
            print("Distribution of node types", self.node_types)
            np.savetxt("atom_types.txt", self.node_types.numpy())
            self.edge_types = datamodule.edge_counts()
            print("Distribution of edge types", self.edge_types)
            np.savetxt("edge_types.txt", self.edge_types.numpy())
            valencies = datamodule.valency_count(self.max_n_nodes, zinc=True)
            print("Distribution of the valencies", valencies)
            np.savetxt("valencies.txt", valencies.numpy())
            self.valency_distribution = valencies
            assert False, "Statistics recomputed; paste them into BBABinfos and rerun."


def get_smiles(cfg, datamodule, dataset_infos, evaluate_datasets=False):
    return {
        split: _load_split_smiles(cfg, datamodule, dataset_infos, split, evaluate_datasets)
        for split in ["train", "val", "test"]
    }


def _load_split_smiles(cfg, datamodule, dataset_infos, split_key, evaluate_dataset=False):
    datadir = cfg.dataset.datadir
    atom_decoder = dataset_infos.atom_decoder
    root_dir = pathlib.Path(os.path.realpath(__file__)).parents[2]
    smiles_path = os.path.join(root_dir, datadir, f"{split_key}_smiles_no_h.npy")

    if os.path.exists(smiles_path):
        print(f"BBAB {split_key} smiles found.")
        smiles = np.load(smiles_path).tolist()
    else:
        # Fall back to reconstructing from the loader (process() normally caches them).
        print(f"Computing BBAB {split_key} smiles from loader...")
        smiles = _compute_smiles_from_loader(atom_decoder, _loader_for(datamodule, split_key))
        np.save(smiles_path, np.array(smiles))
    return smiles


def _loader_for(datamodule, split_key):
    return {
        "train": datamodule.train_dataloader,
        "val": datamodule.val_dataloader,
        "test": datamodule.test_dataloader,
    }[split_key]()


def _compute_smiles_from_loader(atom_decoder, dataloader):
    mols_smiles = []
    for data in dataloader:
        dense_data, node_mask = utils.to_dense(
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        dense_data = dense_data.mask(node_mask, collapse=True)
        X, E = dense_data.X, dense_data.E
        for k in range(X.size(0)):
            n = int(torch.sum((X != -1)[k, :]))
            atom_types = X[k, :n].cpu()
            edge_types = E[k, :n, :n].cpu()
            mol = build_molecule_with_partial_charges(atom_types, edge_types, atom_decoder)
            smile = mol2smiles(mol)
            if smile is not None:
                mols_smiles.append(smile)
    return mols_smiles
