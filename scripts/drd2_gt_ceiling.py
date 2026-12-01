#!/usr/bin/env python
"""DRD2 ground-truth validity ceiling for DeFoG's graph representation.

The single most important control for the DRD2 validity study: it measures the
MAXIMUM validity achievable on this data with DeFoG's representation, by taking
each real DRD2 SMILES, building DeFoG's graph exactly as the dataset loader does
(RDKit parse, aromaticity preserved -> atom-type + single/double/triple/aromatic
edge classes), and round-tripping it back through DeFoG's own molecule builder:

    build their graph -> build_molecule[/_with_partial_charges] -> SanitizeMol

    strict  : build_molecule                     (no charge correction)   ~ "strict 73%"
    charge  : build_molecule_with_partial_charges (their default)         ~ "relaxed 75%"

If the strict ceiling is ~73%, then 73% is just DRD2's representational difficulty
and the FBD decoder is fine. If the ceiling is ~90%+, the FBD has real headroom.

The build_molecule* / check_valency / mol2smiles helpers below are COPIED VERBATIM
from src/analysis/rdkit_functions.py so this script needs only rdkit + torch (the
module itself pulls wandb / torchmetrics / psi4 which may be absent in the run env).
The graph-construction and 70/15/15 seed-42 split mirror src/datasets/drd2_dataset.py.

Usage:
    python scripts/drd2_gt_ceiling.py [--smiles data/drd2/raw/DRD2_max50_smiles.txt] \
                                      [--split train|all]
"""
import argparse
import os
import re

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT

# --- graph construction settings, identical to src/datasets/drd2_dataset.py ---
AROMATIC_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
KEKULIZED_BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}
SPLIT_SEED, TRAIN_FRAC, VAL_FRAC = 42, 0.70, 0.15

# ============ VERBATIM from src/analysis/rdkit_functions.py ============
bond_dict = [None, Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
             Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
ATOM_VALENCY = {6: 4, 7: 3, 8: 2, 9: 1, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}


def mol2smiles(mol):
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)


def build_molecule(atom_types, edge_types, atom_decoder, verbose=False):
    mol = Chem.RWMol()
    for atom in atom_types:
        a = Chem.Atom(atom_decoder[atom.item()])
        mol.AddAtom(a)
    edge_types = torch.triu(edge_types)
    edge_types[edge_types >= 5] = 0
    all_bonds = torch.nonzero(edge_types)
    for i, bond in enumerate(all_bonds):
        if bond[0].item() != bond[1].item():
            mol.AddBond(bond[0].item(), bond[1].item(),
                        bond_dict[edge_types[bond[0], bond[1]].item()])
    return mol


def build_molecule_with_partial_charges(atom_types, edge_types, atom_decoder, verbose=False):
    mol = Chem.RWMol()
    for atom in atom_types:
        a = Chem.Atom(atom_decoder[atom.item()])
        mol.AddAtom(a)
    edge_types = torch.triu(edge_types)
    edge_types[edge_types >= 5] = 0
    all_bonds = torch.nonzero(edge_types)
    for i, bond in enumerate(all_bonds):
        if bond[0].item() != bond[1].item():
            mol.AddBond(bond[0].item(), bond[1].item(),
                        bond_dict[edge_types[bond[0], bond[1]].item()])
            flag, atomid_valence = check_valency(mol)
            if flag:
                continue
            else:
                assert len(atomid_valence) == 2
                idx = atomid_valence[0]
                v = atomid_valence[1]
                an = mol.GetAtomWithIdx(idx).GetAtomicNum()
                if an in (7, 8, 16) and (v - ATOM_VALENCY[an]) == 1:
                    mol.GetAtomWithIdx(idx).SetFormalCharge(1)
    return mol


def check_valency(mol):
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return True, None
    except ValueError as e:
        e = str(e)
        p = e.find("#")
        e_sub = e[p:]
        atomid_valence = list(map(int, re.findall(r"\d+", e_sub)))
        return False, atomid_valence
# ======================================================================


def read_smiles(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def drd2_splits(smiles):
    rng = np.random.RandomState(SPLIT_SEED)
    perm = rng.permutation(len(smiles))
    n = len(smiles)
    nt, nv = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
    return {"train": [smiles[i] for i in perm[:nt]],
            "val": [smiles[i] for i in perm[nt:nt + nv]],
            "test": [smiles[i] for i in perm[nt + nv:]]}


def parse_mol(smi, aromatic):
    if aromatic:
        return Chem.MolFromSmiles(smi)
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return None
    try:
        mol = Chem.RemoveHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    return mol


def smiles_to_defog_graph(smi, atom_encoder, bonds, aromatic):
    """SMILES -> (atom_types [n], edge_types [n,n]) exactly as drd2_dataset builds
    them. Returns None if the molecule can't be represented (bad parse / unknown
    atom / unknown bond)."""
    mol = parse_mol(smi, aromatic)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    type_idx = []
    for atom in mol.GetAtoms():
        s = atom.GetSymbol()
        if s not in atom_encoder:
            return None
        type_idx.append(atom_encoder[s])
    E = torch.zeros((n, n), dtype=torch.long)
    for bond in mol.GetBonds():
        bt = bond.GetBondType()
        if bt not in bonds:
            return None
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        cls = bonds[bt] + 1  # 1..4, matches bond_dict indexing
        E[a, b] = cls
        E[b, a] = cls
    return torch.tensor(type_idx, dtype=torch.long), E


def ceiling(smiles_list, atom_decoder, bonds, aromatic):
    atom_encoder = {s: i for i, s in enumerate(atom_decoder)}
    total = len(smiles_list)
    representable = 0
    strict_valid, charge_valid = 0, 0
    strict_smiles = set()
    for smi in smiles_list:
        g = smiles_to_defog_graph(smi, atom_encoder, bonds, aromatic)
        if g is None:
            continue
        representable += 1
        atom_types, E = g
        m_strict = build_molecule(atom_types, E.clone(), atom_decoder)
        s_strict = mol2smiles(m_strict)
        if s_strict is not None:
            strict_valid += 1
            strict_smiles.add(s_strict)
        m_charge = build_molecule_with_partial_charges(atom_types, E.clone(), atom_decoder)
        if mol2smiles(m_charge) is not None:
            charge_valid += 1
    return dict(total=total, representable=representable,
                strict=strict_valid, charge=charge_valid,
                strict_unique=len(strict_smiles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", default="data/drd2/raw/DRD2_max50_smiles.txt")
    ap.add_argument("--split", default="train", choices=["train", "all", "val", "test"])
    ap.add_argument("--representation", default="aromatic",
                    choices=["aromatic", "kekulized", "both"],
                    help="aromatic = MOSES/GuacaMol style; kekulized = ZINC/BBAB style")
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    if not os.path.exists(args.smiles):
        raise SystemExit(f"SMILES file not found: {args.smiles}\n"
                         "Run scripts/download_drd2_smiles.py first, or point --smiles at it.")

    all_smiles = read_smiles(args.smiles)
    reps = ["aromatic", "kekulized"] if args.representation == "both" else [args.representation]
    print(f"Source: {args.smiles}")
    print(f"Total SMILES: {len(all_smiles)}\n")

    for rep in reps:
        aromatic = rep == "aromatic"
        bonds = AROMATIC_BONDS if aromatic else KEKULIZED_BONDS
        # derive vocabulary the same way the dataset does (order-invariant for the ceiling)
        counts = {}
        for smi in all_smiles:
            mol = parse_mol(smi, aromatic)
            if mol is None:
                continue
            for atom in mol.GetAtoms():
                counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        atom_decoder = sorted(counts, key=lambda s: (-counts[s], s))
        print(f"########## representation = {rep} ##########")
        print(f"Atom vocabulary ({len(atom_decoder)} types): {atom_decoder}")
        _report(args, all_smiles, atom_decoder, bonds, aromatic)


def _report(args, all_smiles, atom_decoder, bonds, aromatic):

    if args.split == "all":
        subsets = {"ALL": all_smiles}
    else:
        subsets = {args.split.upper(): drd2_splits(all_smiles)[args.split]}
        # always also show the full-set ceiling for context
        subsets["ALL"] = all_smiles

    for name, subset in subsets.items():
        r = ceiling(subset, atom_decoder, bonds, aromatic)
        rep = r["representable"]
        print(f"=== {name} ({r['total']} SMILES) ===")
        print(f"  representable in DeFoG graph : {rep}/{r['total']} "
              f"({100*rep/max(r['total'],1):.2f}%)")
        # ceiling reported over the FULL subset (unrepresentable count as invalid),
        # which is the honest max achievable end-to-end for the representation.
        print(f"  GT-ceiling strict  (build_molecule + Sanitize)          : "
              f"{r['strict']}/{r['total']} = {100*r['strict']/max(r['total'],1):.2f}%")
        print(f"  GT-ceiling charge  (build_molecule_with_partial_charges): "
              f"{r['charge']}/{r['total']} = {100*r['charge']/max(r['total'],1):.2f}%")
        print()


if __name__ == "__main__":
    main()
