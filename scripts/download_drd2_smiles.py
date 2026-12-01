#!/usr/bin/env python
"""Best-effort regeneration of the DRD2 SMILES set for DeFoG, via the ChEMBL REST
API (no chembl_webresource_client dependency -- pure urllib + rdkit).

Mirrors SCULPT's DRD2 pipeline: DRD2 (CHEMBL217) actives with Ki/IC50 and
pchembl_value >= 6, then canonicalize, strip salts (keep largest fragment),
keep 10 <= heavy atoms <= 50, dedup by canonical SMILES.

NOTE: this queries live ChEMBL, so the exact molecule count may differ from the
original 6973-SMILES set (ChEMBL releases drift). It reproduces the same
DRD2-actives *distribution*, which is what the GT-ceiling control needs; for the
head-to-head validity table use the exact baseline file when available.

Writes: data/drd2/raw/DRD2_max50_smiles.txt (one canonical SMILES per line).
"""
import argparse
import json
import os
import time
import urllib.parse
import urllib.request

from rdkit import Chem, RDLogger

BASE = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
TARGET = "CHEMBL217"
MIN_ATOMS, MAX_ATOMS = 10, 50


def fetch_all():
    params = {
        "target_chembl_id": TARGET,
        "standard_type__in": "Ki,IC50",
        "pchembl_value__gte": "6",
        "limit": "1000",
        "offset": "0",
    }
    url = BASE + "?" + urllib.parse.urlencode(params)
    smiles = []
    page = 0
    while url:
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "drd2-dl/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
                break
            except Exception as e:
                print(f"  retry {attempt+1} ({e})")
                time.sleep(3 * (attempt + 1))
        else:
            raise SystemExit("ChEMBL request failed repeatedly.")
        acts = data.get("activities", [])
        for a in acts:
            smi = a.get("canonical_smiles")
            if smi:
                smiles.append(smi)
        page += 1
        print(f"  page {page}: +{len(acts)} activities, {len(smiles)} smiles so far")
        nxt = data.get("page_meta", {}).get("next")
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
    return smiles


def clean(smiles):
    RDLogger.DisableLog("rdApp.*")
    kept = {}
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if len(frags) > 1:  # strip salts / counter-ions -> largest fragment
            mol = max(frags, key=lambda m: m.GetNumAtoms())
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        n = mol.GetNumHeavyAtoms()
        if not (MIN_ATOMS <= n <= MAX_ATOMS):
            continue
        canon = Chem.MolToSmiles(mol)
        kept[canon] = n
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/drd2/raw/DRD2_max50_smiles.txt")
    args = ap.parse_args()

    print("Fetching DRD2 (CHEMBL217) actives from ChEMBL REST ...")
    raw = fetch_all()
    print(f"{len(raw)} raw activity SMILES")
    kept = clean(raw)
    ns = list(kept.values())
    print(f"{len(kept)} unique canonical SMILES with {MIN_ATOMS}<=heavy<={MAX_ATOMS} "
          f"(min {min(ns)}, max {max(ns)}, mean {sum(ns)/len(ns):.1f})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for smi in sorted(kept):
            f.write(smi + "\n")
    print(f"Wrote {len(kept)} SMILES to {args.out}")


if __name__ == "__main__":
    main()
