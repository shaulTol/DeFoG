# DeFoG on DRD2 — validity-ceiling probe vs the SCULPT FBD decoder

Goal: establish DeFoG's validity ceiling on DRD2 (unconditional generation) to
determine whether the FBD decoder's 73% strict / 75% charge-corrected validity is
a method deficiency or just DRD2's difficulty. **Report the GT-ceiling first — it
bounds everything.**

## TL;DR results (no GPU needed — done)

The GT-ceiling depends almost entirely on the **bond representation**:

| Representation                 | GT-ceiling strict | GT-ceiling charge-corrected |
|--------------------------------|-------------------|-----------------------------|
| **Aromatic** (MOSES/GuacaMol)  | **87.1 %**        | 87.8 %                      |
| **Kekulized** (ZINC/BBAB)      | **99.2 %**        | 99.9 %                      |

(train split, 4 853 SMILES; ALL-set numbers within 0.2 pts.)

**94 % of the aromatic-representation loss is kekulization-on-rebuild failures**
(851 of 906): building a molecule from non-aromatic atoms + AROMATIC bonds and
then `SanitizeMol` fails to re-kekulize fused/hetero-aromatic drug rings. The
kekulized representation sidesteps this entirely (single/double/triple only).

**Interpretation.** `90 %` strict validity is **not attainable** on DRD2 with the
aromatic representation (ceiling 87 %), but **is** attainable (99 %) with the
kekulized one. So the right FBD comparison is against the ceiling of whichever
representation the FBD uses:
- if FBD is aromatic → 73 % vs an 87 % ceiling (~14 pt headroom),
- if FBD is kekulized → 73 % vs a 99 % ceiling (~26 pt headroom).

## Headline table (COMPLETE — trained on moriah, 1× L40S)

Best DeFoG config = η=200, ω=0.5, 500 sample steps (see full sweep below).

| | task | budget | strict validity | GT-ceiling |
|---|---|---|---|---|
| SCULPT FBD — kekulized `b5bond` (champion) | reconstruction | ~1200 ep / ~16 h | 93.6 % | 99.2 % |
| **DeFoG — kekulized (1200 ep, epoch-matched)** | generation | 1200 ep / 8h14m | **94.9 %** (charge 96.2 %) | 99.2 % |
| DeFoG — kekulized (1000 ep) | generation | 1000 ep / 7h20m | 92.1 % (charge 93.6 %) | 99.2 % |
| DeFoG — kekulized (300 ep, under-trained) | generation | 300 ep / 2h20m | 81.8 % | 99.2 % |
| SCULPT FBD — aromatic (old baseline) | reconstruction | — | 73 % | 84.7 % |
| DeFoG — aromatic (300 ep) | generation | 300 ep | 71.4 % | 87.1 % |

**Epoch-matched (~1200 ep), DeFoG slightly EXCEEDS the FBD.** DeFoG generation 94.9 %
strict / 96.2 % charge vs FBD reconstruction 93.6 % strict — both ~94–96 % of the 99.2 %
ceiling, and DeFoG does it on the *harder* task (noise→molecule vs real-molecule→graph).
DeFoG validity kept climbing with training (300→1000→1200 ep = 81.8→92.1→94.9 % strict),
so the earlier "FBD ≫ DeFoG" gap was pure DeFoG under-training. Net: neither model is
deficient on DRD2; the 73 % was entirely the aromatic-bond representation penalty.

**Conclusion (CORRECTED — the 73 % FBD figure was the AROMATIC baseline).** The
SCULPT FBD was since kekulized: champion `b5bond` reaches **93.6 % strict**
reconstruction validity (73 → 91.7 → 93.6 % with tuned sampler). On the matched
kekulized representation (ceiling 99.2 %): **FBD 93.6 % (reconstruction) vs DeFoG
81.8 % (generation)** — the FBD is *not* deficient; kekulized it is the stronger
decoder (94 % of ceiling vs DeFoG's 83 %). The 73 % was purely the aromatic-bond
representation penalty. Caveat: FBD = reconstruction (real latent → graph),
DeFoG = unconditional generation (noise → graph) — related but different tasks.

### Full sampler sweep (1000 unconditional samples each)

| repr | η | ω | steps | strict | charge | uniq | novelty |
|---|---|---|---|---|---|---|---|
| aromatic  | 200 | 0.5 |  50 | 45.5 | 47.9 | 100  | 100  |
| aromatic  |   0 | 0   |  50 | 41.6 | 44.5 | 100  | 100  |
| aromatic  | 200 | 0.5 | 100 | 58.1 | 59.9 | 99.7 | 99.8 |
| aromatic  | 200 | 0.5 | 500 | **71.4** | 72.2 | 99.2 | 99.7 |
| kekulized | 200 | 0.5 |  50 | 64.8 | 70.6 | 99.7 | 100  |
| kekulized |   0 | 0   |  50 | 41.9 | 48.8 | 99.8 | 99.8 |
| kekulized | 200 | 0.5 | 100 | 78.2 | 80.5 | 99.6 | 100  |
| kekulized | 200 | 0.5 | 500 | **81.8** | 83.7 | 99.5 | 99.4 |

Training budget: 300 epochs / ~22,800 steps / **~2h20m** on 1× L40S (batch 64);
most wall-time is periodic val sampling (pure training ~6 min). Compare FBD:
~700 epochs / ~16 h. Data: regenerated 6934-SMILES DRD2 set (see below).

Trends: more steps ⇒ higher validity (50→500 is +26 pts aromatic, +17 pts kek);
η=200/ω=0.5 ≫ η=0/ω=0 (+15–30 pts); kekulized ≫ aromatic at every matched setting.

## Data

`data/drd2/raw/DRD2_max50_smiles.txt` — **6 934** unique canonical DRD2 (CHEMBL217)
actives, 10–50 heavy atoms (mean 30.0), regenerated from live ChEMBL via
`scripts/download_drd2_smiles.py`. This is within 0.6 % of the baseline's stated
6 973 (ChEMBL drift). **For the exact head-to-head validity table, drop in the
original baseline `DRD2_max50_smiles.txt` and re-run** — the loaders/ceiling are
data-file-agnostic. Auto-derived vocabulary: 13 atom types
`[C, N, O, F, S, Cl, Br, I, H, B, Si, Se, Te]`. Split 70/15/15, seed 42 →
4853 / 1040 / 1041.

## Reproduce the GT-ceiling (seconds, rdkit only)

```bash
python scripts/drd2_gt_ceiling.py --split train --representation both
```

## Train → sample → report (needs a CUDA GPU + full DeFoG env)

From `src/`, aromatic (MOSES/GuacaMol-matched, per the task spec):

```bash
cd src
# aromatic run (dataset default aromatic=True)
python main.py +experiment=drd2 dataset=drd2 \
    train.n_epochs=500 sample.eta=200 sample.omega=0.5 sample.sample_steps=50
```

Also run the kekulized variant (fair ~99%-ceiling comparison):

```bash
python main.py +experiment=drd2 dataset=drd2 dataset.aromatic=False \
    train.n_epochs=500 sample.eta=200 sample.omega=0.5 sample.sample_steps=50
```

Sampler sweeps requested by the task (override on the CLI):
- start-dist is NOT the variable; native marginal mode is used (`model.transition=marginal`).
- report η=200,ω=0.5 **and** η=0,ω=0: add `sample.eta=0 sample.omega=0`.
- report n_steps 50 (default) and 100 / 500: add `sample.sample_steps=100` (or `500`).

Final-model sampling generates ≥1000 molecules unconditionally
(`general.final_model_samples_to_generate=1000`) and DeFoG prints, on the
generated set:
- **Validity** = strict RDKit `SanitizeMol` (`build_molecule`, no correction) → matches "strict 73%".
- **Relaxed Validity** = `build_molecule_with_partial_charges` (their default) → matches "relaxed 75%".
- **Uniqueness**, **Novelty** (vs train SMILES).

Record epochs / steps / wall-time for the training-budget comparison
(FBD baseline: ~700 epochs / ~16 h on one GPU).

## Files added

- `src/datasets/drd2_dataset.py` — DRD2 dataset module (auto-derived vocab/stats,
  aromatic **or** kekulized via `dataset.aromatic`, 70/15/15 seed 42). Registered
  in `src/main.py`.
- `configs/dataset/drd2.yaml`, `configs/experiment/drd2.yaml` — based on
  moses/guacamol; 12 layers, `extra_features='rrwp'`, `ExtraMolecularFeatures`,
  marginal transition/source, `lambda_train=[5,0]`.
- `scripts/drd2_gt_ceiling.py` — GT-ceiling round-trip (both representations).
- `scripts/download_drd2_smiles.py` — ChEMBL regenerator (pure urllib + rdkit).
