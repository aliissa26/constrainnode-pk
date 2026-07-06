# ConstrainNODE-PK

PyTorch code for **A Structure-Constrained Neural Simulator for Population PK under Regimen Shift (ConstrainNODE-PK)**.

This repository is a compact release for checking the paper runs and for applying the same neural models to other linear IV-bolus event tables. It includes ConstrainNODE-PK, the matched neural baselines, processed event-table inputs, fixed subject splits, synthetic-data generation code, diagnostics and reference metric tables.

ConstrainNODE-PK is intended for population PK simulation under linear IV-bolus dosing. It is not a bedside dose-selection system.

## Repository layout

```text
data.py          event-table loading, synthetic generation and fixed splits
model.py         ConstrainNODE-PK, Kernel-MLP and DoseJump-NODE
train.py         training loop and empirical-Bayes calibration
diagnostics.py   IPRED, POP, NPDE, PI95, transfer and exposure diagnostics
main.py          command-line entry point
configs/         JSON configs for the paper datasets
data/            processed event table and subject splits
results/         metric tables used for paper checks
nlme/            nlmixr2 reference templates
```

## Data format

All datasets use one long event table.

```text
dataset,id,time,dv,evid,amt
```

`evid = 1` denotes a dose row with `amt > 0` and `dv = 0`. `evid = 0` denotes an observation row with `amt = 0` and `dv > 0`.

Bundled data files are kept in `data/`.

```text
events.csv.gz
dataset_counts.csv
splits.json
```

The event table includes the six simulated source cohorts, the TID target cohorts used for strict transfer checks, the filtered ARK iohexol analysis cohort and the Tobramycin cohort. The public ARK data use `ARKinput_final.csv`, with 2578 subjects after the source repository filters.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick checks

```bash
python main.py list-data
python main.py check-data
python main.py paper-suite
```

## Generate synthetic event tables

```bash
python main.py make-data --out outputs/synthetic_events.csv.gz --splits outputs/synthetic_splits.json
```

## Train

```bash
python main.py train --config configs/drug2c_multi_qd.json --out-dir outputs/drug2c_multi_qd
```

To train a matched neural baseline from the same config:

```bash
python main.py train \
  --config configs/drug2c_multi_qd.json \
  --model kernel_mlp \
  --out-dir outputs/drug2c_multi_qd_kernel
```

Accepted model names are shown below.

```text
constrainnode_pk
kernel_mlp
dosejump_node
```

## Evaluate

```bash
python main.py evaluate \
  --config configs/drug2c_multi_qd.json \
  --checkpoint outputs/drug2c_multi_qd/constrainnode_pk.pt \
  --out outputs/drug2c_multi_qd_metrics.csv
```

## Strict QD to TID transfer

```bash
python main.py transfer \
  --source-config configs/drug2c_multi_qd.json \
  --target-dataset drug2c_multi_tid \
  --checkpoint outputs/drug2c_multi_qd/constrainnode_pk.pt \
  --out outputs/drug2c_qd_to_tid_metrics.csv
```

In this protocol, subject latents are inferred from the QD source data. TID concentrations are used only for scoring.

## Results

Small CSV files in `results/` store the paper-facing metric tables and rebuttal-period checks. They let a reader inspect the reference values without retraining every model. New runs can be written to `outputs/`, which is ignored by Git.

## NLME references

The `nlme/` folder contains nlmixr2 model templates matching the reference model families described in the paper. These templates are included for transparency. The PyTorch code does not require R or nlmixr2.

## Scope

The current implementation targets linear IV-bolus PK. The unmodified model is not suitable for oral absorption, finite infusions, nonlinear or saturable kinetics, strong time-varying covariates or settings where the structural assumptions have not been re-derived.

## License and data terms

The MIT license applies to the code in this repository. Public cohort data remain subject to the terms of their original sources.
