# Data

`events.csv.gz` contains the released event-table data. `splits.json` contains fixed subject-level train, validation and test IDs.

Required columns:

```text
dataset,id,time,dv,evid,amt
```

Dose rows use `evid = 1`, `amt > 0` and `dv = 0`. Observation rows use `evid = 0`, `amt = 0` and `dv > 0`.

## Included datasets

The simulated data include one-, two- and three-compartment linear IV-bolus cohorts under single-dose and multidose QD regimens. TID target cohorts are included for strict QD to TID transfer checks.

The ARK source repository provides both `ARKinput.csv` with 3025 subjects and `ARKinput_final.csv` with 2578 subjects. This release uses `ARKinput_final.csv`, the final filtered analysis sample after the source repository inclusion and exclusion filters. The processed rows are converted to the common event-table format used here.

The Tobramycin cohort is the public population PK dataset originally reported by Aarons et al. The released event table uses dose history and concentration observations only.

The MIT license in this repository applies to the code. Public cohort data remain subject to the terms of their original sources.
