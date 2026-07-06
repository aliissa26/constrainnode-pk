# Results

This folder contains small metric tables used to check reproduced runs.

The PyTorch commands in `main.py` regenerate neural-model outputs from the released event table and fixed splits. Small numerical differences can occur across hardware, random seeds and PyTorch versions.

Metric columns use plain names.

```text
logrmse_ipred
mdape_auc_pct
mdape_cmax_pct
pi95_pct
npde_mean
npde_sd
```

`eb_ablation.csv` records the strict QD to TID empirical-Bayes diagnostic. The pre-EB row for ConstrainNODE-PK has `NA` for `npde_mean` because that value was not retained in the run log. It is left as `NA` rather than inferred.

`ml_baseline_suite.csv` contains two summaries. The full eight-dataset POP calibration summary has NPDE spread values. The strict QD to TID multidose summary only reports PI95 deviation because that is the transfer summary retained from the rebuttal runs.
