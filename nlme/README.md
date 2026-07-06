# NLME reference templates

This folder documents the nlmixr2 reference model structures used for the paper.

The NLME references used the same event-table inputs and the same subject-level train, validation and test splits as the neural models. No demographic or laboratory covariates were added.

For simulated cohorts, the reference was fit in the correct linear IV-bolus mechanistic family. Drug1C used a one-compartment model, Drug2C used a two-compartment model and Drug3C used a three-compartment model.

For public cohorts, a small set of plausible linear IV-bolus compartmental models was fit on training data. Structure was selected using validation IPRED logRMSE only. Held-out test subjects were not used for structural selection or population-parameter estimation.

These files are reference templates. The PyTorch pipeline in the main repository does not require R or nlmixr2.
