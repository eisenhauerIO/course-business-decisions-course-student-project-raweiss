# Replication & Extension of Born, Müller, Schularick & Sedláček (2019)

**ECON 481 — Data Science Computing for Economics, University of Washington**
Raphael Weiss · Autumn 2026

> Born, B., Müller, G. J., Schularick, M., & Sedláček, P. (2019).
> The Costs of Economic Nationalism: Evidence from the Brexit Experiment.
> *The Economic Journal*, 129(623), 2722–2744. https://doi.org/10.1093/ej/uez020

## Question

What did the June 2016 Brexit vote cost the UK economy? The paper treats the
surprise outcome of the referendum as a natural experiment and builds a synthetic
"doppelganger" of the UK from other OECD economies (synthetic control method).
The gap between the UK and its doppelganger after the vote is read as the causal
effect: a UK output loss of 1.7–2.5% of GDP by the end of 2018.

The notebook replicates the synthetic control part of the paper (the VAR part is
not included) and extends it.

## Main findings

- **Replication:** the paper's donor weights and main result are reproduced
  (gap of −2.43% in 2018Q4, the same as in the paper), together with the time
  and country placebos, the end-of-sample test of Andrews (2003) and the
  donor-pool checks.
- **Precision:** almost equally good solutions of the optimization imply gaps
  between −1.9% and −2.4%. Half of the post period in the placebo statistic consists
  of OECD projections; without them, the UK's lead over the placebo countries halves.
- **Extension 1 (new data, Section 6.1):** with the OECD Economic Outlook No. 120
  (December 2026), the 2018Q4 gap shrinks to −0.32% (−1.0% with the paper's
  weights). After the UK left the EU, the gap widens to about −8% by 2025.
- **Extension 2 (other estimators, Section 6.2):** without covariates or with the
  augmented synthetic control method, the loss by the end of 2018 lies between
  3.0% and 3.7% on the paper's data.

## Notebook structure

| Section | Content |
|---|---|
| 1 | Introduction |
| 2 | Identification: the Brexit vote as a natural experiment (with DAGs) |
| 3 | Data |
| 4 | Method: the synthetic control |
| 5 | Replication: main result, placebo and end-of-sample tests, donor pools, identifying assumptions |
| 6 | Extensions: latest data (6.1) and other estimators (6.2) |
| 7 | Discussion and conclusion |
| 8 | References |

Tables and figures are numbered as in the paper. Sections marked **Extension**
go beyond the paper. Within Section 5, smaller checks that the paper does not
report are marked *Extension* at the start of the paragraph and in the code comments.

## Repository structure

```
├── project.ipynb                # main deliverable
├── environment.yml              # conda environment (used by the GitHub workflow)
├── auxiliary/
│   ├── data.py                  # loads both OECD editions, builds outcome and covariates
│   ├── scm.py                   # synthetic control estimator (translation of the authors' MATLAB code)
│   ├── results.py               # all estimations, with a cache in data/processed/
│   ├── plots.py                 # all figures (saved to files/)
│   └── dags.py                  # causal graphs of Section 2
├── data/
│   ├── raw/BMSS_replication/    # authors' replication package (data and MATLAB code, SCM part)
│   ├── raw/oecd_eo120/          # OECD Economic Outlook No. 120, downloaded Dec 8, 2026
│   └── processed/               # stored estimation results (CSV/JSON)
├── files/                       # exported figures
└── tests/                       # import tests for the auxiliary modules
```

## How to run

The notebook was run with Python 3.12.

```bash
conda env create -f environment.yml
conda activate brexit-synthetic-control
jupyter lab project.ipynb
```

All estimations are stored in `data/processed/`, so the notebook runs in about
15 seconds and needs no optimization. To estimate everything again, set
`RECOMPUTE = True` in the first code cell (about 25 minutes) or delete
`data/processed/`. Recomputing Section 6.2 requires the package `pysyncon`, which is
not needed when the stored results are read.

## Data

- **OECD Economic Outlook No. 104 (November 2018):** the paper's data, taken from
  the authors' replication package (`data_eo_nov_2018.xlsx`). The notebook checks
  that the series match the authors' saved MATLAB data.
- **OECD Economic Outlook No. 120 (December 2026):** OECD Data Explorer, dataset
  `DSD_EO@DF_EO`, retrieved December 8, 2026. Hungary has no quarterly national
  accounts in this edition, and real GDP is measured in the prices of a more recent
  base year (see Section 6.1).

## Note on the code

The original data and MATLAB code come from the authors' replication package (EJ
supplementary materials). The Python code is a translation of the authors' MATLAB
code, written with the help of an AI assistant (Claude), and was checked against the
authors' saved results.
