# Problematic Smartphone Use and Contextual Educational Screen-Time Interactions in Adolescent Oppositional Defiant Disorder

**Explainable Machine Learning and Logistic Regression Analysis of a Nationwide Korean Survey (NMHSK-CA 2022)**

[![Python 3.10.16](https://img.shields.io/badge/python-3.10.16-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)
[![Reporting: STROBE & TRIPOD+AI](https://img.shields.io/badge/reporting-STROBE%20%26%20TRIPOD%2BAI-8a2be2.svg)](https://www.tripod-statement.org/)

Official analysis code repository for the manuscript:

> Ryemi Do†, Daehyeon Choe†, Seungbin Oh, Soyeon Kim, Hewoen Sim, Sumin Hwang, Sohyun Park, Chae Rim Lee, Hyoun-Joong Kong\*, Bung-Nyun Kim\*.
> **Problematic Smartphone Use and Contextual Educational Screen-Time Interactions in Adolescent Oppositional Defiant Disorder: Explainable Machine Learning and Logistic Regression Analysis of a Nationwide Korean Survey.** (2026, submitted).
>
> † Co-first authors | \* Co-corresponding authors

This repository provides the complete, leakage-free Python implementation of our two-track analytic pipeline: prevalence-preserving nested $5 \times 5$-fold cross-validation across eight supervised classifiers, survey-cluster-grouped validation across 1,090 survey clusters, post-hoc out-of-fold TreeSHAP attribution and stratum-dilution auditing, co-primary lifetime and current-active ODD hierarchical multivariable logistic regression, multinomial and two-parent heterogeneity testing, SAS-SV item-overlap stripping, psychiatric comorbidity adjustment (caregiver K-DBDRS 18-item DSM-5 ADHD plus youth KSADS-COMP mood and anxiety disorders), G-computation standardized risk differences and dose-response curves, complex survey-weighted domain regression, and an in-memory synthetic verification suite.

**No participant-level data or data directories are included in this repository.**

---

## Contents

- [Highlights](#highlights)
- [Two-Track Analytic Workflow](#two-track-analytic-workflow)
- [Repository Structure](#repository-structure)
- [System Requirements and Installation](#system-requirements-and-installation)
- [Quick Verification Without Restricted Survey Data](#quick-verification-without-restricted-survey-data)
- [Reproducing Full Manuscript Results With Authorized NMHSK-CA 2022 Access](#reproducing-full-manuscript-results-with-authorized-nmhsk-ca-2022-access)
- [Data Availability](#data-availability)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Highlights

- **Nationwide Diagnostic Cohort & Survey-Weighted Prevalence**:
  Drawn from the 2022 National Mental Health Survey of Korea, Child and Adolescent (NMHSK-CA 2022; nationwide household probability fieldwork conducted **September 2022–February 2023**, **59.94% response rate**, $N = 6,275$ youth aged 6–17 years $\rightarrow$ **$N = 3,382$ adolescents aged 12–17 years** across **43 design strata** and **1,090 survey clusters**, design $\text{df} = 1,047$). Self-administered computerized KSADS-COMP identified **177 lifetime DSM-5 ODD cases** (**5.2%** unweighted; **5.7%** survey-weighted, 95% CI 4.7%–7.0%), comprising **115 current active ODD cases** (**3.4%** unweighted; **3.7%** survey-weighted, 95% CI 2.9%–4.8%) and **62 past-only remitted ODD cases** (**1.8%** unweighted; **2.0%** survey-weighted, 95% CI 1.4%–2.8%), alongside 3,205 never-ODD controls. Complete-case parametric models analyzed **$N = 3,355$** adolescents for lifetime ODD (retaining 100% of all 177 ODD cases; all 27 participants missing combined parental education were non-ODD controls, Fisher's exact $p = 0.398$) and **$N = 3,293$** for co-primary **current active ODD vs. clean never-ODD controls** ($n = 115$ vs. $3,178$).

- **Track 1 — Prevalence-Preserving Nested $5 \times 5$ Machine Learning, Survey-Cluster Validation & SAS-SV Item-Overlap Checks**:
  Evaluated under natural 5.2% prevalence (zero synthetic oversampling or class-weight distortion) across 15 candidate multidomain predictors representing unregistered literature-motivated clinical hypotheses (`Table 2`):

  | Classifier | Pooled Out-of-Fold AUROC (95% CI) | w/o PSU AUROC (95% CI) | Paired Bootstrap $\Delta$AUROC (95% CI; $p$) | Pooled AUPRC (95% CI) | 1,090-Survey-Cluster Grouped AUROC (95% CI) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **CatBoost** | **0.857 (0.827–0.883)** | 0.834 (0.801–0.865) | **+0.023 (+0.008 to +0.039; $p = 0.005$)** | **0.323 (0.267–0.394)** | 0.844 (0.811–0.874) |
  | **Linear SVM** | 0.852 (0.822–0.880) | 0.819 (0.785–0.851) | +0.033 (+0.018 to +0.048; $p = 0.001$) | 0.292 (0.243–0.363) | 0.845 (0.812–0.875) |
  | **Logistic Regression** | 0.851 (0.822–0.878) | 0.816 (0.783–0.848) | +0.035 (+0.018 to +0.052; $p = 0.001$) | 0.298 (0.248–0.368) | **0.846 (0.814–0.875)** |
  | **XGBoost** | 0.850 (0.820–0.877) | 0.828 (0.793–0.859) | +0.022 (+0.006 to +0.039; $p = 0.011$) | 0.309 (0.254–0.383) | 0.835 (0.800–0.866) |
  | **Random Forest** | 0.850 (0.820–0.877) | 0.837 (0.806–0.866) | +0.013 (+0.001 to +0.025; $p = 0.035$) | 0.300 (0.250–0.370) | 0.842 (0.809–0.872) |

  Omitting problematic smartphone use (PSU; SAS-SV total score) significantly reduced out-of-fold AUROC in 7 of 8 classifiers under individual-level CV and 6 of 8 classifiers under strict 1,090-survey-cluster-grouped CV (`StratifiedGroupKFold`, zero survey-cluster overlap across outer or inner folds). Stripping affective/conflict SAS-SV items (`SAS1_5` withdrawal agitation and `SAS1_10` family criticism in the 8-item score [$\alpha = 0.931$]; additionally stripping `SAS1_2` concentration difficulty and `SAS1_7` persistence despite problems in the 6-item compulsive core [$\alpha = 0.906$]) preserved or increased discrimination (`CatBoost` OOF AUROC = **0.858** [8-item] and **0.860** [6-item], $\Delta\text{AUROC} = +0.024$ to $+0.026$, $p \le 0.001$).

- **Post-Hoc Out-of-Fold TreeSHAP Attribution & Stratum Dilution Audit (`Table 3`, `Figure 3`)**:
  In `CatBoost`, **PSU ranked #1** (mean $|\text{SHAP}| = 0.580 \pm 0.333$ log-odds; **22.6%** of total $|\text{SHAP}|$), **cyberbullying victimization ranked #2**, and **daily educational electronic-device screen time (`ST1_4`) ranked #3–#5** ($0.261 \pm 0.240$; **10.2%**, highest among all four screen-time modalities: educational 10.2% vs. SNS 6.1%, video/streaming 3.0%, and gaming 2.3%). Exact convex decomposition of the $3,382 \times 15 \times 15$ TreeSHAP interaction tensor showed why global sample-wide $2\mathbb{E}[|\Phi_{i,j}|]$ appears modest ($0.0207$ log-odds for `st_edu x parent_edu_college`): **81.5%** of the cohort ($n = 2,755/3,382$) resides in the $<3\text{ h/day}$ regime ($0.0133$ log-odds), whereas the **4.04-fold larger** interaction magnitude in the $\ge 3\text{ h/day}$ regime ($0.0536$ log-odds, $n = 627$ [18.5%]) receives only an 18.5% population weight ($0.8146 \times 0.01327 + 0.1854 \times 0.05359 = 0.02075$).

- **Track 2 — Co-Primary Lifetime & Current Active ODD Hierarchical Logistic Regression (`Table 4`, `Figure 4`)**:
  Retaining monthly household income (`income_100m`) and adjusting directly for cyberbullying victimization (`cyb_vic`):
  - **Baseline `Model 1`**: In Lifetime ODD ($N = 3,355$, $k = 8$, $\text{EPV} = 22.1$, $C = 0.843$), PSU ($\text{aOR} = 2.16$ per +1 SD, 95% CI 1.80–2.59, $p < 0.001$), educational screen time $\ge 3\text{ h/day}$ ($\text{aOR} = 2.89$, 95% CI 2.04–4.10, $p < 0.001$), and cyberbullying victimization ($\text{aOR} = 4.23$, 95% CI 2.94–6.09, $p < 0.001$) were strongly associated with ODD, with concordant estimates in co-primary **Current Active ODD vs. Clean Never-ODD** ($N = 3,293$, $n = 115$, $C = 0.855$: PSU $\text{aOR} = 2.32$, educational screen time $\ge 3\text{ h/day}$ $\text{aOR} = 3.13$, cyberbullying victimization $\text{aOR} = 4.00$; all $p < 0.001$).
  - **Simultaneous Interaction `Model 2`** (retaining `income_100m` and `cyb_vic`; Lifetime ODD $k = 12$, $\text{EPV} = 14.8$, $C = 0.863$, 3-df LRT $\chi^2 = 24.10, p < 0.001$, survey-weighted Korn-Graubard $F[3, 1045] = 9.35, p < 0.001$; Current Active ODD $C = 0.882$, 3-df LRT $\chi^2 = 15.80, p = 0.0012$, survey-weighted $F[3, 1045] = 7.10, p = 0.0001$):

  | Effect Modifier of Educational Screen Time ($\ge 3$ vs. $< 3\text{ h/day}$) | Lifetime ODD Model 2 ROR (95% CI; $p$) | Co-Primary Current Active ODD Model 2 ROR (95% CI; $p$) | Survey-Weighted Lifetime ROR (95% CI; $p$) | G-Computation Standardized Risk Difference ($\ge 3$ vs. $< 3\text{ h/day}$, Lifetime Model 2) | Additive Interaction (Pairwise Native / Knol-VanderWeele RERI) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **Parental college+ attainment** (vs. $\le$high school) | **4.44 (1.95–10.11; $p < 0.001$)** | **4.35 (1.61–11.74; $p = 0.004$)** | **6.48 (2.38–17.68; $p < 0.001$)** | $+0.74\text{ pp}$ ($p = 0.641$) in $\le$HS vs. **$+8.15\text{ pp}$ ($p < 0.001$)** in College+ | Native $+1.74$ ($p = 0.005$); K-V recoded $-3.00$ ($p = 0.012$)\* |
  | **Recent academic decline** (vs. none) | **2.55 (1.17–5.54; $p = 0.018$)** | 1.89 (0.76–4.70; $p = 0.170$) | **3.17 (1.30–7.74; $p = 0.011$)** | $+3.19\text{ pp}$ ($p = 0.004$) in No decline vs. **$+14.11\text{ pp}$ ($p < 0.001$)** in Decline | $+6.63$ ($p = 0.013$) |
  | **Offline school violence victimization** (vs. none) | **3.32 (1.48–7.43; $p = 0.003$)** | **3.56 (1.39–9.15; $p = 0.008$)** | **5.20 (1.96–13.84; $p < 0.001$)** | $+3.40\text{ pp}$ ($p = 0.004$) in Unvictimized vs. **$+13.15\text{ pp}$ ($p < 0.001$)** in Victimized | $+4.10$ ($p = 0.023$) |

  \*Under Knol & VanderWeele lowest-risk-referent recoding (`College+ & <3 h/day` referent), negative $\text{RERI} = -3.00$ reflects loss of baseline college-household protection ($\text{aOR} = 0.54, p = 0.004$ at $<3\text{ h/day}$) once educational screen time reaches $\ge 3\text{ h/day}$.
  - **Formal Heterogeneity & Psychiatric Comorbidity Robustness**:
    - **Multinomial Current vs. Past-Only ODD Heterogeneity** ($N = 3,355$): Survey-cluster-robust 3-df Wald test confirmed no structural divergence in interaction slopes between current active and past-only ODD ($\chi^2[3] = 1.85, p_{\text{het}} = 0.604$; conventional MLE $\chi^2[3] = 1.48, p_{\text{het}} = 0.687$; individual cluster-robust $p_{\text{het}} = 0.166\text{–}0.956$).
    - **Two-Parent Paternal vs. Maternal College Heterogeneity** ($N = 3,117$ with both parents recorded): In mutually adjusted joint models, paternal college $\times$ educational screen time ($\text{ROR} = 4.57$, 95% CI 1.63–12.82, $p = 0.004$; with cyberbullying $\text{ROR} = 4.64, p = 0.006$) exceeded maternal college $\times$ educational screen time ($\text{ROR} = 1.01, p = 0.978$; with cyberbullying $\text{ROR} = 1.18, p = 0.742$), with survey-cluster-robust paternal-versus-maternal contrast $p_{\text{het}} = 0.099$ ($p_{\text{het}} = 0.140$ with cyberbullying) in lifetime ODD and $p_{\text{het}} = 0.049$ in current active ODD ($\text{Pat ROR} = 7.70$ vs. $\text{Mat ROR} = 0.66$).
    - **Psychiatric Comorbidity Adjustment**: Simultaneously adjusting for caregiver-rated **K-DBDRS 18-item DSM-5 ADHD symptom severity** ($\text{aOR} = 1.63$ per +1 SD, $p < 0.001$; strictly excluding ODD/CD items), youth KSADS-COMP **mood disorders** ($\text{aOR} = 10.59, p < 0.001$) and **anxiety disorders** ($\text{aOR} = 1.82, p = 0.013$; `DMDD_C = 0` cases), and caregiver **PHQ-9 $\ge 10$** and **GAD-7 $\ge 10$** yielded $C = 0.908$ while leaving PSU ($\text{aOR} = 1.84, p < 0.001$) and all three educational screen-time interactions robust ($\text{ROR} = 4.05, p = 0.002$ for parental college+; $\text{ROR} = 3.17, p = 0.009$ for academic decline; $\text{ROR} = 3.59, p = 0.004$ for offline school violence). All **nine recreational comparator screen modality interactions** (gaming, video/streaming, and SNS $\ge 3\text{ h/day}$ crossed with the three modifiers) were null (1-df LRT $p = 0.055\text{–}0.874$).

---

## Two-Track Analytic Workflow

```text
NMHSK-CA 2022 Survey (Sept 2022-Feb 2023; 59.94% Response; N = 6,275 Youth -> N = 3,382 Adolescents [12-17 y])
   |  177 Lifetime DSM-5 KSADS-COMP ODD (5.2% unweighted; 5.7% weighted) = 115 Current (3.7% wt) + 62 Past-Only
   |
   +---> 15 Candidate Multidomain Predictors (Unregistered Literature-Motivated Clinical Hypotheses):
   |       PSU (SAS-SV 10-60 + SAS-8 / SAS-6 non-overlap cores), 4 Screen Modalities (ST1_4 Educational,
   |       Gaming, Video, SNS), Offline School Violence & Cyberbullying (Vic/Perp), Parental College+,
   |       Household Income, Age, Female Sex, Academic Decline, Academic Achievement Tier
   |
   +===================================================================================================+
   |                                                                                                   |
   v                                                                                                   v
TRACK 1: Prevalence-Preserving Machine Learning (N = 3,382)         TRACK 2: Co-Primary Logistic Regression
   |                                                                   Lifetime ODD (N = 3,355; n = 177) &
   |-- Outer & Inner 5-fold StratifiedKFold (seed = 42; 5.2% prev)     Current Active vs Clean Never-ODD (N = 3,293; n = 115)
   |     + In-fold median/mode imputation & z-scoring (LR/SVM/NB)      |
   |     + Verified via 1,090-survey-cluster StratifiedGroupKFold      |-- Main Table 4 Models (Retaining Income + Cyberbullying):
   |       (zero survey-cluster overlap across folds)                  |     Model 1 (k = 8): PSU, Edu >=3h, Cyb Vic (all p < 0.001)
   |                                                                   |     Model 2 (k = 12): + Edu >=3h x {Parental College+,
   |-- 8 Classifiers + SAS-SV Item-Overlap Sensitivity:                |       Academic Decline, Offline School Violence}
   |     w/ PSU (15) vs w/o PSU (14) + SAS-8 & SAS-6 cores             |     Lifetime 3-df LRT p < 0.001 | Current 3-df LRT p = 0.0012
   |     + 2,000-replicate individual & whole-cluster bootstraps       |
   |     + LOESS calibration & Decision-Curve Analysis                 |-- Formal Heterogeneity, Scale & Comorbidity Suite:
   |                                                                   |     - Multinomial Current vs Past-Only ODD (3-df p_het = 0.604)
   v                                                                   |     - Two-Parent Pat vs Mat College (N = 3,117; p_het = 0.099 / 0.049)
POST-HOC OUT-OF-FOLD TreeSHAP (CatBoost, RF, GB; N = 3,382)            |     - Cell Counts, Knol-VanderWeele RERI & G-Comp Risk Diffs
   |-- Main (3,382 x 15) & interaction (3,382 x 15 x 15) tensors       |     - Survey-Weighted Taylor Regression (43 strata, 1,090
   |-- Stratum dilution audit: 81.5% <3h (0.0133) vs 18.5% >=3h        |       survey clusters, df = 1,047) & 9 Comparator Modalities
   |   (0.0536; 4.04x amplification) ------------------------------->  +---- - Comorbidity: Caregiver K-DBDRS 18-item DSM-5 ADHD +
                                                                               Youth KSADS-COMP Mood/Anxiety + Caregiver PHQ-9/GAD-7>=10
```

---

## Repository Structure

```text
korean-adolescent-odd-digital-pathways/
├── scripts/
│   ├── 01_prepare_dataset.py                                    Cohort extraction (N = 3,382; 177 ODD), 15-feature coding & Table 1
│   ├── 02_train_ml_and_shap.py                                  Nested 5x5 CV (8 models, w/ vs w/o PSU), LOESS, DCA, bootstrap & TreeSHAP
│   ├── 03_run_logistic_models.py                                Hierarchical logistic models, RERI/AP, E-values, G-comp & survey regression
│   ├── 04_cluster_cv_and_temporal_odd.py                        1,090-survey-cluster StratifiedGroupKFold + temporal ODD disaggregation
│   ├── 05_generate_figures.py                                   Vector (.pdf, .svg) & 600-DPI (.png) generator for Figures 1-4 & Supp Figs 1-6
│   ├── 06_major_revision_comorbidity_heterogeneity_sas.py       Complete v10 suite: survey Table 1, co-primary Current ODD, multinomial &
│   │                                                            two-parent heterogeneity, G-comp RDs, SAS-8/6, K-DBDRS ADHD-18 & SHAP dilution
│   ├── 07_v11_regression_core.py                                Locked primary specification, cluster-robust SE, Holm/BH, Firth, crude ORs, optimism-corrected C,
│   │                                                            threshold sensitivity, caregiver-rated ODD agreement and regression, sleep/school confounders
│   ├── 08_v11_ml_nonperp.py                                     Co-primary 13-predictor (no perpetration) ML for 8 classifiers, paired bootstrap, subgroups, pure-ODD ML
│   ├── 09_v11_supp_refit.py                                     Primary-covariate refit of Supp Tables 6 and 9, Figure 4 G-computation data, robustness matrix
│   └── verify_synthetic_demo.py                                 In-memory synthetic smoke test (N = 400; 0 disk data files; runs in < 15 s)
├── docs/
│   └── VARIABLE_CODEBOOK.md                                     Complete variable dictionary, raw survey mappings, SAS-8/6 & K-DBDRS ADHD-18
├── requirements.txt                                             Pinned Python package versions matching Supplementary Table 1
├── environment.yml                                              Reproducible Conda environment specification (Python 3.10.16)
├── CITATION.cff                                                 Citation File Format 1.2.0 metadata with all 10 authors and ORCIDs
├── LICENSE                                                      Apache License 2.0
├── .gitignore                                                   Strict data-protection rules blocking microdata and tabular/binary outputs
└── README.md
```

---

## System Requirements and Installation

### Software and Hardware Environment

- **Operating System**: Tested on Linux (Ubuntu 22.04/24.04 x86_64; portable across macOS and Windows).
- **Reference Hardware**: 20-core Intel Core Ultra 7 265K CPU with 32+ GB RAM (any standard multi-core desktop or laptop CPU can run the synthetic verification suite in ~5–8 seconds and the full pipeline in ~30–50 minutes).
- **Core Pinned Dependencies** (`Supplementary Table 1`):
  - `Python 3.10.16`
  - `scikit-learn 1.6.1`
  - `catboost 1.2.10`
  - `xgboost 3.2.0`
  - `shap 0.49.1`
  - `statsmodels 0.15.0`
  - `numpy 2.2.6`, `pandas 2.2.3`, `scipy 1.15.3`, `matplotlib 3.10.1`, `pyarrow 18.1.0`, `openpyxl 3.1.5`

### Installation

```bash
git clone https://github.com/dablro12/korean-adolescent-odd-digital-pathways.git
cd korean-adolescent-odd-digital-pathways

# Option A: Conda environment (recommended)
conda env create -f environment.yml
conda activate odd-digital-pathways

# Option B: Standard virtual environment / pip
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Installation typically completes within 2–4 minutes on a standard broadband connection.

---

## Quick Verification Without Restricted Survey Data

To satisfy peer-review code verification and the Nature Portfolio Software Submission Checklist without distributing restricted participant microdata, `scripts/verify_synthetic_demo.py` generates **purely in-memory synthetic random dummy variables** ($N = 400$; zero data files read from or written to disk) conforming to the exact raw item, 15-predictor, SAS-SV item, and K-DBDRS 18-item ADHD comorbidity schema:

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/verify_synthetic_demo.py
```

### What the Synthetic Smoke Test Verifies (Expected Runtime: ~5–8 seconds, `< 15 seconds`)

1. **Schema & Table 1 Integrity**: Validates `01_prepare_dataset.py` coding of all 15 candidate predictors, complete-case filtering, Cronbach's $\alpha$, and descriptive table construction in memory.
2. **Leakage-Free Nested CV & Exact Out-of-Fold TreeSHAP**: Runs `02_train_ml_and_shap.py` in-fold preprocessing (`OrderedPreprocessor`), inner-OOF Youden cutoff selection, LOESS calibration, Decision-Curve Analysis, paired bootstrap (`w/ PSU` vs. `w/o PSU`), and CatBoost out-of-fold TreeSHAP main ($400 \times 15$) and interaction ($400 \times 15 \times 15$) tensors (asserting Shapley additivity error $< 10^{-5}$).
3. **Hierarchical Logistic Regression, RERI/AP, G-Computation & Survey Linearization**: Fits `03_run_logistic_models.py` Models 1, 2A, and 2, asserts G-computation analytical logit-link Delta-method Jacobians against finite differences ($\text{rtol} < 10^{-5}$), computes VanderWeele $E$-values and RERI/AP, and verifies ultimate-cluster Taylor-series domain regression.
4. **Survey-Cluster-Grouped CV & Clean Temporal Disaggregation**: Verifies `04_cluster_cv_and_temporal_odd.py` zero-overlap `StratifiedGroupKFold`, whole-cluster bootstrap across 80 synthetic survey clusters, and current vs. past-only ODD disaggregation against clean never-ODD controls.
5. **v10 Comorbidity, Heterogeneity, SAS-SV Item-Overlap & G-Computation RD Suite**: Verifies `06_major_revision_comorbidity_heterogeneity_sas.py` survey-weighted prevalence and Table 1 (with Fisher's exact test when expected cell $< 5$), co-primary Current Active ODD vs. Clean Never-ODD models, multinomial and two-parent heterogeneity Wald contrasts, Knol-VanderWeele lowest-risk-referent RERI, G-computation standardized absolute risk differences, SAS-SV 8-item and 6-item stripping across logistic regression and nested CV ML, K-DBDRS 18-item DSM-5 ADHD + KSADS-COMP mood/anxiety comorbidity adjustment, and exact TreeSHAP convex stratum-dilution decomposition.

---

## Reproducing Full Manuscript Results With Authorized NMHSK-CA 2022 Access

Researchers holding institutional data-access approval from the National Center for Mental Health (NCMH) should place the raw survey file **outside** this repository and supply its path via `--raw-xlsx` (or `NMHSK_RAW_DATA_PATH`). Set `--output-dir` (or `ODD_OUTPUT_DIR`) to an external directory so that no derived data files enter the repository working tree:

```bash
export NMHSK_RAW_DATA_PATH="/secure/external/path/adolescents_data.xlsx"
export ODD_OUTPUT_DIR="/secure/external/path/odd_v11_outputs"

python scripts/01_prepare_dataset.py --raw-xlsx "$NMHSK_RAW_DATA_PATH" --output-dir "$ODD_OUTPUT_DIR"
python scripts/02_train_ml_and_shap.py --output-dir "$ODD_OUTPUT_DIR"
python scripts/03_run_logistic_models.py --output-dir "$ODD_OUTPUT_DIR"
python scripts/04_cluster_cv_and_temporal_odd.py --output-dir "$ODD_OUTPUT_DIR"
python scripts/05_generate_figures.py --output-dir "$ODD_OUTPUT_DIR"
python scripts/06_major_revision_comorbidity_heterogeneity_sas.py --raw-xlsx "$NMHSK_RAW_DATA_PATH" --output-dir "$ODD_OUTPUT_DIR"
# v11 reviewer-driven analyses (read NMHSK_RAW_DATA_PATH and ODD_OUTPUT_DIR from the environment)
python scripts/07_v11_regression_core.py
python scripts/08_v11_ml_nonperp.py
python scripts/09_v11_supp_refit.py
# v12 analyses (current ODD primary; run 07 first)
python scripts/10_v12_additional.py
python scripts/11_v12_repeated_cluster_cv.py
python scripts/12_v12_fig4_current.py
python scripts/13_v12_caregiver_model.py
```

### Script-to-Manuscript Deliverable Mapping and Expected Runtime

| Script | Core Computation | Manuscript Tables & Figures Reproduced | Expected Runtime (20-core CPU) |
| :--- | :--- | :--- | :---: |
| `scripts/01_prepare_dataset.py` | Cohort extraction (`UserType == 2`, $N = 3,382$; 177 ODD), scale reliability, 15-feature & auxiliary coding | **Table 1** (unweighted base); `docs/VARIABLE_CODEBOOK.md` verification | < 10 s |
| `scripts/02_train_ml_and_shap.py` | Nested $5 \times 5$ stratified CV across 8 classifiers (`w/ PSU` 15 vs. `w/o PSU` 14; 13 vs. 12 non-perp; seeds 42–46), LOESS calibration, DCA, 2,000 paired bootstrap, OOF TreeSHAP (`CatBoost`, `RF`, `GB`) | **Table 2**, **Table 3**; **Supplementary Tables 1, 2, 4**; source artifacts for **Figures 2–3** & **Supplementary Figures 1–3** | ~18–25 min |
| `scripts/03_run_logistic_models.py` | Complete-case ($N = 3,355$) hierarchical logistic regression, ROR, RERI/AP, $E$-values, Harrell $B = 500$ optimism, 4-tier & binary G-computation, No-PSU regression, survey-weighted domain regression (43 strata, 1,090 survey clusters, $\text{df} = 1,047$), 9 comparator screen modalities, pure ODD ($n = 130$) | Dose-response G-computation curves for **Figure 4** & **Supplementary Figures 4–6**; baseline & comparator screen modality tables | ~3–5 min |
| `scripts/04_cluster_cv_and_temporal_odd.py` | 1,090-survey-cluster-grouped nested $5 \times 5$ `StratifiedGroupKFold` + 2,000 whole-cluster bootstrap; clean never-ODD ($n = 3,178$) current ($n = 115$) vs. past-only ($n = 62$) ODD disaggregation | **Supplementary Table 3**; temporal ODD disaggregation checks | ~1.5–3 min |
| `scripts/05_generate_figures.py` | Publication vector (`.pdf`, `.svg`) and 600-DPI RGB (`.png`) figure rendering | **Figures 1–4**; **Supplementary Figures 1–6** | < 30 s |
| `scripts/07_v11_regression_core.py` | Primary specification (lifetime Model 2; current ODD secondary), survey-cluster-robust SE, Holm and Benjamini-Hochberg across six focal interactions, Firth penalized logit, 500-replicate optimism-corrected C, exposure-threshold sensitivity, caregiver K-DBDRS ODD agreement and caregiver-anchored regression, sleep and school-level adjustment | **Table 4** (cluster-robust); **Supplementary Tables 14, 15, 17** | ~1 min |
| `scripts/08_v11_ml_nonperp.py` | Eight classifiers on 13 non-perpetration predictors (with vs. without PSU), paired bootstrap, cross-classifier contrasts, calibration CIs, subgroup AUROC, pure-ODD ML | **Supplementary Table 13**; Section 3.2 | ~30-40 min |
| `scripts/09_v11_supp_refit.py` | Primary-covariate refit of no-PSU and robustness models, Figure 4 G-computation with cluster bootstrap, comparator screen modalities, robustness matrix | **Figure 4**; **Supplementary Tables 6, 9, 16** | ~3 min |
| `scripts/10_v12_additional.py` | Single-modifier cluster-robust models (current, lifetime, caregiver-rated ODD) with stratum aORs, Knol-VanderWeele RERI, G-computation risk differences, split-half stability, 18-test threshold Holm family, negative-control outcomes, informant concordance, E-values | **Table 5**; **Supplementary Table 18** | ~5 min |
| `scripts/11_v12_repeated_cluster_cv.py` | 20-repeat survey-cluster-grouped CV (logistic regression and gradient boosting; 13 vs 12 predictors), cluster-bootstrap CIs, decision curve vs treat-all | **Table 2** (cluster-grouped), Section 3.2 | ~10 min |
| `scripts/12_v12_fig4_current.py` | Current-ODD G-computation curves with cluster bootstrap | **Figure 4** data | ~3 min |
| `scripts/13_v12_caregiver_model.py` | Caregiver-rated ODD (K-DBDRS ODD-8 >= 4) Models 1 and 2, cluster-robust | **Table 4** (caregiver column) | ~1 min |
| `scripts/06_major_revision_comorbidity_heterogeneity_sas.py` | Survey-weighted prevalence & survey-weighted **Table 1** (Fisher's exact if expected $< 5$); co-primary **Current Active ODD ($N = 3,293$)** & **Lifetime ODD ($N = 3,355$)** **Table 4** models (retaining `income_100m` + `cyb_vic`); multinomial & two-parent ($N = 3,117$) heterogeneity tests; cell counts, Knol-VanderWeele RERI & G-computation RDs; SAS-SV 8/6-item stripping (logistic + ML); K-DBDRS 18-item ADHD + KSADS-COMP mood/anxiety + caregiver PHQ-9/GAD-7 $\ge 10$; TreeSHAP stratum-dilution audit | **Table 1** (survey-weighted), **Table 4** (co-primary Lifetime & Current Active ODD), and all **v10 Supplementary Sensitivity, Heterogeneity, SAS-SV Overlap, & Comorbidity Tables** | ~5–7 min |

---

## Data Availability

**No participant-level microdata, derived analytic datasets, or summary data tables containing individual records are stored in or distributed with this repository.**

The underlying data originate from the **2022 National Mental Health Survey of Korea, Child and Adolescent (NMHSK-CA 2022)**, a third-party restricted nationwide household probability survey conducted between September 2022 and February 2023 (59.94% response rate) and owned and governed by the **National Center for Mental Health (NCMH), Ministry of Health and Welfare, Republic of Korea** ([https://mhs.ncmh.go.kr](https://mhs.ncmh.go.kr)). Under South Korean bioethics and personal-data protection regulations, participant microdata cannot be deposited in public repositories. Qualified researchers may apply for formal institutional microdata access through the NCMH Mental Health Survey portal subject to data-use agreement approval.

Primary NMHSK-CA 2022 data collection was approved by the Institutional Review Board of the National Center for Mental Health with written caregiver informed consent and adolescent assent. This secondary analysis of de-identified survey data was exempted from review by the Institutional Review Board of Seoul National University Hospital (**SNUH IRB Exemption No. E-2412-038-1594**).

See [`docs/VARIABLE_CODEBOOK.md`](docs/VARIABLE_CODEBOOK.md) for exact raw column names, coding rules, psychometric item mappings, and analytic variable definitions.

---

## Citation

If you use this code or analytic workflow, please cite the accompanying paper (metadata also provided in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{do2026odd_digital_pathways,
  title   = {Problematic Smartphone Use and Contextual Educational Screen-Time Interactions in
             Adolescent Oppositional Defiant Disorder: Explainable Machine Learning and Logistic
             Regression Analysis of a Nationwide Korean Survey},
  author  = {Do, Ryemi and Choe, Daehyeon and Oh, Seungbin and Kim, Soyeon and Sim, Hewoen and
             Hwang, Sumin and Park, Sohyun and Lee, Chae Rim and Kong, Hyoun-Joong and
             Kim, Bung-Nyun},
  year    = {2026},
  note    = {Submitted. Ryemi Do and Daehyeon Choe contributed equally as co-first authors;
             Hyoun-Joong Kong and Bung-Nyun Kim jointly supervised as co-corresponding authors.}
}
```

---

## License

All source code and documentation in this repository are released under the [Apache License 2.0](LICENSE). This software license does not grant any rights to the restricted NMHSK-CA 2022 survey microdata, which remain subject to the terms of use of the National Center for Mental Health.

---

## Contact

- **Co-Corresponding Author**: Hyoun-Joong Kong, PhD — Department of Transdisciplinary Medicine, Seoul National University Hospital, Seoul, Republic of Korea (`gongcop7@snu.ac.kr`)
- **Co-Corresponding Author**: Bung-Nyun Kim, MD, PhD — Division of Child and Adolescent Psychiatry, Department of Neuropsychiatry, Seoul National University Hospital, Seoul, Republic of Korea (`kbn1@snu.ac.kr`)
- **Code & Pipeline Inquiries**: Daehyeon Choe — Interdisciplinary Program in Medical Informatics, Seoul National University College of Medicine (`dablro12@snu.ac.kr`)
