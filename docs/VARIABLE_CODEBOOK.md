# Variable Codebook and Analytic Schema (NMHSK-CA 2022 Adolescent Cohort)

This document defines the complete variable schema required by the analytic pipeline (`scripts/01_prepare_dataset.py` through `scripts/06_major_revision_comorbidity_heterogeneity_sas.py`) for reproducing the study:

> **Problematic Smartphone Use and Contextual Educational Screen-Time Interactions in Adolescent Oppositional Defiant Disorder: Explainable Machine Learning and Logistic Regression Analysis of a Nationwide Korean Survey**

No participant-level data are stored in this repository. All raw microdata remain governed by the National Center for Mental Health (NCMH, Ministry of Health and Welfare, Republic of Korea).

---

## 1. Survey Fieldwork, Sampling Frame, and Cohort Partitioning

- **Survey & Fieldwork**: 2022 National Mental Health Survey of Korea, Child and Adolescent (NMHSK-CA 2022), a nationwide multi-stage stratified cluster household probability survey conducted across South Korea between **September 2022 and February 2023** (**59.94% household response rate**; total enrolled youth aged 6–17 years: **$N = 6,275$**, comprising 2,893 children aged 6–11 years [`UserType == 1`] and **3,382 adolescents aged 12–17 years** [`UserType == 2`]).
- **Complex Survey Design**: 43 design strata (`strata`), **1,090 survey clusters** (`cluster`, zero singleton-cluster strata; design degrees of freedom $\text{df} = 1,090 - 43 = 1,047$), and adolescent individual sampling weights (`wt_s`).
- **Survey-Weighted National Adolescent ODD Prevalence ($N = 3,382$, $\text{df} = 1,047$, logit-transformed 95% CI)**:
  - **Lifetime DSM-5 ODD (`ODD_CP`, $n = 177$)**: unweighted **5.2%** (`5.23%`); survey-weighted **5.7%** (`5.72%`, SE `0.59%`, 95% CI `4.67%–7.00%`).
  - **Current Active DSM-5 ODD (`ODD_C`, $n = 115$)**: unweighted **3.4%** (`3.40%`); survey-weighted **3.7%** (`3.74%`, SE `0.46%`, 95% CI `2.94%–4.75%`).
  - **Past-Only Remitted DSM-5 ODD (`ODD_past_only`, $n = 62$)**: unweighted **1.8%** (`1.83%`); survey-weighted **2.0%** (`1.98%`, SE `0.34%`, 95% CI `1.42%–2.76%`).

| Analytic Stratum | Inclusion Rule | Participants ($N$) | ODD Cases ($n$) | Non-ODD Controls ($n$) | Unweighted / Weighted ODD (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Full NMHSK-CA 2022 Youth Sample** | Enrolled children (6–11 y, $n = 2,893$) + adolescents (12–17 y, $n = 3,382$) | 6,275 | — | — | — |
| **Track 1: Machine Learning & TreeSHAP Cohort** | `UserType == 2` (adolescents aged 12–17 years with completed KSADS-COMP) | 3,382 | 177 lifetime (115 current, 62 past-only) | 3,205 | 5.23% / 5.72% (lifetime)<br>3.40% / 3.74% (current) |
| **Track 2 Primary: Complete-Case Lifetime ODD Cohort** | Valid caregiver report on paternal or maternal educational attainment (`parent_edu_college.notna()`) | 3,355 | 177 lifetime (100% retained) | 3,178 (27 non-ODD controls unknown) | 5.28% (unweighted) |
| **Track 2 Co-Primary: Current Active ODD vs. Clean Never-ODD** | `ODD_C == 1` vs. clean `ODD_CP == 0` (`ODD_past_only == 0` in complete cases) | 3,293 | 115 current active | 3,178 clean never-ODD | 3.49% (unweighted) |
| **Temporal Disaggregation: Past-Only ODD vs. Clean Never-ODD** | `ODD_past_only == 1` vs. clean `ODD_CP == 0` (`ODD_C == 0` in complete cases) | 3,240 | 62 past-only remitted | 3,178 clean never-ODD | 1.91% (unweighted) |
| **Complete Two-Parent Parental Education Cohort** | Both paternal `F4_F` and maternal `F4_M` recorded in `{1, 2, 3, 4}` | 3,117 | 157 lifetime | 2,960 | 5.04% (unweighted) |
| **Pure ODD Sensitivity (Excluding Conduct Disorder)** | `CD_CP == 0` in complete cases ($n = 67$ lifetime CD excluded: 47 in ODD, 20 in controls) | 3,288 | 130 pure ODD | 3,158 pure controls | 3.95% (unweighted) |

---

## 2. Diagnostic Outcome and Psychiatric Comorbidity Variables (Youth KSADS-COMP, DSM-5)

| Variable Name | Raw Survey Field(s) | Measurement / Ascertainment | Coding & Cohort Counts ($N = 3,382$) | Missing | Analytic Role |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `ODD_CP` | `ODD_C`, `ODD_P` | Self-administered Korean computerized KSADS-COMP algorithmic DSM-5 lifetime Oppositional Defiant Disorder ($\ge 6$-month duration + functional impairment) | `1` = Lifetime ODD (`ODD_C == 1` or `ODD_P == 1`; $n = 177$); `0` = Never ODD ($n = 3,205$) | 0 | **Co-primary outcome** (Track 1 ML & Track 2 Table 4 Lifetime ODD models) |
| `ODD_C` | `ODD_C` | KSADS-COMP current active DSM-5 ODD episode | `1` = Current active ODD ($n = 115$); `0` = Absent ($n = 3,267$) | 0 | **Co-primary outcome** against clean never-ODD controls ($N = 3,293$, Table 4 & `scripts/06`) |
| `ODD_P` | `ODD_P` | KSADS-COMP past DSM-5 ODD diagnosis flag | `1` = Past ODD flag; `0` = Absent (`ODD_past_only`: `ODD_C == 0 & ODD_P == 1`, $n = 62$) | 0 | Multinomial Current vs. Past-Only vs. Never-ODD heterogeneity tests (`scripts/06`) |
| `CD_C`, `CD_P`, `CD_CP` | `CD_C`, `CD_P` | KSADS-COMP current, past, and lifetime DSM-5 Conduct Disorder | `CD_CP == 1`: $n = 67$ (47 in lifetime ODD [26.6%], 20 in non-ODD controls [0.6%]) | 0 | Pure ODD sensitivity analysis excluding comorbid CD ($N = 3,288$, 130 pure ODD) |
| `MoodD_C`, `MoodD_P`, `MoodD_CP` | `MoodD_C`, `MoodD_P` | KSADS-COMP current, past, and lifetime DSM-5 depressive and bipolar mood disorders | `MoodD_CP == 1`: $n = 55$ (1.6%; 30 in lifetime ODD [17.0%], 25 in controls [0.8%]); `MoodD_C == 1`: $n = 28$ (0.8%; 11 in current ODD [9.6%]) | 0 | Psychiatric comorbidity adjustment (`scripts/06`) |
| `AnxD_C`, `AnxD_P`, `AnxD_CP` | `AnxD_C`, `AnxD_P` | KSADS-COMP current, past, and lifetime DSM-5 anxiety disorders | `AnxD_CP == 1`: $n = 323$ (9.6%; 54 in lifetime ODD [30.5%], 269 in controls [8.4%]); `AnxD_C == 1`: $n = 18$ (0.5%; 4 in current ODD [3.5%]) | 0 | Psychiatric comorbidity adjustment (`scripts/06`) |
| `DMDD_C` | `DMDD_C` | KSADS-COMP current DSM-5 Disruptive Mood Dysregulation Disorder | `1` = Present ($n = 0$ across all $N = 3,382$ adolescents); `0` = Absent ($n = 3,382$) | 0 | Verified zero-prevalence diagnostic audit (`scripts/06`) |

---

## 3. Candidate Multidomain 15 Machine Learning Predictors (`ML_15_FEATURES`)

The order of columns below matches `ML_15_FEATURES` exactly (column ordering is preserved across tree-model fits via `OrderedPreprocessor`). These 15 candidate multidomain predictors represent unregistered literature-motivated clinical hypotheses spanning digital media, peer violence, family socioeconomic context, demographics, and school adaptation.

| # | Analytic Variable | Raw Survey Field(s) | Construct & Exact Questionnaire Definition | Coding, Scale & Units | Missing ($N = 3,382$) | Track 1 Role (Nested 5x5 ML & TreeSHAP) | Track 2 Role (Hierarchical Logistic Regression) |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| 1 | `psu_total` | `SAS1_1` .. `SAS1_10` | Problematic smartphone use (PSU): Korean Smartphone Addiction Scale-Short Version (SAS-SV, 10 items [`P1-1`..`P1-10`], 6-point Likert `1` = strongly disagree to `6` = strongly agree; Cronbach's $\alpha = 0.947$) | Continuous integer sum score; range `10`–`60` points (observed `10`–`59`; mean `25.14`, SD `10.65`) | 0 | Primary predictor (`w/ PSU` 15-feature set; omitted in `w/o PSU` 14-feature sensitivity; replaced by `SAS-8` / `SAS-6` in item-overlap checks) | Standardized as `psu_z` (mean 0, SD 1 on $N = 3,355$; $+1\text{ SD} = +10.66$ points) in Models 1–2 |
| 2 | `st_edu` | `ST1_4` | Typical daily educational electronic-device screen-time duration (Questionnaire Item `O1-4`: `(매체이용시간) 4) 교육적 전자기기 이용시간` — *"Media usage time: 4) Educational electronic device usage time"*, encompassing online lectures, digital homework, e-learning, and tablet/computer study; distinct from smartphone addiction severity and recreational media) | 5-level ordinal integer: `1` = `<1 h/day` ($n = 1,337$), `2` = `1 to <3 h/day` ($n = 1,418$), `3` = `3 to <5 h/day` ($n = 374$), `4` = `5 to <7 h/day` ($n = 122$), `5` = `>=7 h/day` ($n = 131$) | 0 | Candidate predictor (native ordinal 1–5) | Dichotomized at native boundary `edu_scr_3h` (`>=3` vs `<3 h/day`; $n = 627$ [18.5%]) in Models 1–2; 4-tier `edu_scr_4lvl` (`<1`, `1–3`, `3–5`, `>=5 h/day`) in Figure 4 G-computation |
| 3 | `st_game` | `ST1_3` | Typical daily gaming screen-time duration (Item `O1-3`: `3) 게임 이용시간`) | 5-level ordinal integer (`1` = `<1 h/day` to `5` = `>=7 h/day`) | 0 | Candidate predictor (native ordinal 1–5) | Dichotomized as `game_scr_3h` (`>=3` vs `<3 h/day`) in comparator screen modality & extended-covariate sensitivity models |
| 4 | `st_video` | `ST1_1` | Typical daily video/streaming screen-time duration (Item `O1-1`: `1) 동영상 이용시간`) | 5-level ordinal integer (`1` = `<1 h/day` to `5` = `>=7 h/day`) | 0 | Candidate predictor (native ordinal 1–5) | Dichotomized as `video_scr_3h` (`>=3` vs `<3 h/day`) in comparator screen modality & extended-covariate sensitivity models |
| 5 | `st_sns` | `ST1_2` | Typical daily social networking service (SNS) screen-time duration (Item `O1-2`: `2) 소셜미디어 이용시간`) | 5-level ordinal integer (`1` = `<1 h/day` to `5` = `>=7 h/day`) | 0 | Candidate predictor (native ordinal 1–5) | Dichotomized as `sns_scr_3h` (`>=3` vs `<3 h/day`) in comparator screen modality models |
| 6 | `sch_vic` | `SV2_1`, `SV2_2`, `SV2_3` | Offline in-person school violence victimization (verbal abuse, social exclusion/extortion, physical assault; `SV2_4` online sub-item excluded to prevent cyberbullying overlap) | Binary integer: `1` = Any item `> 1` (endorsed, $n = 431$ [12.7%]); `0` = Never across all 3 items | 0 | Candidate predictor | Main effect (Model 1) and contextual effect modifier `edu_scr_3h x sch_vic` (Model 2C & Model 2) |
| 7 | `sch_perp` | `SV3_1`, `SV3_2`, `SV3_3` | Offline in-person school violence perpetration (`SV3_4` online sub-item excluded) | Binary integer: `1` = Any item `> 1` ($n = 408$ [12.1%]); `0` = Never | 0 | Candidate predictor (excluded in 13- vs 12-feature non-perpetration ML sensitivity) | Excluded from explanatory Track 2 models to avoid conditioning on downstream externalizing behavior |
| 8 | `cyb_vic` | `CV1_1` .. `CV1_5` | Cyberbullying victimization (5-item online harassment/exclusion scale) | Binary integer: `1` = Any item `> 1` ($n = 728$ [21.5%]); `0` = Never | 0 | Candidate predictor | Retained as main-effect confounder in v10 Main Table 4 (`Model 1` & `Model 2`) and tested as alternative modifier (`edu_scr_3h x cyb_vic`, 1-df LRT $p = 0.909$) |
| 9 | `cyb_perp` | `CV2_1` .. `CV2_5` | Cyberbullying perpetration (5-item online aggression scale) | Binary integer: `1` = Any item `> 1` ($n = 649$ [19.2%]); `0` = Never | 0 | Candidate predictor (excluded in 13- vs 12-feature non-perpetration ML sensitivity) | Excluded from explanatory Track 2 models to avoid conditioning on downstream externalizing behavior |
| 10 | `parent_edu_college` | `F4_F`, `F4_M` | Caregiver-reported parental highest educational attainment (higher of valid paternal `F4_F` or maternal `F4_M` codes in `{1,2,3,4}`; code `5` = unknown/no parent) | Binary: `1` = At least one parent college/university or graduate degree (`>=3`, $n = 2,368$); `0` = High school or lower (`{1,2}`, $n = 987$); `NaN` = Neither parent recorded ($n = 27$ non-ODD controls: 16 both `NaN`, 11 both `5`) | 27 (0.8%) | Candidate predictor (in-fold mode-imputed strictly inside training folds) | Complete-case filter ($N = 3,355$); main effect (Model 1) and contextual effect modifier `edu_scr_3h x parent_edu_college` (Model 2A & Model 2) |
| 11 | `sex_female` | `gender` | Adolescent biological sex | Binary integer: `1` = Female (`gender == 2`, $n = 1,711$ [50.6%]); `0` = Male (`gender == 1`, $n = 1,671$ [49.4%]) | 0 | Candidate predictor | Main-effect adjustment covariate (Models 1–2) |
| 12 | `age` | `age` | Adolescent chronological age | Continuous integer in years; range `12`–`17` years | 0 | Candidate predictor (in-fold z-scored for LR/SVM/NB) | Main-effect adjustment covariate per +1 year (Models 1–2; Box-Tidwell linearity $p = 0.297$) |
| 13 | `income_100m` | `F6` | Caregiver-reported monthly household income | Continuous float in `1,000,000 KRW` units (`F6 / 100.0`; range `1.00`–`12.00`) | 0 | Candidate predictor (in-fold z-scored for LR/SVM/NB) | Retained directly in v10 Main Table 4 (`Model 1` and `Model 2`) alongside parsimony sensitivity models |
| 14 | `acad_decline` | `ksQ16_t` | Recent perceived academic performance decline (introductory school-adaptation background item, algebraically excluded from DSM-5 ODD impairment scoring) | Binary integer: `1` = Yes ($n = 604$ [17.9%]); `0` = No ($n = 2,778$ [82.1%]) | 0 | Candidate predictor | Main effect and contextual effect modifier `edu_scr_3h x acad_decline` (Model 2B & Model 2) |
| 15 | `acad_grade` | `ksQ15_t` | Overall academic achievement tier (introductory school-adaptation background item) | 5-level ordinal integer: `1` = Top tier to `5` = Bottom tier (higher value = lower academic standing) | 0 | Candidate predictor (native ordinal 1–5) | Included in extended covariate sensitivity model |

---

## 4. SAS-SV Item-Level Mapping and Reduced Non-Overlap Subscores (`SAS1_1` .. `SAS1_10`)

To rule out psychometric item-overlap inflation with ODD irritability or interpersonal family conflict (`scripts/06_major_revision_comorbidity_heterogeneity_sas.py`), the 10 Korean SAS-SV items (`1`–`6` Likert; 0 missing across $N = 3,382$) are partitioned into:

| Raw Item | Questionnaire Code & Construct Summary | Full 10-Item (`psu_total`, $\alpha = 0.947$) | 8-Item Affect/Conflict-Stripped (`sas8_cont`, $\alpha = 0.931$, $r = 0.995$) | 6-Item Compulsive Core (`sas6_cont`, $\alpha = 0.906$, $r = 0.988$) |
| :--- | :--- | :---: | :---: | :---: |
| `SAS1_1` | `P1-1`: Missing planned work due to smartphone use | Included | Included | Included |
| `SAS1_2` | `P1-2`: Difficulty concentrating in class/assignments due to smartphone use | Included | Included | **Stripped** (academic/attentional overlap check) |
| `SAS1_3` | `P1-3`: Pain in wrists or back of the neck while using smartphone | Included | Included | Included |
| `SAS1_4` | `P1-4`: Feeling unable to stand not having a smartphone | Included | Included | Included |
| `SAS1_5` | `P1-5`: Feeling impatient, restless, or agitated without smartphone | Included | **Stripped** (affective restlessness/agitation) | **Stripped** (affective restlessness/agitation) |
| `SAS1_6` | `P1-6`: Having my smartphone on my mind even when not using it | Included | Included | Included |
| `SAS1_7` | `P1-7`: Never giving up using smartphone even when daily life is affected | Included | Included | **Stripped** (functional conflict persistence check) |
| `SAS1_8` | `P1-8`: Constantly checking smartphone so as not to miss conversations | Included | Included | Included |
| `SAS1_9` | `P1-9`: Using smartphone longer than intended | Included | Included | Included |
| `SAS1_10` | `P1-10`: People around me tell me I use my smartphone too much | Included | **Stripped** (interpersonal/family criticism) | **Stripped** (interpersonal/family criticism) |

- **Proportional Sex-Specific Binary Cutoffs**: Full 10-item `psu_clinical_high` (`>=31` boys / `>=33` girls; $n = 1,038$ [30.7%]); 8-item `sas8_bin_prop` (`>=25` boys / `>=27` girls; $n = 1,013$ [30.0%]); 6-item `sas6_bin_prop` (`>=19` boys / `>=20` girls; $n = 1,075$ [31.8%]); upper-quartile cutoffs `sas8_bin_q75` (`>=27`; $n = 897$ [26.5%]) and `sas6_bin_q75` (`>=21`; $n = 838$ [24.8%]).

---

## 5. Caregiver-Rated K-DBDRS 18-Item DSM-5 ADHD Subscale & Caregiver Mental Health

Because NMHSK-CA 2022 does not contain a standalone youth KSADS-COMP ADHD diagnosis variable (`NDD_C = 79` reflects 78 `TIC_C` tic cases plus 1 residual case, and `ASD_C` was unadministered in adolescents), comorbid ADHD symptom severity is measured via an **independent informant** — the caregiver-rated Korean Disruptive Behavior Disorder Rating Scale (**K-DBDRS**) **18-item DSM-5 ADHD subscale** (each item rated `0` = not at all to `3` = very much; 0 missing across $N = 3,382$; total range `0`–`54`, mean `2.34`, SD `3.83`, Cronbach's $\alpha = 0.881$), **strictly excluding all ODD and Conduct Disorder items**:

- **9 DSM-5 Inattention Items (`kdbdrs_inatt9`, Cronbach's $\alpha = 0.829$)**:
  `KDBDRS_02_9` (`H1-19`: careless mistakes/close attention), `KDBDRS_03_5` (`H1-25`: sustaining attention), `KDBDRS_02_5` (`H1-15`: does not seem to listen), `KDBDRS_03_3` (`H1-23`: fails to finish instructions/schoolwork), `KDBDRS_04_8` (`H1-38`: difficulty organizing tasks), `KDBDRS_04_3` (`H1-33`: avoids sustained mental effort), `KDBDRS_03_10` (`H1-30`: loses necessary things), `KDBDRS_01_8` (`H1-8`: easily distracted by extraneous stimuli), `KDBDRS_04_10` (`H1-40`: forgetful in daily activities).
- **9 DSM-5 Hyperactivity-Impulsivity Items (`kdbdrs_hypimp9`, Cronbach's $\alpha = 0.780$)**:
  `KDBDRS_01_10` (`H1-10`: fidgets/squirms), `KDBDRS_03_1` (`H1-21`: leaves seat), `KDBDRS_04_1` (`H1-31`: runs about/climbs excessively), `KDBDRS_02_8` (`H1-18`: unable to engage in leisure quietly), `KDBDRS_03_9` (`H1-29`: "on the go" / "driven by a motor"), `KDBDRS_01_6` (`H1-6`: talks excessively), `KDBDRS_02_6` (`H1-16`: blurts out answers), `KDBDRS_03_6` (`H1-26`: difficulty awaiting turn), `KDBDRS_01_1` (`H1-1`: interrupts or intrudes on others).
- **Derived ADHD & Caregiver Screening Indicators**:
  - `kdbdrs_adhd18_z`: standardized on complete cases ($N = 3,355$; mean `2.34`, SD `3.83`).
  - `adhd_dsm5_pos`: DSM-5 symptom-count screen ($\ge 6$ inattention items scored $\ge 2$ or $\ge 6$ hyperactivity-impulsivity items scored $\ge 2$; $n = 12$ [0.35%]).
  - `adhd_ge_p90`: top-decile ADHD symptom elevation (`kdbdrs_adhd18 >= 7`; $n = 395$ [11.7%]; 86/177 [48.6%] in lifetime ODD vs. 309/3,205 [9.6%] in non-ODD controls).
  - `parent_phq9_total`, `parent_phq9_ge10`, `parent_phq9_ge9`: sum of caregiver `PHQ_1..9` (0 missing) and binary cutoffs `>= 10` (international moderate-to-severe cutoff, $n = 29$ [0.86%]) and `>= 9` (Korean cutoff, $n = 45$ [1.33%]).
  - `parent_gad7_total`, `parent_gad7_ge10`, `parent_gad7_ge5`: sum of caregiver `GAD_1..7` (0 missing) and binary cutoffs `>= 10` (international moderate-to-severe cutoff, $n = 12$ [0.35%]) and `>= 5` (mild+ cutoff, $n = 118$ [3.49%]).

---

## 6. Complex Survey Design Variables (Excluded From ML Feature Matrix)

| Variable Name | Raw Survey Field | Description | Coding / Summary ($N = 3,382$) | Missing | Analytic Role |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `ID` | `ID` | Unique de-identified adolescent participant identifier | 3,382 unique identifiers (1 row per adolescent) | 0 | Record integrity, dyad clustering & outer-fold OOF alignment |
| `strata` | `strata` | Multi-stage stratified sampling design stratum identifier | 43 design strata (zero singleton-cluster strata) | 0 | Complex survey Taylor-series domain regression (`scripts/03`, `scripts/06`; design $\text{df} = 1,090 - 43 = 1,047$) |
| `cluster` | `cluster` | Household survey cluster identifier | **1,090 survey clusters** (960 zero-case, 99 single-case, 31 multi-case survey clusters) | 0 | Complex survey domain regression (`scripts/03`, `scripts/06`) and 1,090-survey-cluster-grouped nested $5 \times 5$ `StratifiedGroupKFold` + 2,000-replicate whole-cluster bootstrap (`scripts/04`, `scripts/06`) |
| `wt_s` | `wt_s` | Adolescent individual survey sampling weight | Positive continuous float | 0 | Survey-weighted prevalence, Table 1, and subpopulation domain pseudo-likelihood weights (`scripts/03`, `scripts/06`) |
| `wt_f` | `wt_f` | Family/household survey weight | Positive continuous float | 0 | Preserved from raw survey metadata |

---

## 7. Additional Derived Logistic and Dose-Response Variables

| Variable Name | Derivation Rule | Purpose |
| :--- | :--- | :--- |
| `psu_z` | `(psu_total - mean_cc3355) / sd_cc3355` (`ddof=1` on $N = 3,355$; $1\text{ SD} = 10.66$ points) | Standardized PSU exposure in complete-case logistic regression (Models 1–2) |
| `psu_z_full3382` | `(psu_total - mean_3382) / sd_3382` (`ddof=1` on $N = 3,382$) | Standardization equivalence check ($\|\Delta\text{aOR}\| < 0.005$) and disaggregated paternal/maternal models |
| `edu_scr_3h`, `game_scr_3h`, `video_scr_3h`, `sns_scr_3h` | `1` if respective `st_* >= 3` (`>=3 h/day`), else `0` (`<3 h/day`) | Binary threshold exposures in Table 1, Models 1–2, and 9 comparator screen modality tests |
| `edu_scr_4lvl`, `game_scr_4lvl`, `video_scr_4lvl`, `sns_scr_4lvl` | `st_*.clip(1, 4)` (`1` = `<1h`, `2` = `1–3h`, `3` = `3–5h`, `4` = `>=5h/day`) | Four-tier G-computation marginal probability curves (Figure 4; Supplementary Figure 6) |
| `father_edu_college`, `mother_edu_college` | `1` if valid `F4_F` / `F4_M` $\ge 3$, `0` if in `{1, 2}`, `NaN` otherwise ($N = 3,159$ paternal; $N = 3,313$ maternal; $N = 3,117$ both recorded) | Joint two-parent ($N = 3,117$) and stacked parent-dyad paternal vs. maternal heterogeneity tests (`scripts/06`) |
| `sch_vic_4item`, `sch_perp_4item` | Binary `max(SV2_1..4) > 1` and `max(SV3_1..4) > 1` (retaining fourth online bullying sub-item) | Four-item school violence coding sensitivity check (`scripts/03`) |
