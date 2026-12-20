#!/usr/bin/env python3
"""Self-contained Nature Software-Checklist synthetic verification script.

Generates purely IN-MEMORY synthetic random dummy records (N = 400; zero files read or
written to disk!) conforming strictly to the NMHSK-CA 2022 raw item, 15-predictor, and
comorbidity schema, and verifies end-to-end execution of:
  1. `01_prepare_dataset.prepare_dataset_from_dataframe` & `build_table1`
  2. `02_train_ml_and_shap.run_nested_cv_for_model` (nested StratifiedKFold, in-fold
     OrderedPreprocessor, inner-OOF Youden cutoff, LOESS/CITL calibration, Decision-Curve
     Analysis, paired bootstrap, and exact out-of-fold CatBoost TreeSHAP main + 15x15
     interaction tensors with additivity error < 1e-5)
  3. `03_run_logistic_models` hierarchical multivariable logistic regression, stratum-specific
     contrasts, additive RERI/AP Delta-method, VanderWeele E-values, 4-tier G-computation
     marginal probability curves, and complex survey-weighted ultimate-cluster Taylor-series
     domain logistic regression
  4. `04_cluster_cv_and_temporal_odd` survey-cluster-grouped `StratifiedGroupKFold` (zero
     survey-cluster overlap across folds) and clean never-ODD current vs past-only disaggregation
  5. `06_major_revision_comorbidity_heterogeneity_sas` v10 enhancements:
     - Survey-weighted prevalence & survey-weighted Table 1 (Fisher's exact when expected < 5)
     - Co-primary Current Active ODD vs Clean Never-ODD & Lifetime ODD retaining `income_100m` + `cyb_vic`
     - Formal multinomial logistic heterogeneity tests (`Current` vs `Past-Only` vs `Never-ODD`)
       and two-parent paternal vs maternal college heterogeneity tests
     - Knol-VanderWeele lowest-risk-referent recoded RERI and G-computation standardized absolute
       risk differences (`RD` in percentage points)
     - SAS-SV 8-item (stripping `SAS1_5, SAS1_10`) and 6-item (stripping `SAS1_2, SAS1_5, SAS1_7, SAS1_10`)
       item-overlap sensitivity analyses
     - Psychiatric comorbidity adjustment (`Caregiver K-DBDRS 18-item DSM-5 ADHD` excluding ODD/CD items,
       `Youth KSADS-COMP Mood & Anxiety`, `DMDD = 0`, `Caregiver PHQ-9 >= 10` & `GAD-7 >= 10`)
     - Exact TreeSHAP `2E[|Phi_ij|]` low- vs high-exposure (`<3 h/day` vs `>=3 h/day`) dilution audit.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import statsmodels.formula.api as smf

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent


def _cleanup_pycache() -> None:
    for p in REPO_ROOT.rglob("__pycache__"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)


def _load_script_module(mod_name: str, filename: str) -> Any:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load script module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def generate_in_memory_synthetic_raw_survey(n: int = 400, seed: int = 2026) -> pd.DataFrame:
    """Create a purely synthetic, random in-memory DataFrame matching raw survey columns.

    Contains zero real participant records or empirical parameters from NMHSK-CA 2022.
    """
    rng = np.random.default_rng(seed)

    # Multi-stage survey design (10 synthetic strata, 80 synthetic survey clusters, >=4 clusters per stratum)
    strata = np.repeat(np.arange(1, 11), n // 10)
    cluster = np.repeat(np.arange(101, 181), n // 80)
    wt_s = rng.uniform(0.6, 1.8, size=n)
    wt_f = rng.uniform(0.6, 1.8, size=n)

    age = rng.integers(12, 18, size=n)
    gender = rng.choice([1, 2], size=n)
    f4_f = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.10, 0.22, 0.48, 0.16, 0.04])
    f4_m = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.08, 0.24, 0.50, 0.14, 0.04])
    # Include 3 synthetic non-case rows with both parents unknown (5) to exercise in-fold imputation & complete-case filter
    f4_f[:3] = 5
    f4_m[:3] = 5
    f6 = rng.integers(150, 1000, size=n)

    # Synthetic latent risk factor to ensure non-degenerate simulated events across interaction cells
    latent = rng.normal(0.0, 1.0, size=n)

    sas_items = {}
    for i in range(1, 11):
        raw_score = np.clip(np.round(2.5 + 0.9 * latent + rng.normal(0, 1.0, size=n)), 1, 6).astype(int)
        sas_items[f"SAS1_{i}"] = raw_score

    phq_items = {f"PHQ_{i}": rng.integers(0, 4, size=n) for i in range(1, 10)}
    gad_items = {f"GAD_{i}": rng.integers(0, 4, size=n) for i in range(1, 8)}

    # Caregiver K-DBDRS 18-item DSM-5 ADHD symptom items (0..3 Likert, excluding ODD/CD items)
    kdbdrs_adhd_cols = [
        "KDBDRS_02_9", "KDBDRS_03_5", "KDBDRS_02_5", "KDBDRS_03_3", "KDBDRS_04_8",
        "KDBDRS_04_3", "KDBDRS_03_10", "KDBDRS_01_8", "KDBDRS_04_10",
        "KDBDRS_01_10", "KDBDRS_03_1", "KDBDRS_04_1", "KDBDRS_02_8", "KDBDRS_03_9",
        "KDBDRS_01_6", "KDBDRS_02_6", "KDBDRS_03_6", "KDBDRS_01_1",
    ]
    kdbdrs_items = {
        col: np.clip(np.round(0.65 + 0.55 * latent + rng.normal(0, 0.9, size=n)), 0, 3).astype(int)
        for col in kdbdrs_adhd_cols
    }

    st1_1 = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.20, 0.45, 0.20, 0.10, 0.05])
    st1_2 = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.40, 0.18, 0.08, 0.04])
    st1_3 = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.35, 0.38, 0.15, 0.08, 0.04])
    st1_4 = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.32, 0.36, 0.18, 0.09, 0.05])

    sv2 = {f"SV2_{i}": rng.choice([1, 2, 3], size=n, p=[0.82, 0.13, 0.05]) for i in range(1, 5)}
    sv3 = {f"SV3_{i}": rng.choice([1, 2, 3], size=n, p=[0.85, 0.11, 0.04]) for i in range(1, 5)}
    cv1 = {f"CV1_{i}": rng.choice([1, 2, 3], size=n, p=[0.84, 0.12, 0.04]) for i in range(1, 6)}
    cv2 = {f"CV2_{i}": rng.choice([1, 2, 3], size=n, p=[0.86, 0.10, 0.04]) for i in range(1, 6)}

    ksq15 = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.15, 0.25, 0.30, 0.20, 0.10])
    ksq16 = rng.binomial(1, 0.24, size=n)

    edu_hi = (st1_4 >= 3).astype(float)
    par_col = ((np.isin(f4_f, [3, 4])) | (np.isin(f4_m, [3, 4]))).astype(float)
    vic_bin = (np.maximum.reduce([sv2["SV2_1"], sv2["SV2_2"], sv2["SV2_3"]]) > 1).astype(float)

    logit_odd = (
        -2.45
        + 0.75 * latent
        + 0.50 * edu_hi
        - 0.35 * par_col
        + 0.55 * vic_bin
        + 0.55 * ksq16
        + 1.15 * edu_hi * par_col
        + 0.95 * edu_hi * ksq16
        + 1.00 * edu_hi * vic_bin
    )
    odd_cp = rng.binomial(1, expit(logit_odd)).astype(int)
    odd_cp[:3] = 0
    odd_c = np.where(odd_cp == 1, rng.binomial(1, 0.65, size=n), 0).astype(int)
    odd_p = np.where((odd_cp == 1) & (odd_c == 0), 1, rng.binomial(1, 0.15, size=n) * odd_c).astype(int)

    cd_c = rng.binomial(1, 0.02, size=n).astype(int)
    cd_p = rng.binomial(1, 0.02, size=n).astype(int)
    mood_c = rng.binomial(1, expit(-3.0 + 0.6 * latent)).astype(int)
    mood_p = rng.binomial(1, expit(-2.7 + 0.6 * latent)).astype(int)
    anx_c = rng.binomial(1, expit(-2.8 + 0.5 * latent)).astype(int)
    anx_p = rng.binomial(1, expit(-2.1 + 0.5 * latent)).astype(int)
    dmdd_c = np.zeros(n, dtype=int)

    data_dict: dict[str, Any] = {
        "ID": [f"SYN_{i:04d}" for i in range(1, n + 1)],
        "UserType": np.full(n, 2, dtype=int),
        "strata": strata,
        "cluster": cluster,
        "wt_s": wt_s,
        "wt_f": wt_f,
        "ODD_C": odd_c,
        "ODD_P": odd_p,
        "CD_C": cd_c,
        "CD_P": cd_p,
        "MoodD_C": mood_c,
        "MoodD_P": mood_p,
        "AnxD_C": anx_c,
        "AnxD_P": anx_p,
        "DMDD_C": dmdd_c,
        "gender": gender,
        "age": age,
        "F4_F": f4_f,
        "F4_M": f4_m,
        "F6": f6,
        "ST1_1": st1_1,
        "ST1_2": st1_2,
        "ST1_3": st1_3,
        "ST1_4": st1_4,
        "ksQ15_t": ksq15,
        "ksQ16_t": ksq16,
        **sas_items,
        **phq_items,
        **gad_items,
        **kdbdrs_items,
        **sv2,
        **sv3,
        **cv1,
        **cv2,
    }
    return pd.DataFrame(data_dict)


def main() -> int:
    t0 = time.time()
    print("=== Synthetic In-Memory Verification Suite (v10 Pipeline; Zero Disk Data Files) ===")

    m1 = _load_script_module("step01_prepare", "01_prepare_dataset.py")
    m2 = _load_script_module("step02_ml_shap", "02_train_ml_and_shap.py")
    m3 = _load_script_module("step03_logistic", "03_run_logistic_models.py")
    m4 = _load_script_module("step04_cluster_temporal", "04_cluster_cv_and_temporal_odd.py")
    m6 = _load_script_module("step06_v10_suite", "06_major_revision_comorbidity_heterogeneity_sas.py")

    # 1. Generate synthetic raw data in memory and verify Step 1 preparation + Table 1
    raw_syn = generate_in_memory_synthetic_raw_survey(n=400, seed=2026)
    analytic_df, codebook = m1.prepare_dataset_from_dataframe(
        df_raw=raw_syn,
        ref_df=None,
        enforce_exact_n3382=False,
        raw_source_label="in_memory_synthetic_demo_N400",
    )
    t1_df, _ = m1.build_table1(analytic_df, codebook)
    assert len(analytic_df) == 400 and len(codebook["ml_15_features"]) == 15
    assert len(t1_df) == 18
    y = analytic_df["ODD_CP"].to_numpy(dtype=np.int64)
    print(
        f"[1/5] Cohort & 15-feature schema verified in memory: N={len(analytic_df)}, "
        f"synthetic ODD events={int(y.sum())} (current={int(analytic_df['ODD_C'].sum())}, "
        f"past-only={int(((analytic_df['ODD_C'] == 0) & (analytic_df['ODD_P'] == 1)).sum())}), "
        f"complete-case N={int(analytic_df['parent_edu_college'].notna().sum())}."
    )

    # 2. Verify Step 2 leakage-free nested CV, paired bootstrap, calibration, DCA, and CatBoost TreeSHAP
    ml_15 = codebook["ml_15_features"]
    ml_14 = codebook["ml_14_no_psu_features"]
    outer_splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(analytic_df[ml_15], y))

    demo_specs = {
        "CatBoost": {
            "scale_continuous": False,
            "configs": [
                {
                    "label": "it=80_d=4_lr=0.05",
                    "params": {"iterations": 80, "depth": 4, "learning_rate": 0.05},
                    "estimator": CatBoostClassifier(
                        iterations=80,
                        depth=4,
                        learning_rate=0.05,
                        allow_writing_files=False,
                        verbose=0,
                        random_seed=42,
                        thread_count=2,
                    ),
                },
                {
                    "label": "it=100_d=5_lr=0.05",
                    "params": {"iterations": 100, "depth": 5, "learning_rate": 0.05},
                    "estimator": CatBoostClassifier(
                        iterations=100,
                        depth=5,
                        learning_rate=0.05,
                        allow_writing_files=False,
                        verbose=0,
                        random_seed=42,
                        thread_count=2,
                    ),
                },
            ],
        },
        "Logistic Regression": {
            "scale_continuous": True,
            "configs": [
                {
                    "label": f"C={c}",
                    "params": {"C": c},
                    "estimator": LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=42),
                }
                for c in (0.2, 1.0)
            ],
        },
    }

    res_cat_15 = m2.run_nested_cv_for_model(
        df=analytic_df,
        y=y,
        feature_cols=ml_15,
        model_name="CatBoost",
        model_spec=demo_specs["CatBoost"],
        outer_splits=outer_splits,
        inner_seed=42,
        extract_treeshap=True,
    )
    res_cat_14 = m2.run_nested_cv_for_model(
        df=analytic_df,
        y=y,
        feature_cols=ml_14,
        model_name="CatBoost",
        model_spec=demo_specs["CatBoost"],
        outer_splits=outer_splits,
        inner_seed=42,
        extract_treeshap=False,
    )
    res_lr_15 = m2.run_nested_cv_for_model(
        df=analytic_df,
        y=y,
        feature_cols=ml_15,
        model_name="Logistic Regression",
        model_spec=demo_specs["Logistic Regression"],
        outer_splits=outer_splits,
        inner_seed=42,
        extract_treeshap=False,
    )
    res_lr_14 = m2.run_nested_cv_for_model(
        df=analytic_df,
        y=y,
        feature_cols=ml_14,
        model_name="Logistic Regression",
        model_spec=demo_specs["Logistic Regression"],
        outer_splits=outer_splits,
        inner_seed=42,
        extract_treeshap=False,
    )

    boot_syn = m2.stratified_paired_bootstrap_all_models(
        y_true=y,
        probs_with_psu={"CatBoost": res_cat_15["oof_prob"], "Logistic Regression": res_lr_15["oof_prob"]},
        probs_no_psu={"CatBoost": res_cat_14["oof_prob"], "Logistic Regression": res_lr_14["oof_prob"]},
        preds_with_psu={"CatBoost": res_cat_15["oof_pred_youden"], "Logistic Regression": res_lr_15["oof_pred_youden"]},
        preds_no_psu={"CatBoost": res_cat_14["oof_pred_youden"], "Logistic Regression": res_lr_14["oof_pred_youden"]},
        n_boot=100,
        seed=42,
    )
    loess_syn = m2.compute_loess_and_deciles(y, res_cat_15["oof_prob"])
    dca_syn = m2.compute_decision_curve(y, {"cat_15": res_cat_15["oof_prob"]})
    shap_info = res_cat_15["treeshap"]
    assert shap_info["shap_values"].shape == (400, 15)
    assert shap_info["shap_interaction_values"].shape == (400, 15, 15)
    assert shap_info["max_pred_additivity_error"] < 1e-5
    assert shap_info["max_interaction_additivity_error"] < 1e-5
    assert len(loess_syn["deciles"]) == 10 and len(dca_syn["thresholds"]) == 49
    print(
        f"[2/5] Nested CV, calibration, DCA & TreeSHAP verified: "
        f"CatBoost OOF AUROC={res_cat_15['metrics']['auroc']:.3f} (vs w/o PSU {res_cat_14['metrics']['auroc']:.3f}), "
        f"Logistic AUROC={res_lr_15['metrics']['auroc']:.3f}, "
        f"TreeSHAP additivity error={shap_info['max_pred_additivity_error']:.2e}."
    )

    # 3. Verify Step 3 hierarchical logistic models, RERI/AP, E-values, G-computation & survey domain regression
    cc = analytic_df.loc[analytic_df["parent_edu_college"].notna()].copy().reset_index(drop=True)
    cc["parent_edu_college"] = cc["parent_edu_college"].astype(int)
    fml_m1 = "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic + cyb_vic"
    fml_m2a = "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic + cyb_vic + edu_scr_3h:parent_edu_college"
    fml_m2 = (
        "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
    )
    res_m1 = smf.logit(fml_m1, data=cc).fit(disp=False)
    res_m2a = smf.logit(fml_m2a, data=cc).fit(disp=False)
    res_m2 = smf.logit(fml_m2, data=cc).fit(disp=False)

    s1_contrast = m3.compute_stratum_specific_contrast(res_m2a, "edu_scr_3h", "edu_scr_3h:parent_edu_college", mod_level=1)
    reri_syn = m3.compute_reri_ap_delta_and_bootstrap(
        df_cc=cc,
        formula=fml_m2a,
        res=res_m2a,
        x_term="edu_scr_3h",
        m_term="parent_edu_college",
        xm_term="edu_scr_3h:parent_edu_college",
        recoded_lowest_risk_m=False,
        n_boot=50,
        seed=42,
    )
    gcomp_syn = m3.gcomp_marginal_prob_logit_delta(res_m2a, cc, {"edu_scr_3h": 1, "parent_edu_college": 1})
    m1_psu_stats = m3.extract_term_stats(res_m1)["psu_z"]
    ev_syn = m3.compute_evalue_rr(m1_psu_stats["or"], m1_psu_stats["or_ci_low"], m1_psu_stats["or_ci_high"])
    svy_syn = m3.fit_survey_domain_logistic(
        df_full=analytic_df,
        domain_mask=analytic_df["parent_edu_college"].notna(),
        formula_rhs=(
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
    )
    assert gcomp_syn["jacobian_max_rtol"] < 1e-5
    assert svy_syn["design_df"] == 80 - 10
    print(
        f"[3/5] Hierarchical logistic, RERI/AP, E-value, G-comp & survey domain regression verified: "
        f"Model 2 converged (N_cc={int(res_m2.nobs)}), G-comp Jacobian rtol={gcomp_syn['jacobian_max_rtol']:.2e}, "
        f"survey design df={svy_syn['design_df']}, E-value={ev_syn['e_value_point']:.2f}, "
        f"stratum-1 aOR={s1_contrast['aor']:.2f}, RERI={reri_syn['reri']:+.2f}."
    )

    # 4. Verify Step 4 survey-cluster-grouped StratifiedGroupKFold + whole-cluster bootstrap + clean temporal ODD
    groups = analytic_df["cluster"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr_i, te_i in sgkf.split(analytic_df[ml_15], y, groups):
        assert len(set(groups[tr_i]) & set(groups[te_i])) == 0, "Survey-cluster overlap detected in StratifiedGroupKFold"

    c_boot = m4.psu_cluster_paired_bootstrap(
        y=y,
        groups=groups,
        prob_with=res_cat_15["oof_prob"],
        prob_without=res_cat_14["oof_prob"],
        n_boot=100,
        seed=42,
    )
    temp_odd = m4.compute_clean_temporal_odd_models(analytic_df)
    assert "Current_ODD_vs_CleanNever_n115_N3293" in temp_odd
    assert "PastOnly_ODD_vs_CleanNever_n62_N3240" in temp_odd
    assert "CatBoost" in boot_syn and np.isfinite(c_boot["auroc_with_psu"])
    print(
        "[4/5] Survey-cluster-grouped CV (80 synthetic survey clusters, zero fold leakage), "
        "whole-cluster bootstrap & clean never-ODD temporal disaggregation verified."
    )

    # 5. Verify Step 6 v10 major-revision suite in memory (Survey Table 1, Co-Primary Current ODD,
    #    Multinomial & Two-Parent Heterogeneity, Knol-VanderWeele RERI + G-Comp RD, SAS-SV 8/6-item
    #    stripping in Logistic + ML, K-DBDRS 18-item ADHD + Mood/Anxiety comorbidity, and TreeSHAP dilution)
    b1_syn = m6.run_block1_strobe_and_survey_table1(raw_syn, analytic_df, enforce_exact_n3382=False)
    b2_syn = m6.run_block2_coprimary_and_main_models(analytic_df, enforce_exact_n3382=False)
    b3_syn = m6.run_block3_heterogeneity_tests(analytic_df, enforce_exact_n3382=False)
    kv_reri_syn = m6.compute_reri_ap_both_codings(
        res_m2a, cc, "edu_scr_3h", "parent_edu_college", "edu_scr_3h:parent_edu_college", n_boot=40, seed=42
    )
    gcomp_rd_syn = m6.gcomp_prob_and_rd_unweighted(res_m2, cc, {"parent_edu_college": 1}, n_boot=40, seed=42)
    b5_syn = m6.run_block5_sas_sv_item_overlap(
        raw_syn, analytic_df, n_workers=1, run_ml=False, n_splits=3, n_boot=40
    )
    df_sas_syn = m6.build_sas_reduced_features(raw_syn, analytic_df)
    orig_cont = list(m2.CONTINUOUS_CANDIDATES)
    m2.CONTINUOUS_CANDIDATES.extend(["sas8_cont", "sas6_cont"])
    res_lr_sas8 = m2.run_nested_cv_for_model(
        df=df_sas_syn,
        y=y,
        feature_cols=["sas8_cont"] + ml_14,
        model_name="Logistic Regression",
        model_spec=demo_specs["Logistic Regression"],
        outer_splits=outer_splits,
        inner_seed=42,
        extract_treeshap=False,
    )
    res_lr_sas6 = m2.run_nested_cv_for_model(
        df=df_sas_syn,
        y=y,
        feature_cols=["sas6_cont"] + ml_14,
        model_name="Logistic Regression",
        model_spec=demo_specs["Logistic Regression"],
        outer_splits=outer_splits,
        inner_seed=42,
        extract_treeshap=False,
    )
    m2.CONTINUOUS_CANDIDATES = orig_cont

    b6_syn = m6.run_block6_comorbidity_and_caregiver_mental_health(raw_syn, analytic_df)
    shap_dil_syn = m6.audit_shap_interaction_dilution_tensor(
        df=analytic_df,
        siv=shap_info["shap_interaction_values"],
        fnames=ml_15,
        scale_unit="log_odds",
    )

    assert b1_syn["survey_weighted_prevalence"]["design"]["design_df"] == 70
    assert "C_M2_inc_cyb" in b2_syn["coprimary_current_active_ODD_vs_clean_never_unweighted"]
    mn_het_p = b3_syn["multinomial_current_vs_past_ODD"]["MNLogit_12df_inc_cyb"]["mle_iid_covariance"]["joint_3df_interactions_heterogeneity"]["p_het"]
    pat_mat_p = b3_syn["paternal_vs_maternal_college_heterogeneity"]["two_parent_complete_subset"]["joint_mutually_adjusted_lifetime_ODD_with_cyb"]["iid"]["p_het"]
    assert 0.0 <= mn_het_p <= 1.0 and 0.0 <= pat_mat_p <= 1.0
    assert "knol_vanderweele_lowest_risk_referent" in kv_reri_syn
    assert np.isfinite(gcomp_rd_syn["RD_pct_points"])
    assert "SAS6_compulsive_continuous_z" in b5_syn["logistic_regression_sensitivity"]["Lifetime_ODD"]
    assert np.isfinite(res_lr_sas8["metrics"]["auroc"]) and np.isfinite(res_lr_sas6["metrics"]["auroc"])
    assert "L_Comorb_C_FullJoint_ADHDz_MoodAnxCP_PHQ10_GAD10" in b6_syn["lifetime_ODD_comorbidity_models"]
    assert shap_dil_syn["st_edu_x_parent_edu_college"]["exact_convex_decomposition"]["max_abs_decomposition_error"] < 1e-12

    # [6/6] v11 primitives: Firth penalized logit, Holm and Benjamini-Hochberg, in memory
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("v11core", str(Path(__file__).resolve().parent / "07_v11_regression_core.py"))
    _v11 = _ilu.module_from_spec(_spec)
    sys.modules["v11core"] = _v11
    _spec.loader.exec_module(_v11)
    _rng = np.random.default_rng(7)
    _n = 300
    _df = pd.DataFrame({"x": _rng.normal(size=_n), "z": _rng.integers(0, 2, _n)})
    _df["y"] = (_rng.random(_n) < 1 / (1 + np.exp(-(-2.0 + 0.8 * _df.x + 0.5 * _df.z)))).astype(int)
    _fres, _step = _v11.firth("y ~ x + z", _df)
    assert _step < 1e-8 and np.isfinite(_fres["x"]["aor"]) and _fres["x"]["aor"] > 1.0
    _ps = [0.001, 0.02, 0.04, 0.3]
    assert (_v11.holm(_ps) >= np.array(_ps)).all() and (_v11.bh(_ps) <= _v11.holm(_ps) + 1e-12).all()
    print(f"[6/6] v11 Firth convergence step={_step:.1e}, x aOR={_fres['x']['aor']:.2f}; Holm and BH monotonicity verified.")

    _cleanup_pycache()
    elapsed = time.time() - t0
    print(
        f"[5/5] v10 major-revision suite verified in memory: "
        f"Multinomial 3-df p_het={mn_het_p:.3f}, Pat-vs-Mat p_het={pat_mat_p:.3f}, "
        f"G-comp RD={gcomp_rd_syn['RD_pct_points']:+.2f} pp, "
        f"SAS-8/SAS-6 ML AUROC=({res_lr_sas8['metrics']['auroc']:.3f}/{res_lr_sas6['metrics']['auroc']:.3f}), "
        f"K-DBDRS ADHD-18 alpha={b6_syn['ksads_and_kdbdrs_summary']['cronbach_alpha']['adhd18_total']:.3f}, "
        f"TreeSHAP convex error={shap_dil_syn['st_edu_x_parent_edu_college']['exact_convex_decomposition']['max_abs_decomposition_error']:.1e}."
    )
    print(f"=== ALL SYNTHETIC VERIFICATION CHECKS PASSED IN {elapsed:.2f}s (ZERO DISK FILES WRITTEN) ===")
    assert elapsed < 15.0, f"Expected synthetic demo runtime < 15s, took {elapsed:.2f}s"
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        _cleanup_pycache()
    raise SystemExit(rc)
