#!/usr/bin/env python3
"""Step 1: Prepare analytic dataset, verify coding integrity, and generate Table 1.

Reads the authorized NMHSK-CA 2022 raw Excel dataset strictly read-only,
filters `UserType == 2` (`N = 3,382`, unique `ID` == 3,382), verifies 0 missingness
on raw scale items (`SAS1_1..10`, `PHQ_1..9`, `GAD_1..7`), optionally asserts 100% vector
equality against an institutional reference CSV when `--ref-csv` is supplied,
codes the exact 15 ML features + logistic/visualization derivatives + survey/auxiliary
sensitivity variables, and writes outputs to `--output-dir` (outside tracked source control):
- `<output-dir>/processed/odd_psu_analytic_n3382.parquet`
- `<output-dir>/processed/odd_psu_analytic_n3382.csv`
- `<output-dir>/processed/codebook_15vars.json`
- `<output-dir>/tables/Table1_Descriptive_ODD_PSU.csv`
- `<output-dir>/tables/Table1_Descriptive_ODD_PSU.md`
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]

ML_15_FEATURES: list[str] = [
    "psu_total",
    "st_edu",
    "st_game",
    "st_video",
    "st_sns",
    "sch_vic",
    "sch_perp",
    "cyb_vic",
    "cyb_perp",
    "parent_edu_college",
    "sex_female",
    "age",
    "income_100m",
    "acad_decline",
    "acad_grade",
]

ML_14_NO_PSU_FEATURES: list[str] = [f for f in ML_15_FEATURES if f != "psu_total"]
ML_13_NONPERP_WITH_PSU: list[str] = [
    f for f in ML_15_FEATURES if f not in ("sch_perp", "cyb_perp")
]
ML_12_NONPERP_NO_PSU: list[str] = [
    f for f in ML_14_NO_PSU_FEATURES if f not in ("sch_perp", "cyb_perp")
]

SURVEY_DESIGN_COLS: list[str] = ["ID", "strata", "cluster", "wt_s", "wt_f"]

LOGISTIC_AND_VIZ_COLS: list[str] = [
    "psu_z",
    "psu_z_full3382",
    "psu_clinical_high",
    "edu_scr_3h",
    "game_scr_3h",
    "video_scr_3h",
    "sns_scr_3h",
    "edu_scr_4lvl",
    "game_scr_4lvl",
    "video_scr_4lvl",
    "sns_scr_4lvl",
    "income_ge500",
    "father_edu_college",
    "mother_edu_college",
]

AUXILIARY_SENSITIVITY_COLS: list[str] = [
    "ODD_C",
    "ODD_P",
    "CD_C",
    "CD_P",
    "CD_CP",
    "parent_phq9_total",
    "parent_phq9_ge9",
    "parent_gad7_total",
    "parent_gad7_ge5",
    "sch_vic_4item",
    "sch_perp_4item",
]


def compute_cronbach_alpha(items_df: pd.DataFrame) -> float:
    """Compute Cronbach's alpha (sample variance ddof=1) across columns of items_df."""
    k = items_df.shape[1]
    if k < 2:
        raise ValueError("Cronbach's alpha requires at least 2 items.")
    item_var_sum = float(items_df.var(axis=0, ddof=1).sum())
    total_var = float(items_df.sum(axis=1).var(ddof=1))
    if total_var <= 0.0:
        raise ValueError("Total score variance must be positive.")
    return float((k / (k - 1.0)) * (1.0 - item_var_sum / total_var))


def format_p(p_val: float) -> str:
    """Format p-value cleanly for scientific tables."""
    if p_val < 0.001:
        return "<0.001"
    return f"{p_val:.3f}"


def compute_smd_cont(x0: np.ndarray, x1: np.ndarray) -> float:
    """Compute standardized mean difference (ODD minus Non-ODD) for continuous/ordinal variable."""
    m0, m1 = float(np.mean(x0)), float(np.mean(x1))
    v0, v1 = float(np.var(x0, ddof=1)), float(np.var(x1, ddof=1))
    denom = np.sqrt((v0 + v1) / 2.0)
    return float((m1 - m0) / denom) if denom > 0 else 0.0


def compute_smd_bin(p0: float, p1: float) -> float:
    """Compute standardized mean difference for binary proportion."""
    denom = np.sqrt((p0 * (1.0 - p0) + p1 * (1.0 - p1)) / 2.0)
    return float((p1 - p0) / denom) if denom > 0 else 0.0


def prepare_dataset_from_dataframe(
    df_raw: pd.DataFrame,
    ref_df: pd.DataFrame | None = None,
    enforce_exact_n3382: bool = True,
    raw_source_label: str = "NMHSK-CA 2022 raw microdata",
) -> tuple[pd.DataFrame, dict]:
    """Validate raw adolescent survey DataFrame and construct analytic DataFrame + codebook."""
    if "UserType" in df_raw.columns:
        df_raw = df_raw.loc[df_raw["UserType"] == 2].copy().reset_index(drop=True)
    else:
        df_raw = df_raw.copy().reset_index(drop=True)

    n_total = len(df_raw)
    assert df_raw["ID"].notna().all(), "Participant ID contains missing values"
    assert df_raw["ID"].nunique() == n_total, "Participant IDs must be 100% unique"

    if enforce_exact_n3382:
        assert n_total == 3382, f"Expected N=3382 for UserType==2, got {n_total}"
        if ref_df is not None:
            assert len(ref_df) == 3382, f"Expected 3382 rows in reference CSV, got {len(ref_df)}"

    # Outcome ODD_CP (combined current or past ODD)
    assert df_raw[["ODD_C", "ODD_P", "CD_C", "CD_P"]].notna().all().all(), "Diagnostic flags have NaNs"
    odd_c = (df_raw["ODD_C"] == 1).astype(int)
    odd_p = (df_raw["ODD_P"] == 1).astype(int)
    odd_cp = ((odd_c == 1) | (odd_p == 1)).astype(int)

    n_odd_cp = int(odd_cp.sum())
    n_odd_c = int(odd_c.sum())
    n_odd_past_only = int(((odd_c == 0) & (odd_p == 1)).sum())
    n_non_odd = int((odd_cp == 0).sum())

    if enforce_exact_n3382:
        assert n_odd_cp == 177, f"Expected 177 ODD_CP events, got {n_odd_cp}"
        assert n_odd_c == 115, f"Expected 115 current ODD_C events, got {n_odd_c}"
        assert n_odd_past_only == 62, f"Expected 62 past-only ODD events, got {n_odd_past_only}"
        assert n_non_odd == 3205, f"Expected 3205 Non-ODD controls, got {n_non_odd}"

    # Verify 0 missing values on raw multi-item psychometric scales before summation
    sas_cols = [f"SAS1_{i}" for i in range(1, 11)]
    phq_cols = [f"PHQ_{i}" for i in range(1, 10)]
    gad_cols = [f"GAD_{i}" for i in range(1, 8)]

    assert df_raw[sas_cols].notna().all().all(), "Missing values detected in SAS1_1..SAS1_10"
    assert df_raw[phq_cols].notna().all().all(), "Missing values detected in PHQ_1..PHQ_9"
    assert df_raw[gad_cols].notna().all().all(), "Missing values detected in GAD_1..GAD_7"

    psu_total = df_raw[sas_cols].sum(axis=1, min_count=10).astype(int)
    parent_phq9_total = df_raw[phq_cols].sum(axis=1, min_count=9).astype(int)
    parent_gad7_total = df_raw[gad_cols].sum(axis=1, min_count=7).astype(int)

    assert int(psu_total.min()) >= 10 and int(psu_total.max()) <= 60, "psu_total out of [10, 60] bounds"
    sas_cronbach_alpha = compute_cronbach_alpha(df_raw[sas_cols])

    # Screen time modalities (1=<1h, 2=1-3h, 3=3-5h, 4=5-7h, 5=>=7h)
    st_raw_cols = ["ST1_1", "ST1_2", "ST1_3", "ST1_4"]
    assert df_raw[st_raw_cols].notna().all().all(), "Missing values in ST1_1..ST1_4"
    st_video = df_raw["ST1_1"].astype(int)
    st_sns = df_raw["ST1_2"].astype(int)
    st_game = df_raw["ST1_3"].astype(int)
    st_edu = df_raw["ST1_4"].astype(int)

    for name, s in [("st_edu", st_edu), ("st_game", st_game), ("st_video", st_video), ("st_sns", st_sns)]:
        assert set(s.unique()).issubset({1, 2, 3, 4, 5}), f"Unexpected levels in {name}: {set(s.unique())}"

    edu_scr_3h = (st_edu >= 3).astype(int)
    game_scr_3h = (st_game >= 3).astype(int)
    video_scr_3h = (st_video >= 3).astype(int)
    sns_scr_3h = (st_sns >= 3).astype(int)

    edu_scr_4lvl = st_edu.clip(1, 4).astype(int)
    game_scr_4lvl = st_game.clip(1, 4).astype(int)
    video_scr_4lvl = st_video.clip(1, 4).astype(int)
    sns_scr_4lvl = st_sns.clip(1, 4).astype(int)

    edu_4lvl_counts = edu_scr_4lvl.value_counts().sort_index().to_dict()
    if enforce_exact_n3382:
        assert edu_4lvl_counts == {1: 1337, 2: 1418, 3: 374, 4: 253}, (
            f"Unexpected edu_scr_4lvl distribution: {edu_4lvl_counts}"
        )

    # School violence (3-item primary excluding SV2_4/SV3_4 online overlap; 4-item auxiliary) & cyberbullying
    sv2_3_cols = ["SV2_1", "SV2_2", "SV2_3"]
    sv3_3_cols = ["SV3_1", "SV3_2", "SV3_3"]
    sv2_4_cols = ["SV2_1", "SV2_2", "SV2_3", "SV2_4"]
    sv3_4_cols = ["SV3_1", "SV3_2", "SV3_3", "SV3_4"]
    cv1_cols = [f"CV1_{i}" for i in range(1, 6)]
    cv2_cols = [f"CV2_{i}" for i in range(1, 6)]

    for cset in [sv2_4_cols, sv3_4_cols, cv1_cols, cv2_cols]:
        assert df_raw[cset].notna().all().all(), f"Missing values in {cset}"

    sch_vic = (df_raw[sv2_3_cols].max(axis=1) > 1).astype(int)
    sch_perp = (df_raw[sv3_3_cols].max(axis=1) > 1).astype(int)
    sch_vic_4item = (df_raw[sv2_4_cols].max(axis=1) > 1).astype(int)
    sch_perp_4item = (df_raw[sv3_4_cols].max(axis=1) > 1).astype(int)
    cyb_vic = (df_raw[cv1_cols].max(axis=1) > 1).astype(int)
    cyb_perp = (df_raw[cv2_cols].max(axis=1) > 1).astype(int)

    if ref_df is not None:
        assert np.array_equal(odd_cp.to_numpy(), ref_df["ODD_CP"].to_numpy()), "ODD_CP vector mismatch vs ref CSV"
        assert np.array_equal(psu_total.to_numpy(), ref_df["SAS1_total"].to_numpy()), "psu_total mismatch vs SAS1_total"
        assert np.array_equal(sch_vic.to_numpy(), ref_df["SV2_code"].to_numpy()), "sch_vic mismatch vs SV2_code"
        assert np.array_equal(sch_perp.to_numpy(), ref_df["SV3_code"].to_numpy()), "sch_perp mismatch vs SV3_code"
        assert np.array_equal(cyb_vic.to_numpy(), ref_df["CV1_code"].to_numpy()), "cyb_vic mismatch vs CV1_code"
        assert np.array_equal(cyb_perp.to_numpy(), ref_df["CV2_code"].to_numpy()), "cyb_perp mismatch vs CV2_code"
        assert np.array_equal(parent_phq9_total.to_numpy(), ref_df["PHQ_total"].to_numpy()), "PHQ9 mismatch vs PHQ_total"
        assert np.array_equal(parent_gad7_total.to_numpy(), ref_df["GAD_total"].to_numpy()), "GAD7 mismatch vs GAD_total"

    # Parental education (highest parental education: >=1 parent college/grad [3,4] vs both <=high school [1,2])
    f_valid = df_raw["F4_F"].where(df_raw["F4_F"].isin([1, 2, 3, 4]))
    m_valid = df_raw["F4_M"].where(df_raw["F4_M"].isin([1, 2, 3, 4]))

    father_edu_college = pd.Series(
        np.where(f_valid.isna(), np.nan, (f_valid >= 3).astype(float)), index=df_raw.index
    )
    mother_edu_college = pd.Series(
        np.where(m_valid.isna(), np.nan, (m_valid >= 3).astype(float)), index=df_raw.index
    )
    both_parent_missing = f_valid.isna() & m_valid.isna()
    any_parent_college = (f_valid >= 3) | (m_valid >= 3)
    parent_edu_college = pd.Series(
        np.where(both_parent_missing, np.nan, any_parent_college.astype(float)), index=df_raw.index
    )

    cc_mask = parent_edu_college.notna()
    n_cc = int(cc_mask.sum())
    n_missing_parent_edu = int((~cc_mask).sum())
    n_odd_in_cc = int(odd_cp.loc[cc_mask].sum())
    n_father_valid = int(father_edu_college.notna().sum())
    n_mother_valid = int(mother_edu_college.notna().sum())

    if enforce_exact_n3382:
        assert n_cc == 3355, f"Expected N_cc=3355 complete cases, got {n_cc}"
        assert n_missing_parent_edu == 27, f"Expected 27 missing parent_edu_college, got {n_missing_parent_edu}"
        assert n_odd_in_cc == 177, f"Expected 177 ODD cases preserved in N_cc=3355, got {n_odd_in_cc}"
        assert n_father_valid == 3159, f"Expected N=3159 valid father_edu_college, got {n_father_valid}"
        assert n_mother_valid == 3313, f"Expected N=3313 valid mother_edu_college, got {n_mother_valid}"

    # Demographic & academic predictors
    assert df_raw[["gender", "age", "F6", "ksQ15_t", "ksQ16_t"]].notna().all().all(), (
        "Missing values in demographic/academic predictors"
    )
    assert set(df_raw["gender"].unique()).issubset({1, 2}), f"Unexpected gender codes: {set(df_raw['gender'].unique())}"
    sex_female = (df_raw["gender"] == 2).astype(int)

    age = df_raw["age"].astype(int)
    assert int(age.min()) >= 12 and int(age.max()) <= 17, f"Unexpected age range: [{age.min()}, {age.max()}]"

    income_100m = df_raw["F6"].astype(float) / 100.0
    income_ge500 = (df_raw["F6"] >= 500).astype(int)

    acad_decline = df_raw["ksQ16_t"].astype(int)
    assert set(acad_decline.unique()).issubset({0, 1}), f"Unexpected acad_decline codes: {set(acad_decline.unique())}"

    acad_grade = df_raw["ksQ15_t"].astype(int)
    assert set(acad_grade.unique()).issubset({1, 2, 3, 4, 5}), f"Unexpected acad_grade codes: {set(acad_grade.unique())}"

    # Standardized PSU scores (strictly separated cc vs full, ddof=1) & clinical high-risk cutoff
    psu_mean_cc = float(psu_total.loc[cc_mask].mean())
    psu_sd_cc = float(psu_total.loc[cc_mask].std(ddof=1))
    psu_mean_full = float(psu_total.mean())
    psu_sd_full = float(psu_total.std(ddof=1))

    psu_z = (psu_total.astype(float) - psu_mean_cc) / psu_sd_cc
    psu_z_full3382 = (psu_total.astype(float) - psu_mean_full) / psu_sd_full
    psu_clinical_high = (
        ((sex_female == 0) & (psu_total >= 31)) | ((sex_female == 1) & (psu_total >= 33))
    ).astype(int)

    # Survey design & auxiliary sensitivity variables
    assert df_raw[SURVEY_DESIGN_COLS].notna().all().all(), "Missing values in survey design columns"
    cd_c = (df_raw["CD_C"] == 1).astype(int)
    cd_p = (df_raw["CD_P"] == 1).astype(int)
    cd_cp = ((cd_c == 1) | (cd_p == 1)).astype(int)
    parent_phq9_ge9 = (parent_phq9_total >= 9).astype(int)
    parent_gad7_ge5 = (parent_gad7_total >= 5).astype(int)

    analytic_df = pd.DataFrame(
        {
            "ID": df_raw["ID"],
            "strata": df_raw["strata"],
            "cluster": df_raw["cluster"],
            "wt_s": df_raw["wt_s"].astype(float),
            "wt_f": df_raw["wt_f"].astype(float),
            "ODD_CP": odd_cp,
            "psu_total": psu_total,
            "st_edu": st_edu,
            "st_game": st_game,
            "st_video": st_video,
            "st_sns": st_sns,
            "sch_vic": sch_vic,
            "sch_perp": sch_perp,
            "cyb_vic": cyb_vic,
            "cyb_perp": cyb_perp,
            "parent_edu_college": parent_edu_college,
            "sex_female": sex_female,
            "age": age,
            "income_100m": income_100m,
            "acad_decline": acad_decline,
            "acad_grade": acad_grade,
            "psu_z": psu_z,
            "psu_z_full3382": psu_z_full3382,
            "psu_clinical_high": psu_clinical_high,
            "edu_scr_3h": edu_scr_3h,
            "game_scr_3h": game_scr_3h,
            "video_scr_3h": video_scr_3h,
            "sns_scr_3h": sns_scr_3h,
            "edu_scr_4lvl": edu_scr_4lvl,
            "game_scr_4lvl": game_scr_4lvl,
            "video_scr_4lvl": video_scr_4lvl,
            "sns_scr_4lvl": sns_scr_4lvl,
            "income_ge500": income_ge500,
            "father_edu_college": father_edu_college,
            "mother_edu_college": mother_edu_college,
            "ODD_C": odd_c,
            "ODD_P": odd_p,
            "CD_C": cd_c,
            "CD_P": cd_p,
            "CD_CP": cd_cp,
            "parent_phq9_total": parent_phq9_total,
            "parent_phq9_ge9": parent_phq9_ge9,
            "parent_gad7_total": parent_gad7_total,
            "parent_gad7_ge5": parent_gad7_ge5,
            "sch_vic_4item": sch_vic_4item,
            "sch_perp_4item": sch_perp_4item,
        }
    )

    assert len(ML_15_FEATURES) == 15
    assert len(ML_14_NO_PSU_FEATURES) == 14
    assert len(ML_13_NONPERP_WITH_PSU) == 13
    assert len(ML_12_NONPERP_NO_PSU) == 12
    assert set(ML_15_FEATURES).isdisjoint(set(AUXILIARY_SENSITIVITY_COLS))
    assert set(ML_15_FEATURES).isdisjoint(set(SURVEY_DESIGN_COLS))
    assert set(ML_15_FEATURES).isdisjoint(set(LOGISTIC_AND_VIZ_COLS))

    missing_summary = {col: int(analytic_df[col].isna().sum()) for col in analytic_df.columns}
    codebook = {
        "study_title": (
            "Problematic Smartphone Use and Contextual Educational Screen-Time Interactions in "
            "Adolescent Oppositional Defiant Disorder: Explainable Machine Learning and Logistic "
            "Regression Analysis of a Nationwide Korean Survey"
        ),
        "source_dataset": {
            "source_label": raw_source_label,
            "filter_rule": "UserType == 2 (nationally representative adolescents aged 12-17 years)",
            "n_total": n_total,
            "unique_id_count": int(analytic_df["ID"].nunique()),
            "n_complete_case_logistic": n_cc,
            "n_missing_parent_edu_college": n_missing_parent_edu,
            "n_odd_cp_total": n_odd_cp,
            "n_odd_cp_complete_case": n_odd_in_cc,
            "n_odd_current": n_odd_c,
            "n_odd_past_only": n_odd_past_only,
            "n_non_odd_total": n_non_odd,
            "n_non_odd_complete_case": int((odd_cp.loc[cc_mask] == 0).sum()),
            "odd_prevalence_pct_total": round(100.0 * n_odd_cp / n_total, 4),
            "odd_prevalence_pct_complete_case": round(100.0 * n_odd_in_cc / n_cc, 4),
        },
        "psychometrics_and_standardization": {
            "sas_sv_10_items": sas_cols,
            "sas_sv_raw_missing_count": 0,
            "sas_sv_cronbach_alpha_n3382": round(sas_cronbach_alpha, 6),
            "phq9_raw_missing_count": 0,
            "gad7_raw_missing_count": 0,
            "psu_z_cc3355": {
                "sample_n": n_cc,
                "ddof": 1,
                "mean": psu_mean_cc,
                "sd": psu_sd_cc,
                "verify_mean_on_cc": round(float(psu_z.loc[cc_mask].mean()), 12),
                "verify_sd_on_cc": round(float(psu_z.loc[cc_mask].std(ddof=1)), 12),
            },
            "psu_z_full3382": {
                "sample_n": n_total,
                "ddof": 1,
                "mean": psu_mean_full,
                "sd": psu_sd_full,
                "verify_mean_on_full": round(float(psu_z_full3382.mean()), 12),
                "verify_sd_on_full": round(float(psu_z_full3382.std(ddof=1)), 12),
            },
            "psu_clinical_high_rule": "sex_female == 0: psu_total >= 31; sex_female == 1: psu_total >= 33",
        },
        "outcome_variable": "ODD_CP",
        "ml_15_features": ML_15_FEATURES,
        "ml_14_no_psu_features": ML_14_NO_PSU_FEATURES,
        "ml_13_nonperp_with_psu": ML_13_NONPERP_WITH_PSU,
        "ml_12_nonperp_no_psu": ML_12_NONPERP_NO_PSU,
        "logistic_and_viz_columns": LOGISTIC_AND_VIZ_COLS,
        "survey_design_columns": SURVEY_DESIGN_COLS,
        "auxiliary_sensitivity_only": AUXILIARY_SENSITIVITY_COLS,
        "edu_scr_4lvl_counts_n3382": {str(k): int(v) for k, v in edu_4lvl_counts.items()},
        "edu_scr_4lvl_counts_cc3355": {
            str(k): int(v)
            for k, v in edu_scr_4lvl.loc[cc_mask].value_counts().sort_index().items()
        },
        "missing_counts_by_column": missing_summary,
    }
    return analytic_df, codebook


def build_table1(df: pd.DataFrame, codebook: dict) -> tuple[pd.DataFrame, str]:
    """Generate Table 1 (CSV DataFrame and GFM Markdown)."""
    mask_0 = df["ODD_CP"] == 0
    mask_1 = df["ODD_CP"] == 1
    n_tot = len(df)
    n_0 = int(mask_0.sum())
    n_1 = int(mask_1.sum())

    col_tot = f"Total (n = {n_tot:,})"
    col_0 = f"Non-ODD (n = {n_0:,})"
    col_1 = f"ODD (n = {n_1:,})"

    rows: list[dict[str, str]] = []

    def add_continuous_row(var_code: str, label: str, col_name: str, decimals: int = 2) -> None:
        s_all = df[col_name].dropna().astype(float)
        s_0 = df.loc[mask_0, col_name].dropna().astype(float)
        s_1 = df.loc[mask_1, col_name].dropna().astype(float)
        t_stat, p_val = stats.ttest_ind(s_1.to_numpy(), s_0.to_numpy(), equal_var=False)
        smd = compute_smd_cont(s_0.to_numpy(), s_1.to_numpy())
        rows.append(
            {
                "Variable_Code": var_code,
                "Characteristic": label,
                col_tot: f"{s_all.mean():.{decimals}f} ± {s_all.std(ddof=1):.{decimals}f}",
                col_0: f"{s_0.mean():.{decimals}f} ± {s_0.std(ddof=1):.{decimals}f}",
                col_1: f"{s_1.mean():.{decimals}f} ± {s_1.std(ddof=1):.{decimals}f}",
                "Test_Type": "Welch t-test",
                "Statistic": f"t = {t_stat:.2f}",
                "SMD": f"{smd:+.2f}",
                "P-value": format_p(float(p_val)),
                "Raw_P": f"{float(p_val):.6e}",
            }
        )

    def add_binary_row(var_code: str, label: str, cond_series: pd.Series) -> None:
        c_tot = int(cond_series.sum())
        c_0 = int(cond_series.loc[mask_0].sum())
        c_1 = int(cond_series.loc[mask_1].sum())

        pct_tot = 100.0 * c_tot / n_tot
        pct_0 = 100.0 * c_0 / n_0
        pct_1 = 100.0 * c_1 / n_1

        table_2x2 = np.array([[c_0, n_0 - c_0], [c_1, n_1 - c_1]], dtype=int)
        if c_tot == 0 or c_tot == n_tot:
            chi2_stat, p_val = 0.0, 1.0
        else:
            chi2_stat, p_val, _, _ = stats.chi2_contingency(table_2x2, correction=False)
        smd = compute_smd_bin(c_0 / n_0, c_1 / n_1)
        rows.append(
            {
                "Variable_Code": var_code,
                "Characteristic": label,
                col_tot: f"{c_tot:,} ({pct_tot:.1f}%)",
                col_0: f"{c_0:,} ({pct_0:.1f}%)",
                col_1: f"{c_1:,} ({pct_1:.1f}%)",
                "Test_Type": "Pearson chi-square",
                "Statistic": f"χ² = {chi2_stat:.2f}",
                "SMD": f"{smd:+.2f}",
                "P-value": format_p(float(p_val)),
                "Raw_P": f"{float(p_val):.6e}",
            }
        )

    add_continuous_row("psu_total", "Problematic smartphone use (SAS-SV, 10–60), mean ± SD", "psu_total")
    add_binary_row(
        "psu_clinical_high",
        "Clinical high-risk PSU (male ≥31, female ≥33), n (%)",
        df["psu_clinical_high"] == 1,
    )
    add_binary_row("edu_scr_3h", "Educational screen time ≥3 h/day, n (%)", df["edu_scr_3h"] == 1)
    add_binary_row("game_scr_3h", "Gaming screen time ≥3 h/day, n (%)", df["game_scr_3h"] == 1)
    add_binary_row("video_scr_3h", "Video/streaming screen time ≥3 h/day, n (%)", df["video_scr_3h"] == 1)
    add_binary_row("sns_scr_3h", "Social networking (SNS) screen time ≥3 h/day, n (%)", df["sns_scr_3h"] == 1)

    add_binary_row("sch_vic", "Offline school violence victimization, n (%)", df["sch_vic"] == 1)
    add_binary_row("sch_perp", "Offline school violence perpetration, n (%)", df["sch_perp"] == 1)
    add_binary_row("cyb_vic", "Cyberbullying victimization, n (%)", df["cyb_vic"] == 1)
    add_binary_row("cyb_perp", "Cyberbullying perpetration, n (%)", df["cyb_perp"] == 1)

    c_col_0 = int((df.loc[mask_0, "parent_edu_college"] == 1).sum())
    c_col_1 = int((df.loc[mask_1, "parent_edu_college"] == 1).sum())
    c_hs_0 = int((df.loc[mask_0, "parent_edu_college"] == 0).sum())
    c_hs_1 = int((df.loc[mask_1, "parent_edu_college"] == 0).sum())
    chi2_cc, p_cc, _, _ = stats.chi2_contingency(
        np.array([[c_col_0, c_hs_0], [c_col_1, c_hs_1]], dtype=int), correction=False
    )

    add_binary_row(
        "parent_edu_college",
        "Parental highest education: college or higher^a, n (%)",
        df["parent_edu_college"] == 1,
    )
    add_binary_row(
        "parent_edu_highschool_or_less",
        "Parental highest education: high school or lower^a, n (%)",
        df["parent_edu_college"] == 0,
    )
    add_binary_row(
        "parent_edu_missing",
        "Parental highest education: unknown/missing^a, n (%)",
        df["parent_edu_college"].isna(),
    )

    add_binary_row("sex_female", "Female sex, n (%)", df["sex_female"] == 1)
    add_continuous_row("age", "Age (years), mean ± SD", "age")
    add_continuous_row("income_100m", "Monthly household income (1,000,000 KRW), mean ± SD", "income_100m")
    add_binary_row("acad_decline", "Recent academic performance decline, n (%)", df["acad_decline"] == 1)
    add_continuous_row("acad_grade", "Academic achievement tier (1 = top to 5 = bottom), mean ± SD", "acad_grade")

    t1_df = pd.DataFrame(rows)

    md_df = t1_df.rename(columns={col_tot: "Total Cohort"})
    md_cols = ["Characteristic", col_0, col_1, "Total Cohort", "P-value"]
    md_lines = [
        f"# Table 1. Descriptive Characteristics of the Study Population by Adolescent ODD Status (N = {n_tot:,})",
        "",
        "| " + " | ".join(md_cols) + " |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Total participants, N | {n_0:,} | {n_1:,} | {n_tot:,} | — |",
    ]
    for _, r in md_df.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in md_cols) + " |")

    alpha_sas = codebook["psychometrics_and_standardization"]["sas_sv_cronbach_alpha_n3382"]
    n_cc = codebook["source_dataset"]["n_complete_case_logistic"]
    n_non_odd_cc = codebook["source_dataset"]["n_non_odd_complete_case"]
    md_lines.extend(
        [
            "",
            (
                "*Note.* Values are unweighted mean ± SD for continuous variables (Welch's two-sample *t*-test) "
                "and n (%) for categorical variables (Pearson's χ² test). ODD = oppositional defiant disorder; "
                f"PSU = problematic smartphone use (10-item SAS-SV; Cronbach's α = {alpha_sas:.3f})."
            ),
            (
                f"^a Complete parental education data were available for N = {n_cc:,} adolescents "
                f"(Non-ODD n = {n_non_odd_cc:,}; ODD n = {n_1:,}; complete-case χ² = {chi2_cc:.2f}, *p* = {p_cc:.4f})."
            ),
            "",
        ]
    )
    return t1_df, "\n".join(md_lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare NMHSK-CA 2022 adolescent ODD analytic dataset and Table 1."
    )
    parser.add_argument(
        "--raw-xlsx",
        type=Path,
        default=Path(os.environ.get("NMHSK_RAW_DATA_PATH", "")),
        help=(
            "Path to authorized NMHSK-CA 2022 raw Excel/CSV microdata file "
            "(or set environment variable NMHSK_RAW_DATA_PATH)."
        ),
    )
    parser.add_argument(
        "--ref-csv",
        type=Path,
        default=Path(os.environ["NMHSK_REF_CSV_PATH"]) if os.environ.get("NMHSK_REF_CSV_PATH") else None,
        help="Optional reference CSV for 100%% element-wise vector equality verification.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("ODD_OUTPUT_DIR", str(REPO_ROOT / "outputs"))),
        help="Output root directory (git-ignored; defaults to ./outputs or ODD_OUTPUT_DIR).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not str(args.raw_xlsx) or str(args.raw_xlsx) == ".":
        raise SystemExit(
            "ERROR: Raw NMHSK-CA 2022 microdata path required. Pass --raw-xlsx /path/to/adolescents_data.xlsx "
            "or set NMHSK_RAW_DATA_PATH. To run a no-data smoke check, run: python scripts/verify_synthetic_demo.py"
        )
    if not args.raw_xlsx.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {args.raw_xlsx}")

    if args.raw_xlsx.suffix.lower() in (".xlsx", ".xls"):
        raw_all = pd.read_excel(args.raw_xlsx)
    else:
        raw_all = pd.read_csv(args.raw_xlsx)

    ref_df = pd.read_csv(args.ref_csv) if (args.ref_csv is not None and args.ref_csv.is_file()) else None

    out_root = args.output_dir.resolve()
    proc_dir = out_root / "processed"
    tables_dir = out_root / "tables"
    proc_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    analytic_df, codebook = prepare_dataset_from_dataframe(
        df_raw=raw_all,
        ref_df=ref_df,
        enforce_exact_n3382=True,
        raw_source_label=args.raw_xlsx.name,
    )

    out_parquet = proc_dir / "odd_psu_analytic_n3382.parquet"
    out_csv = proc_dir / "odd_psu_analytic_n3382.csv"
    out_codebook = proc_dir / "codebook_15vars.json"
    out_t1_csv = tables_dir / "Table1_Descriptive_ODD_PSU.csv"
    out_t1_md = tables_dir / "Table1_Descriptive_ODD_PSU.md"

    analytic_df.to_parquet(out_parquet, index=False)
    analytic_df.to_csv(out_csv, index=False)
    out_codebook.write_text(json.dumps(codebook, indent=2, ensure_ascii=False), encoding="utf-8")

    t1_df, t1_md = build_table1(analytic_df, codebook)
    t1_df.to_csv(out_t1_csv, index=False)
    out_t1_md.write_text(t1_md, encoding="utf-8")

    print(
        f"OK: Prepared dataset N={len(analytic_df)} (unique IDs={analytic_df['ID'].nunique()}), "
        f"ODD_CP={int(analytic_df['ODD_CP'].sum())} (current={int(analytic_df['ODD_C'].sum())}, "
        f"past_only={int(((analytic_df['ODD_C'] == 0) & (analytic_df['ODD_P'] == 1)).sum())}), "
        f"N_cc={int(analytic_df['parent_edu_college'].notna().sum())}."
    )
    print(f"OK: Saved outputs under {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
