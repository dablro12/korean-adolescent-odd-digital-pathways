#!/usr/bin/env python3
"""Task 3 (Gate 3): 10:1 EPV Hierarchical Logistic Regression, Additive RERI/AP,
G-Computation 95% CI Curves, and Supplementary Sensitivities (Tables S2-S5).

Implements Track 2 strictly per official specification v2.0 (Section 5):
1. Locks complete-case analytic sample `cc = df[df["parent_edu_college"].notna()].copy()`
   (`N = 3,355`, `ODD_CP = 177 [100% preserved]`, `Non-ODD = 3,178`), verifies `psu_z`
   mean/SD on `cc`, and verifies `|aOR(psu_z) - aOR(psu_z_full3382)| < 0.005` in Models 1 & 2D.
2. Writes `artifacts_ml/confounder_dag.json` defining the DAG for `edu_scr_3h -> ODD_CP`
   and `psu_z -> ODD_CP` with pre-exposure/concurrent confounders
   (`age, sex_female, parent_edu_college, psu_z, sch_vic, acad_decline`), passing
   `adjustment_set_helper.py --strict` with 0 Major/Minor flags.
3. Fits hierarchical logistic models on exact `N = 3,355`:
   - `Model 0` (Univariable ORs for all candidate predictors)
   - `Model 1` (`k = 7, EPV = 25.29`): verifies `income_100m` `p >= 0.05` (and auxiliary
     `income_ge500` `p >= 0.05`), computes VanderWeele E-values (point & CI limit) for
     `psu_z` and `edu_scr_3h`, and logs formal 10:1 EPV parsimony evaluation of household income.
   - `Model 1_noinc` (`k = 6, EPV = 29.50`): nested LRT base for `Model 2A` & `Model 2C`.
   - `Model 1+` (`k = 7, EPV = 25.29`): nested LRT & hierarchy base for `Model 2B` & `Model 2D`.
   - `Model 2A` (`k = 7, EPV = 25.29`): `Model 1_noinc + edu_scr_3h:parent_edu_college` (`df=1`).
   - `Model 2B` (`k = 8, EPV = 22.12`): `Model 1+ + edu_scr_3h:acad_decline` (`df=1`).
   - `Model 2C` (`k = 7, EPV = 25.29`): `Model 1_noinc + edu_scr_3h:sch_vic` (`df=1`).
   - `Model 2D` (`k = 10, EPV = 17.70 >= 10`): joint 3-interaction model (`df=3` vs `Model 1+`),
     plus `Model 2D_with_income` (`k = 11`) recorded in diagnostics JSON.
   - `Model 4L_A / 4L_B / 4L_C`: 4-level educational screen time (`C(edu_scr_4lvl) * moderator`)
     with `df = 3` global interaction LRT.
4. Records comprehensive diagnostics in `artifacts_ml/logistic_model_diagnostics.json`:
   `nobs`, `n_events`, `k`, `EPV`, `AIC`, `BIC`, `Nagelkerke_R2`, apparent `C_statistic`,
   Harrell `B = 500` optimism-corrected `C_statistic` & `calibration_slope`, main-effect &
   design `max_VIF`, Box-Tidwell linearity p-values (`age * ln(age)`, `psu_total * ln(psu_total)`),
   LRT chi-square & p-values, and VanderWeele E-values.
5. Generates `tables/Table3_Logistic_Model1_Model2.{csv,md}` and
   `tables/Table4_StratumSpecific_and_Additive_Interactions.{csv,md}` (stratum-specific aORs
   verified `< 1e-6` against `res.t_test()`, multiplicative ROR, LRT p, and additive RERI & AP
   with analytical Delta-method 95% CIs + `B = 2,000` bootstrap 95% CIs, including native and
   lowest-risk referent `College+ & <3h` coding for `Model 2A`).
6. Computes G-computation population-standardized marginal predicted probabilities (%) +
   Logit-link Delta-method 95% CIs (verified `rtol < 1e-5` against central finite-difference
   numerical Jacobians) and cell counts (`n_cell`, `events_cell`):
   - `artifacts_ml/interaction_curves_4level.csv` (`24` rows)
   - `artifacts_ml/interaction_curves_binary.csv` (`12` rows)
   - `artifacts_ml/interaction_curves_4screentypes.csv` (`32` rows)
7. Builds 4 Supplementary Sensitivity Tables (`Tables S2-S5`):
   - `tables/TableS2_NoPSU_Logistic.{csv,md}`
   - `tables/TableS3_SurveyWeighted_Logistic.{csv,md}` (exact full-cohort `N = 3,382`
     ultimate-cluster Taylor-linearization domain estimation + design-df t-distribution 95% CIs,
     verified against `samplics` on `cc`)
   - `tables/TableS4_AltEdu_Cyber_LeisureScreen_Logistic.{csv,md}`
   - `tables/TableS5_ParentalPsych_PureODD_CurrentODD_Logistic.{csv,md}`
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

import argparse
import os

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(REPO_ROOT / "outputs")))
DATA_DIR = OUT_ROOT / "processed"
ARTIFACTS_DIR = OUT_ROOT / "artifacts_ml"
TABLES_DIR = OUT_ROOT / "tables"
QC_DIR = OUT_ROOT / "qc"

IN_PARQUET = DATA_DIR / "odd_psu_analytic_n3382.parquet"
IN_CODEBOOK = DATA_DIR / "codebook_15vars.json"

OUT_DAG = ARTIFACTS_DIR / "confounder_dag.json"
OUT_DIAG = ARTIFACTS_DIR / "logistic_model_diagnostics.json"
OUT_CURVES_4L = ARTIFACTS_DIR / "interaction_curves_4level.csv"
OUT_CURVES_BIN = ARTIFACTS_DIR / "interaction_curves_binary.csv"
OUT_CURVES_4ST = ARTIFACTS_DIR / "interaction_curves_4screentypes.csv"

OUT_T4_LOGISTIC_CSV = TABLES_DIR / "Table4_Hierarchical_Logistic_Model1_Model2_Model3.csv"
OUT_T4_LOGISTIC_MD = TABLES_DIR / "Table4_Hierarchical_Logistic_Model1_Model2_Model3.md"
OUT_T3_CSV = TABLES_DIR / "Table3_Logistic_Model1_Model2.csv"
OUT_T3_MD = TABLES_DIR / "Table3_Logistic_Model1_Model2.md"
OUT_T4_CSV = TABLES_DIR / "Table4_StratumSpecific_and_Additive_Interactions.csv"
OUT_T4_MD = TABLES_DIR / "Table4_StratumSpecific_and_Additive_Interactions.md"

OUT_TS2_CSV = TABLES_DIR / "TableS2_NoPSU_Logistic.csv"
OUT_TS2_MD = TABLES_DIR / "TableS2_NoPSU_Logistic.md"
OUT_TS3_CSV = TABLES_DIR / "TableS3_SurveyWeighted_Logistic.csv"
OUT_TS3_MD = TABLES_DIR / "TableS3_SurveyWeighted_Logistic.md"
OUT_TS4_CSV = TABLES_DIR / "TableS4_AltEdu_Cyber_LeisureScreen_Logistic.csv"
OUT_TS4_MD = TABLES_DIR / "TableS4_AltEdu_Cyber_LeisureScreen_Logistic.md"
OUT_TS5_CSV = TABLES_DIR / "TableS5_ParentalPsych_PureODD_CurrentODD_Logistic.csv"
OUT_TS5_MD = TABLES_DIR / "TableS5_ParentalPsych_PureODD_CurrentODD_Logistic.md"


def _configure_output_paths(out_root: Path, input_parquet: Path | None = None, codebook_json: Path | None = None) -> None:
    global DATA_DIR, ARTIFACTS_DIR, TABLES_DIR, QC_DIR
    global IN_PARQUET, IN_CODEBOOK, OUT_DAG, OUT_DIAG, OUT_CURVES_4L, OUT_CURVES_BIN, OUT_CURVES_4ST
    global OUT_T4_LOGISTIC_CSV, OUT_T4_LOGISTIC_MD, OUT_T3_CSV, OUT_T3_MD, OUT_T4_CSV, OUT_T4_MD
    global OUT_TS2_CSV, OUT_TS2_MD, OUT_TS3_CSV, OUT_TS3_MD, OUT_TS4_CSV, OUT_TS4_MD, OUT_TS5_CSV, OUT_TS5_MD
    DATA_DIR = out_root / "processed"
    ARTIFACTS_DIR = out_root / "artifacts_ml"
    TABLES_DIR = out_root / "tables"
    QC_DIR = out_root / "qc"
    IN_PARQUET = input_parquet.resolve() if input_parquet else (DATA_DIR / "odd_psu_analytic_n3382.parquet")
    IN_CODEBOOK = codebook_json.resolve() if codebook_json else (DATA_DIR / "codebook_15vars.json")
    OUT_DAG = ARTIFACTS_DIR / "confounder_dag.json"
    OUT_DIAG = ARTIFACTS_DIR / "logistic_model_diagnostics.json"
    OUT_CURVES_4L = ARTIFACTS_DIR / "interaction_curves_4level.csv"
    OUT_CURVES_BIN = ARTIFACTS_DIR / "interaction_curves_binary.csv"
    OUT_CURVES_4ST = ARTIFACTS_DIR / "interaction_curves_4screentypes.csv"
    OUT_T4_LOGISTIC_CSV = TABLES_DIR / "Table4_Hierarchical_Logistic_Model1_Model2_Model3.csv"
    OUT_T4_LOGISTIC_MD = TABLES_DIR / "Table4_Hierarchical_Logistic_Model1_Model2_Model3.md"
    OUT_T3_CSV = TABLES_DIR / "Table3_Logistic_Model1_Model2.csv"
    OUT_T3_MD = TABLES_DIR / "Table3_Logistic_Model1_Model2.md"
    OUT_T4_CSV = TABLES_DIR / "Table4_StratumSpecific_and_Additive_Interactions.csv"
    OUT_T4_MD = TABLES_DIR / "Table4_StratumSpecific_and_Additive_Interactions.md"
    OUT_TS2_CSV = TABLES_DIR / "TableS2_NoPSU_Logistic.csv"
    OUT_TS2_MD = TABLES_DIR / "TableS2_NoPSU_Logistic.md"
    OUT_TS3_CSV = TABLES_DIR / "TableS3_SurveyWeighted_Logistic.csv"
    OUT_TS3_MD = TABLES_DIR / "TableS3_SurveyWeighted_Logistic.md"
    OUT_TS4_CSV = TABLES_DIR / "TableS4_AltEdu_Cyber_LeisureScreen_Logistic.csv"
    OUT_TS4_MD = TABLES_DIR / "TableS4_AltEdu_Cyber_LeisureScreen_Logistic.md"
    OUT_TS5_CSV = TABLES_DIR / "TableS5_ParentalPsych_PureODD_CurrentODD_Logistic.csv"
    OUT_TS5_MD = TABLES_DIR / "TableS5_ParentalPsych_PureODD_CurrentODD_Logistic.md"


# ---------------------------------------------------------------------------
# Formatting & Biostatistics Utility Functions
# ---------------------------------------------------------------------------

def format_p(p_val: float) -> str:
    if np.isnan(p_val):
        return "—"
    if p_val < 0.001:
        return "<0.001"
    return f"{p_val:.3f}"


def format_p_eq(p_val: float) -> str:
    if np.isnan(p_val):
        return "p=—"
    if p_val < 0.001:
        return "p<0.001"
    return f"p={p_val:.3f}"


def format_or_ci_p(or_val: float, ci_low: float, ci_high: float, p_val: float) -> str:
    return f"{or_val:.2f} ({ci_low:.2f}–{ci_high:.2f}), {format_p_eq(p_val)}"


def format_or_ci(or_val: float, ci_low: float, ci_high: float) -> str:
    return f"{or_val:.2f} ({ci_low:.2f}–{ci_high:.2f})"


def compute_evalue_rr(rr: float, ci_low: float, ci_high: float) -> dict[str, float]:
    """Compute VanderWeele & Ding (2017) E-value for rare-outcome OR (~5.23% < 15%)."""
    def _ev(r: float) -> float:
        if r <= 1.0:
            return 1.0
        return float(r + math.sqrt(r * (r - 1.0)))

    if rr >= 1.0:
        point_ev = _ev(rr)
        ci_ev = 1.0 if ci_low <= 1.0 else _ev(ci_low)
    else:
        rr_star = 1.0 / rr
        point_ev = _ev(rr_star)
        ci_ev = 1.0 if ci_high >= 1.0 else _ev(1.0 / ci_high)

    return {
        "e_value_point": float(point_ev),
        "e_value_ci_limit": float(ci_ev),
    }


def compute_nagelkerke_r2(llf: float, llnull: float, n: int) -> float:
    """Compute Nagelkerke's pseudo-R^2 from fitted and null log-likelihoods."""
    r2_cs = 1.0 - math.exp((2.0 / n) * (llnull - llf))
    max_r2_cs = 1.0 - math.exp((2.0 / n) * llnull)
    return float(r2_cs / max_r2_cs) if max_r2_cs > 0 else 0.0


def compute_max_vif(X_df: pd.DataFrame) -> dict[str, Any]:
    """Compute VIF across non-constant columns after adding intercept."""
    cols = [c for c in X_df.columns if c not in ("Intercept", "const")]
    if len(cols) <= 1:
        return {"max_vif": 1.0, "vifs": {c: 1.0 for c in cols}}
    X_with_const = sm.add_constant(X_df[cols].astype(float), has_constant="add")
    mat = X_with_const.to_numpy(dtype=float)
    col_names = list(X_with_const.columns)
    vifs: dict[str, float] = {}
    for idx, cname in enumerate(col_names):
        if cname in ("const", "Intercept"):
            continue
        vifs[cname] = float(variance_inflation_factor(mat, idx))
    return {"max_vif": float(max(vifs.values())), "vifs": vifs}


def fit_logit_matrix(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Fast Newton-Raphson / L-BFGS logistic fit via statsmodels Logit for bootstrap loops."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = sm.Logit(y, X)
        try:
            res = mod.fit(disp=False, maxiter=100)
            if not res.mle_retvals.get("converged", True):
                res = mod.fit(method="bfgs", disp=False, maxiter=200)
        except Exception:
            res = mod.fit(method="bfgs", disp=False, maxiter=200)
    return (
        np.asarray(res.params, dtype=float),
        np.asarray(res.cov_params(), dtype=float),
        float(res.llf),
        bool(res.mle_retvals.get("converged", True)),
    )


def harrell_optimism_bootstrap(
    y: np.ndarray,
    X: np.ndarray,
    apparent_beta: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Harrell's B=500 bootstrap optimism correction for C-statistic and calibration slope."""
    rng = np.random.default_rng(seed)
    n = len(y)
    lp_orig = X @ apparent_beta
    p_orig = expit(lp_orig)
    c_app = float(roc_auc_score(y, p_orig))

    opt_c_list: list[float] = []
    slope_test_list: list[float] = []

    attempts = 0
    while len(opt_c_list) < n_boot and attempts < n_boot * 3:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() < 15 or (n - yb.sum()) < 15:
            continue
        Xb = X[idx]
        try:
            beta_b, _, _, conv = fit_logit_matrix(yb, Xb)
            if not conv or not np.all(np.isfinite(beta_b)):
                continue
            p_boot_in = expit(Xb @ beta_b)
            lp_boot_orig = X @ beta_b
            p_boot_orig = expit(lp_boot_orig)

            c_boot = float(roc_auc_score(yb, p_boot_in))
            c_test = float(roc_auc_score(y, p_boot_orig))
            opt_c_list.append(c_boot - c_test)

            # Calibration slope of bootstrap linear predictor evaluated on original cohort
            X_cal = np.column_stack([np.ones(n, dtype=float), lp_boot_orig])
            cal_params, _, _, cal_conv = fit_logit_matrix(y, X_cal)
            if cal_conv and np.all(np.isfinite(cal_params)):
                slope_test_list.append(float(cal_params[1]))
        except Exception:
            continue

    mean_opt_c = float(np.mean(opt_c_list))
    c_corr = float(c_app - mean_opt_c)
    cal_slope_corr = float(np.mean(slope_test_list)) if slope_test_list else 1.0
    return {
        "apparent_c_statistic": c_app,
        "mean_optimism_c": mean_opt_c,
        "optimism_corrected_c_statistic": c_corr,
        "apparent_calibration_slope": 1.0,
        "optimism_corrected_calibration_slope": cal_slope_corr,
        "n_bootstrap_completed": len(opt_c_list),
    }


def extract_term_stats(res: Any) -> dict[str, dict[str, float]]:
    """Extract beta, SE, Wald z, p, OR, and 95% CI for every parameter in a fitted Logit/GLM result."""
    params = res.params
    bse = res.bse
    pvals = res.pvalues
    ci = res.conf_int()
    tvals = res.tvalues
    out: dict[str, dict[str, float]] = {}
    for term in params.index:
        b = float(params[term])
        se = float(bse[term])
        lo = float(ci.loc[term, 0])
        hi = float(ci.loc[term, 1])
        out[term] = {
            "beta": b,
            "se": se,
            "z": float(tvals[term]),
            "p": float(pvals[term]),
            "or": float(math.exp(b)),
            "or_ci_low": float(math.exp(lo)),
            "or_ci_high": float(math.exp(hi)),
        }
    return out


# ---------------------------------------------------------------------------
# 1. Confounder DAG File Builder
# ---------------------------------------------------------------------------

def build_confounder_dag() -> dict[str, Any]:
    """Write `artifacts_ml/confounder_dag.json` defining DAG for `edu_scr_3h -> ODD_CP`
    and `psu_z -> ODD_CP` with pre-exposure/concurrent confounders
    (`age, sex_female, parent_edu_college, psu_z, sch_vic, acad_decline`).
    """
    dag_payload = {
        "description": (
            "Literature-motivated directed acyclic graph (DAG) for cross-sectional confounding control "
            "of daily educational screen time (edu_scr_3h) and problematic smartphone use (psu_z) "
            "on adolescent oppositional defiant disorder (ODD_CP) in complete cases (N = 3,355)."
        ),
        "exposures": ["edu_scr_3h", "psu_z"],
        "outcome": "ODD_CP",
        "proposed_adjustment_set_edu_scr_3h": [
            "age",
            "sex_female",
            "parent_edu_college",
            "psu_z",
            "sch_vic",
            "acad_decline",
        ],
        "edges": [
            # Pre-exposure demographic & family background causes
            ["age", "psu_z"],
            ["age", "edu_scr_3h"],
            ["age", "sch_vic"],
            ["age", "acad_decline"],
            ["age", "ODD_CP"],
            ["sex_female", "psu_z"],
            ["sex_female", "edu_scr_3h"],
            ["sex_female", "sch_vic"],
            ["sex_female", "ODD_CP"],
            ["parent_edu_college", "psu_z"],
            ["parent_edu_college", "edu_scr_3h"],
            ["parent_edu_college", "acad_decline"],
            ["parent_edu_college", "ODD_CP"],
            # Concurrent behavioral/contextual common causes of educational screen exposure & ODD_CP
            ["sch_vic", "psu_z"],
            ["sch_vic", "edu_scr_3h"],
            ["sch_vic", "ODD_CP"],
            ["acad_decline", "psu_z"],
            ["acad_decline", "edu_scr_3h"],
            ["acad_decline", "ODD_CP"],
            # Problematic smartphone use as common cause of prolonged screen exposure and ODD_CP
            ["psu_z", "edu_scr_3h"],
            ["psu_z", "ODD_CP"],
            # Primary direct association of educational screen time with ODD_CP
            ["edu_scr_3h", "ODD_CP"],
        ],
    }
    OUT_DAG.write_text(json.dumps(dag_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return dag_payload


# ---------------------------------------------------------------------------
# 2. Stratum-Specific Contrast & Additive Interaction (RERI / AP)
# ---------------------------------------------------------------------------

def compute_stratum_specific_contrast(
    res: Any,
    exposure_term: str,
    interaction_term: str | None,
    mod_level: int,
) -> dict[str, float]:
    """Compute stratum-specific aOR (95% CI, p) of `exposure_term` at `moderator == mod_level`
    via covariance linear combination AND assert `< 1e-6` agreement against `res.t_test()`.
    """
    names = list(res.params.index)
    c_vec = np.zeros(len(names), dtype=float)
    c_vec[names.index(exposure_term)] = 1.0
    if mod_level == 1 and interaction_term is not None:
        c_vec[names.index(interaction_term)] = 1.0

    beta_vec = res.params.to_numpy(dtype=float)
    cov_mat = res.cov_params().to_numpy(dtype=float)

    est_beta = float(c_vec @ beta_vec)
    est_se = float(math.sqrt(max(0.0, float(c_vec @ cov_mat @ c_vec))))
    z_val = est_beta / est_se
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))
    ci_low = est_beta - 1.959963984540054 * est_se
    ci_high = est_beta + 1.959963984540054 * est_se

    # Verify against statsmodels res.t_test()
    tt = res.t_test(c_vec.reshape(1, -1))
    tt_beta = float(np.squeeze(tt.effect))
    tt_se = float(np.squeeze(tt.sd))
    tt_p = float(np.squeeze(tt.pvalue))

    assert abs(est_beta - tt_beta) < 1e-10, f"Contrast beta mismatch: {est_beta} vs {tt_beta}"
    assert abs(est_se - tt_se) < 1e-10, f"Contrast SE mismatch: {est_se} vs {tt_se}"
    assert abs(p_val - tt_p) < 1e-6, f"Contrast p mismatch: {p_val} vs {tt_p}"

    return {
        "beta": est_beta,
        "se": est_se,
        "z": z_val,
        "p": p_val,
        "aor": float(math.exp(est_beta)),
        "ci_low": float(math.exp(ci_low)),
        "ci_high": float(math.exp(ci_high)),
        "t_test_max_abs_diff": float(max(abs(est_beta - tt_beta), abs(est_se - tt_se), abs(p_val - tt_p))),
    }


def compute_reri_ap_delta_and_bootstrap(
    df_cc: pd.DataFrame,
    formula: str,
    res: Any,
    x_term: str,
    m_term: str,
    xm_term: str,
    recoded_lowest_risk_m: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute RERI and AP with analytical Delta-method 95% CIs (Hosmer & Lemeshow 1992;
    Andersson et al. 2005) and B=2,000 nonparametric stratified/case bootstrap percentile 95% CIs.

    If `recoded_lowest_risk_m=True` (for preventive factor `parent_edu_college` where M=1 has
    OR < 1 at X=0, per Knol et al. 2011 recommendation to recode referent to lowest-risk
    stratum `parent_edu_college=1, edu_scr_3h=0`), defines M* = 1 - M:
      - Under M* = 1 - M and X = edu_scr_3h:
        eta(X, M*) = (beta0 + beta_M) + (beta_X + beta_XM)*X + (-beta_M)*M* + (-beta_XM)*(X * M*)
        Wait: let's check all 4 cells relative to lowest-risk referent (X=0, M=1 -> X=0, M*=0):
          Cell (X=0, M=1 [College+, <3h]): referent OR_00* = 1.0
          Cell (X=1, M=1 [College+, >=3h]): log OR_10* = beta_X + beta_XM
          Cell (X=0, M=0 [<=HS, <3h]):      log OR_01* = -beta_M
          Cell (X=1, M=0 [<=HS, >=3h]):     log OR_11* = beta_X - beta_M
        Wait! Notice what happens in Model 2A! Let's check which of the 4 cells actually has
        the lowest risk and what the joint contrast is!
        In Model 2A:
          (X=0, M=1 [College+, <3h]): log odds relative to (0,0) = beta_M = -0.689 (OR = 0.502) -> LOWEST RISK!
          (X=0, M=0 [<=HS, <3h]):     log odds relative to (0,0) = 0      (OR = 1.000)
          (X=1, M=0 [<=HS, >=3h]):    log odds relative to (0,0) = +0.338 (OR = 1.403)
          (X=1, M=1 [College+, >=3h]):log odds relative to (0,0) = -0.689 + 0.338 + 1.173 = +0.822 (OR = 2.275) -> HIGHEST RISK!
        Look at that qualitative crossover!
        Relative to the lowest-risk cell (College+ & <3h, i.e., X=0, M=1):
          - Moving only to <=HS (X=0, M=0): OR_lowEdu_only = exp(-beta_M) = 1.99 > 1
          - Moving only to >=3h while staying College+ (X=1, M=1): OR_scr_in_college = exp(beta_X + beta_XM) = 4.53 > 1!
          - Moving to BOTH <=HS and >=3h (X=1, M=0): OR_both = exp(beta_X - beta_M) = 2.79.
        Wait: if instead we measure relative to lowest-risk cell (X=0, M=1) using exposures
        E1 = (edu_scr_3h == 1) and E2 = (parent_edu_college == 1)?? No, E2=(parent_edu_college==1) at E1=0 is the referent itself!
        Let's compute BOTH:
          (1) Native coding (`referent: <=High School & <3h`, X = `edu_scr_3h`, M = `parent_edu_college`):
              OR10 = exp(b_X), OR01 = exp(b_M), OR11 = exp(b_X + b_M + b_XM)
              RERI_native = OR11 - OR10 - OR01 + 1
              AP_native = RERI_native / OR11
          (2) Lowest-risk referent coding per Knol et al. (2011) (`referent: College+ & <3h`,
              recoding preventive factor M* = 1 - `parent_edu_college` [`<=High School` = 1 vs `College+` = 0],
              X = `edu_scr_3h`):
              b1* = b_X + b_XM  (effect of >=3h within College+)
              b2* = -b_M        (effect of <=HS within <3h)
              b3* = -b_XM       (interaction of >=3h and <=HS)
              So OR10* = exp(b_X + b_XM), OR01* = exp(-b_M), OR11* = exp(b_X - b_M),
              and we ALSO report the 4 joint single-referent aORs relative to `College+ & <3h`:
              OR(College+, <3h) = 1.00 (ref), OR(<=HS, <3h) = exp(-b_M),
              OR(<=HS, >=3h) = exp(b_X - b_M), OR(College+, >=3h) = exp(b_X + b_XM)!
    """
    names = list(res.params.index)
    ix = names.index(x_term)
    im = names.index(m_term)
    ixm = names.index(xm_term)

    beta_full = res.params.to_numpy(dtype=float)
    cov_full = res.cov_params().to_numpy(dtype=float)

    sub_idx = [ix, im, ixm]
    b_sub = beta_full[sub_idx]
    V_sub = cov_full[np.ix_(sub_idx, sub_idx)]

    if recoded_lowest_risk_m:
        # Linear transformation T mapping (b_X, b_M, b_XM) -> (b1*, b2*, b3*)
        # b1* = b_X + b_XM, b2* = -b_M, b3* = -b_XM
        T = np.array(
            [
                [1.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=float,
        )
    else:
        T = np.eye(3, dtype=float)

    b1, b2, b3 = T @ b_sub
    V = T @ V_sub @ T.T

    or10 = math.exp(b1)
    or01 = math.exp(b2)
    or11 = math.exp(b1 + b2 + b3)

    reri = or11 - or10 - or01 + 1.0
    ap = reri / or11

    # Analytical gradients wrt (b1, b2, b3)
    grad_reri = np.array(
        [
            or11 - or10,
            or11 - or01,
            or11,
        ],
        dtype=float,
    )
    se_reri = float(math.sqrt(max(0.0, float(grad_reri @ V @ grad_reri))))
    z_reri = reri / se_reri if se_reri > 0 else 0.0
    p_reri = float(2.0 * stats.norm.sf(abs(z_reri)))

    # AP = 1 - (or10 + or01 - 1) / or11 = 1 - exp(-b2 - b3) - exp(-b1 - b3) + exp(-b1 - b2 - b3)
    grad_ap = np.array(
        [
            (or01 - 1.0) / or11,
            (or10 - 1.0) / or11,
            (or10 + or01 - 1.0) / or11,
        ],
        dtype=float,
    )
    se_ap = float(math.sqrt(max(0.0, float(grad_ap @ V @ grad_ap))))
    z_ap = ap / se_ap if se_ap > 0 else 0.0
    p_ap = float(2.0 * stats.norm.sf(abs(z_ap)))

    # Verify analytical gradients against central finite differences
    eps = 1e-6

    def _reri_fn(bv: np.ndarray) -> float:
        return math.exp(bv[0] + bv[1] + bv[2]) - math.exp(bv[0]) - math.exp(bv[1]) + 1.0

    def _ap_fn(bv: np.ndarray) -> float:
        o11 = math.exp(bv[0] + bv[1] + bv[2])
        return (o11 - math.exp(bv[0]) - math.exp(bv[1]) + 1.0) / o11

    b_vec = np.array([b1, b2, b3], dtype=float)
    num_grad_reri = np.zeros(3, dtype=float)
    num_grad_ap = np.zeros(3, dtype=float)
    for j in range(3):
        e_j = np.zeros(3, dtype=float)
        e_j[j] = eps
        num_grad_reri[j] = (_reri_fn(b_vec + e_j) - _reri_fn(b_vec - e_j)) / (2.0 * eps)
        num_grad_ap[j] = (_ap_fn(b_vec + e_j) - _ap_fn(b_vec - e_j)) / (2.0 * eps)

    assert np.allclose(grad_reri, num_grad_reri, rtol=1e-6, atol=1e-8), "RERI gradient mismatch"
    assert np.allclose(grad_ap, num_grad_ap, rtol=1e-6, atol=1e-8), "AP gradient mismatch"

    # B = 2,000 Nonparametric Bootstrap 95% CIs (resampling rows of complete-case cohort)
    _, X_df = patsy_design_from_result(res, df_cc, formula)
    X_mat = X_df.to_numpy(dtype=float)
    y_vec = df_cc["ODD_CP"].to_numpy(dtype=float)
    n = len(y_vec)
    rng = np.random.default_rng(seed)

    boot_reri: list[float] = []
    boot_ap: list[float] = []
    attempts = 0
    while len(boot_reri) < n_boot and attempts < n_boot * 3:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yb = y_vec[idx]
        Xb = X_mat[idx]
        if yb.sum() < 20:
            continue
        try:
            beta_b, _, _, conv = fit_logit_matrix(yb, Xb)
            if not conv or not np.all(np.isfinite(beta_b)):
                continue
            bb1, bb2, bb3 = T @ beta_b[sub_idx]
            if max(abs(bb1), abs(bb2), abs(bb1 + bb2 + bb3)) > 15.0:
                continue
            bo10 = math.exp(bb1)
            bo01 = math.exp(bb2)
            bo11 = math.exp(bb1 + bb2 + bb3)
            br = bo11 - bo10 - bo01 + 1.0
            ba = br / bo11
            boot_reri.append(br)
            boot_ap.append(ba)
        except Exception:
            continue

    reri_boot_lo, reri_boot_hi = np.percentile(boot_reri, [2.5, 97.5])
    ap_boot_lo, ap_boot_hi = np.percentile(boot_ap, [2.5, 97.5])

    zcrit = 1.959963984540054
    return {
        "or10": float(or10),
        "or01": float(or01),
        "or11": float(or11),
        "reri": float(reri),
        "reri_se_delta": se_reri,
        "reri_ci_low_delta": float(reri - zcrit * se_reri),
        "reri_ci_high_delta": float(reri + zcrit * se_reri),
        "reri_p_delta": p_reri,
        "reri_ci_low_boot": float(reri_boot_lo),
        "reri_ci_high_boot": float(reri_boot_hi),
        "ap": float(ap),
        "ap_se_delta": se_ap,
        "ap_ci_low_delta": float(ap - zcrit * se_ap),
        "ap_ci_high_delta": float(ap + zcrit * se_ap),
        "ap_p_delta": p_ap,
        "ap_ci_low_boot": float(ap_boot_lo),
        "ap_ci_high_boot": float(ap_boot_hi),
        "n_boot": len(boot_reri),
    }


def patsy_design_from_result(res: Any, df: pd.DataFrame, formula: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Build exact design DataFrame matching a patsy formula result."""
    import patsy
    design_info = res.model.data.orig_exog.design_info
    X_dmat = patsy.build_design_matrices([design_info], df, return_type="dataframe")[0]
    y_vec = df[res.model.endog_names].to_numpy(dtype=float)
    return y_vec, X_dmat


# ---------------------------------------------------------------------------
# 3. G-Computation Standardized Marginal Predicted Probabilities + Logit Delta CI
# ---------------------------------------------------------------------------

def gcomp_marginal_prob_logit_delta(
    res: Any,
    df_cc: pd.DataFrame,
    assignments: dict[str, Any],
) -> dict[str, float]:
    """Compute G-computation population-standardized marginal predicted probability (%)
    and Logit-link Delta-method 95% CI strictly inside (0%, 100%), verifying the analytical
    Jacobian against a central finite-difference numerical Jacobian (`rtol < 1e-5`).
    """
    import patsy

    df_cf = df_cc.copy()
    for col, val in assignments.items():
        df_cf[col] = val

    design_info = res.model.data.orig_exog.design_info
    X_cf = patsy.build_design_matrices([design_info], df_cf, return_type="dataframe")[0].to_numpy(dtype=float)

    beta = res.params.to_numpy(dtype=float)
    V_beta = res.cov_params().to_numpy(dtype=float)

    eta = X_cf @ beta
    p_i = expit(eta)
    p_bar = float(np.mean(p_i))

    # Analytical Jacobian of p_bar wrt beta: (1/N) sum_i p_i (1 - p_i) x_i
    w_i = p_i * (1.0 - p_i)
    grad_p_analytic = np.mean(w_i[:, None] * X_cf, axis=0)

    # Central finite-difference numerical Jacobian verification
    eps = 1e-6
    grad_p_numeric = np.zeros_like(beta)
    for j in range(len(beta)):
        e_j = np.zeros_like(beta)
        e_j[j] = eps
        p_plus = float(np.mean(expit(X_cf @ (beta + e_j))))
        p_minus = float(np.mean(expit(X_cf @ (beta - e_j))))
        grad_p_numeric[j] = (p_plus - p_minus) / (2.0 * eps)

    # Assert strict relative tolerance < 1e-5 against numerical finite-difference Jacobian
    assert np.allclose(grad_p_analytic, grad_p_numeric, rtol=1e-5, atol=1e-9), (
        f"G-comp Jacobian mismatch: analytic={grad_p_analytic}, numeric={grad_p_numeric}"
    )
    nonzero_mask = np.abs(grad_p_numeric) > 1e-10
    if np.any(nonzero_mask):
        max_rtol = float(
            np.max(
                np.abs(grad_p_analytic[nonzero_mask] - grad_p_numeric[nonzero_mask])
                / np.abs(grad_p_numeric[nonzero_mask])
            )
        )
    else:
        max_rtol = 0.0
    assert max_rtol < 1e-5, f"G-comp max relative Jacobian error {max_rtol} >= 1e-5"

    # Logit-link transformation: lambda_hat = logit(p_bar)
    # grad_lambda = grad_p / (p_bar * (1 - p_bar))
    lam_hat = float(logit(p_bar))
    denom = p_bar * (1.0 - p_bar)
    grad_lam = grad_p_analytic / denom
    var_lam = float(grad_lam @ V_beta @ grad_lam)
    se_lam = math.sqrt(max(0.0, var_lam))
    se_p = math.sqrt(max(0.0, float(grad_p_analytic @ V_beta @ grad_p_analytic)))

    zcrit = 1.959963984540054
    ci_low_prob = float(expit(lam_hat - zcrit * se_lam))
    ci_high_prob = float(expit(lam_hat + zcrit * se_lam))

    assert 0.0 < ci_low_prob < p_bar < ci_high_prob < 1.0, (
        f"Invalid probability bounds: {ci_low_prob}, {p_bar}, {ci_high_prob}"
    )

    return {
        "pred_prob": p_bar,
        "pred_prob_pct": 100.0 * p_bar,
        "se_prob_pct": 100.0 * se_p,
        "logit_est": lam_hat,
        "logit_se": se_lam,
        "ci_low_prob": ci_low_prob,
        "ci_high_prob": ci_high_prob,
        "ci_low_pct": 100.0 * ci_low_prob,
        "ci_high_pct": 100.0 * ci_high_prob,
        "jacobian_max_rtol": max_rtol,
    }


# ---------------------------------------------------------------------------
# 4. Complex Survey-Weighted Domain Logistic Regression (Ultimate-Cluster Taylor)
# ---------------------------------------------------------------------------

def fit_survey_domain_logistic(
    df_full: pd.DataFrame,
    domain_mask: pd.Series,
    formula_rhs: str,
    outcome_col: str = "ODD_CP",
    weight_col: str = "wt_s",
    strata_col: str = "strata",
    psu_col: str = "cluster",
) -> dict[str, Any]:
    """Fit complex survey-weighted logistic regression on full `N = 3,382` design using
    exact ultimate-cluster Taylor-linearization subpopulation/domain estimation:
      V_design = H^{-1} S_cluster H^{-1}
    where pseudo-Likelihood Hessian H = X_dom' W_dom X_dom is inverted via `sm.GLM(..., freq_weights=wt_s)`
    and score residuals u_i = I(i in domain) * wt_s_i * (y_i - mu_hat_i) * x_i are aggregated over
    ALL 1,090 survey clusters across ALL 43 strata of the full `N = 3,382` design (`df_design = 1090 - 43 = 1047`).
    Uses design-df t-distribution 95% CIs and two-sided t-test p-values.
    """
    import patsy

    dom_bool = domain_mask.to_numpy(dtype=bool)
    df_dom = df_full.loc[dom_bool].copy().reset_index(drop=True)

    X_dom_df = patsy.dmatrix(formula_rhs, df_dom, return_type="dataframe")
    col_names = list(X_dom_df.columns)
    X_dom = X_dom_df.to_numpy(dtype=float)
    y_dom = df_dom[outcome_col].to_numpy(dtype=float)
    w_dom = df_dom[weight_col].to_numpy(dtype=float)

    glm_res = sm.GLM(
        endog=y_dom,
        exog=X_dom,
        family=sm.families.Binomial(),
        freq_weights=w_dom,
    ).fit()

    beta_hat = np.asarray(glm_res.params, dtype=float)
    H_inv = np.asarray(glm_res.cov_params(), dtype=float)  # scale=1.0 for Binomial

    # Embed domain score vectors into full N=3,382 cohort (0 outside domain)
    p_dim = X_dom.shape[1]
    scores_full = np.zeros((len(df_full), p_dim), dtype=float)
    scores_full[dom_bool, :] = (w_dom * np.asarray(glm_res.resid_response, dtype=float))[:, None] * X_dom

    # Ultimate-cluster variance across all strata & survey clusters in full N=3,382 survey design
    S_cluster = np.zeros((p_dim, p_dim), dtype=float)
    n_strata_total = 0
    n_cluster_total = 0
    for _, g_stratum in df_full.groupby(strata_col, sort=True):
        n_strata_total += 1
        idx_h = g_stratum.index.to_numpy()
        clu_h = g_stratum[psu_col].to_numpy()
        uniq_clusters = np.unique(clu_h)
        n_h = len(uniq_clusters)
        n_cluster_total += n_h
        if n_h <= 1:
            raise ValueError("Singleton survey-cluster stratum encountered in full design.")
        u_hc = np.vstack([scores_full[idx_h[clu_h == c], :].sum(axis=0) for c in uniq_clusters])
        u_bar = u_hc.mean(axis=0)
        diff = u_hc - u_bar
        S_cluster += (n_h / (n_h - 1.0)) * (diff.T @ diff)

    V_design = H_inv @ S_cluster @ H_inv
    se_design = np.sqrt(np.diag(V_design))
    design_df = int(n_cluster_total - n_strata_total)
    t_crit = float(stats.t.ppf(0.975, df=design_df))

    terms_out: dict[str, dict[str, float]] = {}
    for j, cname in enumerate(col_names):
        b = float(beta_hat[j])
        se = float(se_design[j])
        t_stat = b / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=design_df))
        lo = b - t_crit * se
        hi = b + t_crit * se
        terms_out[cname] = {
            "beta": b,
            "se": se,
            "t": t_stat,
            "p": p_val,
            "or": float(math.exp(b)),
            "or_ci_low": float(math.exp(lo)),
            "or_ci_high": float(math.exp(hi)),
        }

    # Also compute cc-only survey-cluster score matrix to cross-verify against samplics SurveyGLM
    S_cluster_cc = np.zeros((p_dim, p_dim), dtype=float)
    scores_dom = (w_dom * np.asarray(glm_res.resid_response, dtype=float))[:, None] * X_dom
    for _, g_stratum in df_dom.groupby(strata_col, sort=True):
        idx_h = g_stratum.index.to_numpy()
        clu_h = g_stratum[psu_col].to_numpy()
        uniq_clusters = np.unique(clu_h)
        n_h = len(uniq_clusters)
        u_hc = np.vstack([scores_dom[idx_h[clu_h == c], :].sum(axis=0) for c in uniq_clusters])
        u_bar = u_hc.mean(axis=0)
        diff = u_hc - u_bar
        S_cluster_cc += (n_h / (n_h - 1.0)) * (diff.T @ diff)
    V_cc_only = H_inv @ S_cluster_cc @ H_inv
    se_cc_only = np.sqrt(np.diag(V_cc_only))

    return {
        "n_full_design": int(len(df_full)),
        "n_domain": int(dom_bool.sum()),
        "n_domain_events": int(y_dom.sum()),
        "sum_weights_domain": float(w_dom.sum()),
        "n_strata": n_strata_total,
        "n_survey_clusters": n_cluster_total,
        "design_df": design_df,
        "t_crit_95": t_crit,
        "col_names": col_names,
        "beta": beta_hat,
        "se_domain": se_design,
        "se_cc_subset": se_cc_only,
        "cov_domain": V_design,
        "terms": terms_out,
    }


def verify_against_samplics_on_cc(df_cc: pd.DataFrame, survey_m1_noinc: dict[str, Any]) -> dict[str, Any]:
    """Cross-verify Taylor-linearization point estimates and standard errors on `cc` against `samplics.SurveyGLM`."""
    try:
        from samplics.regression import SurveyGLM
        from samplics.utils.types import ModelType
    except ImportError:
        return {"verified": False, "note": "samplics optional cross-check package not installed; Taylor linearization completed directly."}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        cols = ["age", "sex_female", "parent_edu_college", "psu_z", "edu_scr_3h", "sch_vic"]
        sglm = SurveyGLM(model=ModelType.LOGISTIC)
        sglm.estimate(
            y=df_cc["ODD_CP"].to_numpy(),
            x=df_cc[cols].to_numpy(),
            x_labels=cols,
            samp_weight=df_cc["wt_s"].to_numpy(),
            stratum=df_cc["strata"].to_numpy(),
            psu=df_cc["cluster"].to_numpy(),
            add_intercept=True,
        )

    samplics_beta = np.asarray(sglm.beta["point_est"], dtype=float)
    samplics_se = np.asarray(sglm.beta["stderror"], dtype=float)

    max_beta_diff = float(np.max(np.abs(survey_m1_noinc["beta"] - samplics_beta)))
    max_se_cc_diff = float(np.max(np.abs(survey_m1_noinc["se_cc_subset"] - samplics_se)))
    max_se_domain_vs_cc_diff = float(np.max(np.abs(survey_m1_noinc["se_domain"] - samplics_se)))

    assert max_beta_diff < 1e-10, f"Survey beta mismatch vs samplics: {max_beta_diff}"
    assert max_se_cc_diff < 1e-10, f"Survey cc SE mismatch vs samplics: {max_se_cc_diff}"
    assert max_se_domain_vs_cc_diff < 1e-3, f"Unexpected large domain vs cc SE diff: {max_se_domain_vs_cc_diff}"

    return {
        "verified": True,
        "max_abs_beta_diff_vs_samplics": max_beta_diff,
        "max_abs_se_cc_diff_vs_samplics": max_se_cc_diff,
        "max_abs_se_full3382_domain_vs_cc1088psu": max_se_domain_vs_cc_diff,
    }


# ---------------------------------------------------------------------------
# Markdown Helper
# ---------------------------------------------------------------------------

def df_to_markdown(title: str, df_tbl: pd.DataFrame, notes: list[str]) -> str:
    cols = list(df_tbl.columns)
    lines = [
        f"# {title}",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join([":---"] + [":---:"] * (len(cols) - 1)) + " |",
    ]
    for _, row in df_tbl.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    lines.append("")
    for n in notes:
        lines.append(n)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 10:1 EPV hierarchical logistic regression, RERI/AP, E-values, G-computation curves, and complex survey-weighted sensitivity analyses.")
    p.add_argument("--input-parquet", type=Path, default=None, help="Path to analytic parquet produced by 01_prepare_dataset.py.")
    p.add_argument("--codebook-json", type=Path, default=None, help="Path to codebook_15vars.json produced by 01_prepare_dataset.py.")
    p.add_argument("--output-dir", type=Path, default=OUT_ROOT, help="Output root directory (git-ignored; defaults to ./outputs or ODD_OUTPUT_DIR).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    _configure_output_paths(args.output_dir.resolve(), args.input_parquet, args.codebook_json)
    if not IN_PARQUET.is_file():
        raise SystemExit(f"ERROR: Analytic dataset not found at {IN_PARQUET}. Run 01_prepare_dataset.py first (or scripts/verify_synthetic_demo.py for synthetic verification).")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & codebook and lock complete-case cohort N=3,355
    df = pd.read_parquet(IN_PARQUET)
    codebook = json.loads(IN_CODEBOOK.read_text(encoding="utf-8"))

    assert len(df) == 3382
    assert codebook["outcome_variable"] == "ODD_CP"

    cc = df.loc[df["parent_edu_college"].notna()].copy().reset_index(drop=True)
    n_cc = len(cc)
    n_events = int(cc["ODD_CP"].sum())
    n_non_events = int((cc["ODD_CP"] == 0).sum())

    assert n_cc == 3355, f"Expected N_cc=3355, got {n_cc}"
    assert n_events == 177, f"Expected 177 ODD_CP events in cc, got {n_events}"
    assert n_non_events == 3178, f"Expected 3178 Non-ODD in cc, got {n_non_events}"

    cc["parent_edu_college"] = cc["parent_edu_college"].astype(int)

    # Verify psu_z standardization on cc
    psu_z_mean_cc = float(cc["psu_z"].mean())
    psu_z_sd_cc = float(cc["psu_z"].std(ddof=1))
    assert abs(psu_z_mean_cc) < 1e-12, f"psu_z mean on cc not ~0: {psu_z_mean_cc}"
    assert abs(psu_z_sd_cc - 1.0) < 1e-12, f"psu_z SD on cc not ~1: {psu_z_sd_cc}"

    # 2. Write confounder_dag.json
    build_confounder_dag()

    # 3. Fit Model 0 (Univariable ORs on exact N = 3,355)
    univar_predictors = [
        "age",
        "sex_female",
        "income_100m",
        "income_ge500",
        "parent_edu_college",
        "psu_z",
        "edu_scr_3h",
        "sch_vic",
        "acad_decline",
    ]
    univar_results: dict[str, dict[str, float]] = {}
    for var in univar_predictors:
        res_u = smf.logit(f"ODD_CP ~ {var}", data=cc).fit(disp=False)
        univar_results[var] = extract_term_stats(res_u)[var]

    # 4. Fit Hierarchical Primary Models on exact N = 3,355
    formulas: dict[str, str] = {
        "Model_1": "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
        "Model_1_noinc": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
        "Model_1_plus": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline",
        "Model_2A": (
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic "
            "+ edu_scr_3h:parent_edu_college"
        ),
        "Model_2B": (
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
            "+ edu_scr_3h:acad_decline"
        ),
        "Model_2C": (
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic "
            "+ edu_scr_3h:sch_vic"
        ),
        "Model_2D": (
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        "Model_2D_with_income": (
            "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        # 4-Level Educational Screen Time Models & Nested LRT Bases
        "Model_4L_base_noinc": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + C(edu_scr_4lvl) + sch_vic",
        "Model_4L_base_plus": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + C(edu_scr_4lvl) + sch_vic + acad_decline",
        "Model_4L_A": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + C(edu_scr_4lvl) * parent_edu_college + sch_vic",
        "Model_4L_B": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + C(edu_scr_4lvl) * acad_decline + sch_vic",
        "Model_4L_C": "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + C(edu_scr_4lvl) * sch_vic",
    }

    fitted: dict[str, Any] = {}
    for mname, fml in formulas.items():
        res = smf.logit(fml, data=cc).fit(disp=False)
        # Also verify exact agreement with sm.GLM(..., family=Binomial())
        glm_chk = smf.glm(fml, data=cc, family=sm.families.Binomial()).fit()
        assert np.allclose(res.params.to_numpy(), glm_chk.params.to_numpy(), rtol=1e-7, atol=1e-8), (
            f"Logit vs GLM Binomial mismatch in {mname}"
        )
        fitted[mname] = res

    # Verifypsu_z vs psu_z_full3382 equivalence (< 0.005) in Model 1 and Model 2D
    res_m1_fullz = smf.logit(
        "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + psu_z_full3382 + edu_scr_3h + sch_vic",
        data=cc,
    ).fit(disp=False)
    res_m2d_fullz = smf.logit(
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z_full3382 + edu_scr_3h + sch_vic + acad_decline "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic",
        data=cc,
    ).fit(disp=False)

    delta_aor_m1 = abs(float(math.exp(fitted["Model_1"].params["psu_z"]) - math.exp(res_m1_fullz.params["psu_z_full3382"])))
    delta_aor_m2d = abs(float(math.exp(fitted["Model_2D"].params["psu_z"]) - math.exp(res_m2d_fullz.params["psu_z_full3382"])))
    assert delta_aor_m1 < 0.005, f"|ΔaOR(psu_z)| in Model 1 = {delta_aor_m1} >= 0.005"
    assert delta_aor_m2d < 0.005, f"|ΔaOR(psu_z)| in Model 2D = {delta_aor_m2d} >= 0.005"

    # Programmatically verify household income non-significance (income_100m p >= 0.05 and income_ge500 p >= 0.05)
    res_m1_inc_ge500 = smf.logit(
        "ODD_CP ~ age + sex_female + income_ge500 + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
        data=cc,
    ).fit(disp=False)
    p_inc_100m = float(fitted["Model_1"].pvalues["income_100m"])
    p_inc_ge500 = float(res_m1_inc_ge500.pvalues["income_ge500"])
    assert p_inc_100m >= 0.05, f"Expected income_100m p >= 0.05 in Model 1, got {p_inc_100m}"
    assert p_inc_ge500 >= 0.05, f"Expected income_ge500 p >= 0.05 in Model 1_ge500, got {p_inc_ge500}"

    # VanderWeele E-values in Model 1 (and Model 1_noinc / Model 2D for psu_z)
    m1_terms = extract_term_stats(fitted["Model_1"])
    evalue_psu_m1 = compute_evalue_rr(
        m1_terms["psu_z"]["or"],
        m1_terms["psu_z"]["or_ci_low"],
        m1_terms["psu_z"]["or_ci_high"],
    )
    evalue_eduscr_m1 = compute_evalue_rr(
        m1_terms["edu_scr_3h"]["or"],
        m1_terms["edu_scr_3h"]["or_ci_low"],
        m1_terms["edu_scr_3h"]["or_ci_high"],
    )

    # Box-Tidwell log-linearity check for continuous predictors (`age`, `psu_total` > 0)
    cc_bt = cc.copy()
    cc_bt["age_ln_age"] = cc_bt["age"].astype(float) * np.log(cc_bt["age"].astype(float))
    cc_bt["psu_ln_psu"] = cc_bt["psu_total"].astype(float) * np.log(cc_bt["psu_total"].astype(float))
    res_bt = smf.logit(
        "ODD_CP ~ age + age_ln_age + sex_female + income_100m + parent_edu_college "
        "+ psu_total + psu_ln_psu + edu_scr_3h + sch_vic",
        data=cc_bt,
    ).fit(disp=False)
    box_tidwell = {
        "age_ln_age_beta": float(res_bt.params["age_ln_age"]),
        "age_ln_age_p": float(res_bt.pvalues["age_ln_age"]),
        "psu_total_ln_psu_total_beta": float(res_bt.params["psu_ln_psu"]),
        "psu_total_ln_psu_total_p": float(res_bt.pvalues["psu_ln_psu"]),
        "linearity_satisfied_at_alpha_0_05": bool(
            float(res_bt.pvalues["age_ln_age"]) >= 0.05 and float(res_bt.pvalues["psu_ln_psu"]) >= 0.05
        ),
    }

    # Nested LRT definitions
    lrt_pairs: dict[str, tuple[str, int]] = {
        "Model_1_noinc": ("Model_1", 1),  # 1-df LRT for removing income_100m (full vs reduced)
        "Model_1_plus": ("Model_1_noinc", 1),
        "Model_2A": ("Model_1_noinc", 1),
        "Model_2B": ("Model_1_plus", 1),
        "Model_2C": ("Model_1_noinc", 1),
        "Model_2D": ("Model_1_plus", 3),
        "Model_2D_with_income": ("Model_2D", 1),
        "Model_4L_A": ("Model_4L_base_noinc", 3),
        "Model_4L_B": ("Model_4L_base_plus", 3),
        "Model_4L_C": ("Model_4L_base_noinc", 3),
    }

    # Compute comprehensive diagnostics + Harrell B=500 optimism bootstrap for each model
    main_vif_m1 = compute_max_vif(
        cc[["age", "sex_female", "income_100m", "parent_edu_college", "psu_z", "edu_scr_3h", "sch_vic"]]
    )
    main_vif_m1_plus = compute_max_vif(
        cc[["age", "sex_female", "parent_edu_college", "psu_z", "edu_scr_3h", "sch_vic", "acad_decline"]]
    )

    model_diagnostics: dict[str, Any] = {}
    for idx_m, (mname, res) in enumerate(fitted.items()):
        y_vec, X_df = patsy_design_from_result(res, cc, formulas[mname])
        X_mat = X_df.to_numpy(dtype=float)
        k_params = int(res.df_model)
        epv = float(n_events / k_params)

        # Harrell B=500 optimism correction
        opt_info = harrell_optimism_bootstrap(
            y=y_vec,
            X=X_mat,
            apparent_beta=res.params.to_numpy(dtype=float),
            n_boot=500,
            seed=42 + idx_m,
        )

        design_vif = compute_max_vif(X_df)
        main_cols_in_x = [c for c in X_df.columns if c != "Intercept" and ":" not in c]
        main_only_vif = compute_max_vif(X_df[main_cols_in_x])

        lrt_info: dict[str, Any] | None = None
        if mname in lrt_pairs:
            ref_name, expected_df = lrt_pairs[mname]
            ref_res = fitted[ref_name]
            if mname == "Model_1_noinc":
                # Model_1 (full) vs Model_1_noinc (reduced)
                chi2_lrt = float(2.0 * (fitted["Model_1"].llf - res.llf))
                df_lrt = int(fitted["Model_1"].df_model - res.df_model)
                comp_label = "Model_1 vs Model_1_noinc (income_100m removal)"
            else:
                chi2_lrt = float(2.0 * (res.llf - ref_res.llf))
                df_lrt = int(res.df_model - ref_res.df_model)
                comp_label = f"{mname} vs {ref_name}"
            assert df_lrt == expected_df, f"Unexpected LRT df for {mname}: {df_lrt} != {expected_df}"
            p_lrt = float(stats.chi2.sf(max(0.0, chi2_lrt), df=df_lrt))
            lrt_info = {
                "comparison": comp_label,
                "reference_model": ref_name,
                "df": df_lrt,
                "chi2": chi2_lrt,
                "p_value": p_lrt,
            }

        model_diagnostics[mname] = {
            "formula": formulas[mname],
            "nobs": int(res.nobs),
            "n_events": n_events,
            "k": k_params,
            "EPV": round(epv, 4),
            "epv_ge_10": bool(epv >= 10.0),
            "llf": float(res.llf),
            "llnull": float(res.llnull),
            "AIC": float(res.aic),
            "BIC": float(res.bic),
            "Nagelkerke_R2": compute_nagelkerke_r2(float(res.llf), float(res.llnull), int(res.nobs)),
            "C_statistic_apparent": opt_info["apparent_c_statistic"],
            "C_statistic_optimism_corrected_B500": opt_info["optimism_corrected_c_statistic"],
            "calibration_slope_apparent": 1.0,
            "calibration_slope_optimism_corrected_B500": opt_info["optimism_corrected_calibration_slope"],
            "main_effect_max_VIF": main_only_vif["max_vif"],
            "design_max_VIF": design_vif["max_vif"],
            "lrt": lrt_info,
            "terms": extract_term_stats(res),
        }

    # Assert strict 10:1 EPV rule across all primary models (Model 1 .. Model 2D and 4L_A..4L_C)
    for primary_m in [
        "Model_1",
        "Model_1_noinc",
        "Model_1_plus",
        "Model_2A",
        "Model_2B",
        "Model_2C",
        "Model_2D",
        "Model_4L_A",
        "Model_4L_B",
        "Model_4L_C",
    ]:
        assert model_diagnostics[primary_m]["nobs"] == 3355
        assert model_diagnostics[primary_m]["n_events"] == 177
        assert model_diagnostics[primary_m]["EPV"] >= 10.0, (
            f"EPV < 10 in {primary_m}: {model_diagnostics[primary_m]['EPV']}"
        )

    # -----------------------------------------------------------------------
    # 5. Build Table 3 (Model 0 Univariable, Model 1, Model 1_noinc, Model 1+, Model 2A-2D)
    # -----------------------------------------------------------------------
    t3_terms_spec = [
        ("age", "Age (per 1-year increase)"),
        ("sex_female", "Female sex (vs. male)"),
        ("income_100m", "Monthly household income (per 1,000,000 KRW)^a"),
        ("parent_edu_college", "Parental college or higher education (vs. ≤high school)"),
        ("psu_z", "Problematic smartphone use, PSU (per 1-SD [+10.66 SAS-SV points])"),
        ("edu_scr_3h", "Educational screen time ≥3 h/day (vs. <3 h/day)"),
        ("sch_vic", "Offline school violence victimization (vs. none)"),
        ("acad_decline", "Recent academic performance decline (vs. none)^b"),
        ("edu_scr_3h:parent_edu_college", "Educational screen time ≥3 h/day × Parental college+"),
        ("edu_scr_3h:acad_decline", "Educational screen time ≥3 h/day × Academic decline"),
        ("edu_scr_3h:sch_vic", "Educational screen time ≥3 h/day × School violence victimization"),
    ]

    t3_models = [
        ("Model_1", "Model 1 (k=7, EPV=25.3)"),
        ("Model_1_noinc", "Model 1_noinc (k=6, EPV=29.5)"),
        ("Model_1_plus", "Model 1+ (k=7, EPV=25.3)"),
        ("Model_2A", "Model 2A (k=7, EPV=25.3)"),
        ("Model_2B", "Model 2B (k=8, EPV=22.1)"),
        ("Model_2C", "Model 2C (k=7, EPV=25.3)"),
        ("Model_2D", "Model 2D Joint (k=10, EPV=17.7)"),
    ]

    t3_rows: list[dict[str, str]] = []
    for t_key, t_label in t3_terms_spec:
        row: dict[str, str] = {"Term_Code": t_key, "Predictor / Interaction Term": t_label}
        if t_key in univar_results:
            u = univar_results[t_key]
            row["Univariable OR (95% CI), p"] = format_or_ci_p(
                u["or"], u["or_ci_low"], u["or_ci_high"], u["p"]
            )
        else:
            row["Univariable OR (95% CI), p"] = "—"

        for m_code, m_col in t3_models:
            terms_m = model_diagnostics[m_code]["terms"]
            if t_key in terms_m:
                tm = terms_m[t_key]
                row[m_col] = format_or_ci_p(tm["or"], tm["or_ci_low"], tm["or_ci_high"], tm["p"])
            else:
                row[m_col] = "—"
        t3_rows.append(row)

    # Append model summary & nested LRT rows to Table 3
    diag_rows_spec = [
        ("nobs", "Analytic sample size, N (ODD events)", lambda d: f"{d['nobs']:,} ({d['n_events']})"),
        ("k_epv", "Estimated parameters k (EPV)", lambda d: f"{d['k']} ({d['EPV']:.2f})"),
        (
            "c_stat",
            "C-statistic: apparent / optimism-corrected (B=500)",
            lambda d: f"{d['C_statistic_apparent']:.3f} / {d['C_statistic_optimism_corrected_B500']:.3f}",
        ),
        ("nagelkerke", "Nagelkerke pseudo-R²", lambda d: f"{d['Nagelkerke_R2']:.3f}"),
        ("aic", "Akaike Information Criterion (AIC)", lambda d: f"{d['AIC']:.1f}"),
        (
            "nested_lrt",
            "Nested likelihood-ratio test (χ², df, p)^c",
            lambda d: (
                "— (baseline)"
                if d["lrt"] is None
                else f"χ²={d['lrt']['chi2']:.2f} (df={d['lrt']['df']}), {format_p_eq(d['lrt']['p_value'])}"
            ),
        ),
    ]
    for d_code, d_label, fn in diag_rows_spec:
        drow: dict[str, str] = {
            "Term_Code": d_code,
            "Predictor / Interaction Term": d_label,
            "Univariable OR (95% CI), p": "—",
        }
        for m_code, m_col in t3_models:
            drow[m_col] = fn(model_diagnostics[m_code])
        t3_rows.append(drow)

    t3_df = pd.DataFrame(t3_rows)
    t3_df.to_csv(OUT_T3_CSV, index=False)

    t3_md = df_to_markdown(
        "Table 3. Univariable and Hierarchical Multivariable Logistic Regression Models (10:1 EPV Principle) for Adolescent ODD in the Complete-Case Cohort (N = 3,355; ODD Events = 177)",
        t3_df.drop(columns=["Term_Code"]),
        [
            (
                "Notes: Values are odds ratios (ORs) or adjusted odds ratios (aORs) with 95% Wald confidence intervals "
                "and two-sided p-values fitted on the identical complete-case analytic sample (`N = 3,355`; "
                "`ODD_CP = 177 [100% of all ODD cases preserved]`; `Non-ODD = 3,178`). EPV = events per variable (`177 / k`)."
            ),
            (
                f"^a In `Model 1`, monthly household income was statistically non-significant (`income_100m` "
                f"aOR = {m1_terms['income_100m']['or']:.2f}, 95% CI {m1_terms['income_100m']['or_ci_low']:.2f}–"
                f"{m1_terms['income_100m']['or_ci_high']:.2f}, p = {p_inc_100m:.3f}; binary `income_ge500` p = {p_inc_ge500:.3f}) "
                "and was evaluated under the 10:1 EPV parsimony criterion prior to interaction testing. "
                f"VanderWeele E-values in `Model 1` were `{evalue_psu_m1['e_value_point']:.2f}` "
                f"(lower 95% CI limit `{evalue_psu_m1['e_value_ci_limit']:.2f}`) for `psu_z` and "
                f"`{evalue_eduscr_m1['e_value_point']:.2f}` (lower 95% CI limit `{evalue_eduscr_m1['e_value_ci_limit']:.2f}`) "
                "for `edu_scr_3h`."
            ),
            (
                "^b `Model 1+` adds the main effect of recent academic performance decline (`acad_decline`) to `Model 1_noinc` "
                "so that `Model 2B` and `Model 2D` strictly satisfy the marginality/hierarchy principle."
            ),
            (
                "^c Exact nested likelihood-ratio tests (LRTs): `Model 1_noinc` vs. `Model 1` (`df = 1`, testing income removal); "
                "`Model 1+` vs. `Model 1_noinc` (`df = 1`); `Model 2A` and `Model 2C` vs. `Model 1_noinc` (`df = 1`); "
                "`Model 2B` vs. `Model 1+` (`df = 1`); and joint `Model 2D` vs. `Model 1+` (`df = 3`)."
            ),
        ],
    )
    OUT_T3_MD.write_text(t3_md, encoding="utf-8")

    # -----------------------------------------------------------------------
    # 6. Build Table 4 (Stratum-Specific aORs + Multiplicative ROR + Additive RERI & AP)
    # -----------------------------------------------------------------------
    moderators_spec = [
        {
            "mod_col": "parent_edu_college",
            "mod_label": "Parental highest education",
            "lvl0_label": "≤High school (0)",
            "lvl1_label": "College or higher (1)",
            "indiv_model": "Model_2A",
            "indiv_formula": formulas["Model_2A"],
            "int_term": "edu_scr_3h:parent_edu_college",
            "is_preventive_crossover": True,
        },
        {
            "mod_col": "acad_decline",
            "mod_label": "Recent academic performance decline",
            "lvl0_label": "No decline (0)",
            "lvl1_label": "Academic decline (1)",
            "indiv_model": "Model_2B",
            "indiv_formula": formulas["Model_2B"],
            "int_term": "edu_scr_3h:acad_decline",
            "is_preventive_crossover": False,
        },
        {
            "mod_col": "sch_vic",
            "mod_label": "Offline school violence victimization",
            "lvl0_label": "No victimization (0)",
            "lvl1_label": "Victimized (1)",
            "indiv_model": "Model_2C",
            "indiv_formula": formulas["Model_2C"],
            "int_term": "edu_scr_3h:sch_vic",
            "is_preventive_crossover": False,
        },
    ]

    t4_rows: list[dict[str, Any]] = []
    additive_diagnostics: dict[str, Any] = {}

    for mspec in moderators_spec:
        mcol = mspec["mod_col"]
        indiv_name = mspec["indiv_model"]
        res_ind = fitted[indiv_name]
        res_jnt = fitted["Model_2D"]
        iterm = mspec["int_term"]

        # Stratum-specific aOR of edu_scr_3h at moderator=0 and moderator=1 (individual model)
        s0_ind = compute_stratum_specific_contrast(res_ind, "edu_scr_3h", iterm, mod_level=0)
        s1_ind = compute_stratum_specific_contrast(res_ind, "edu_scr_3h", iterm, mod_level=1)

        # Stratum-specific aOR from joint Model 2D (evaluated holding other two moderators at reference 0;
        # Wait: in Model 2D, edu_scr_3h interacts with all 3 moderators! To give population-relevant
        # joint-model stratum-specific aOR of edu_scr_3h at moderator m in {0, 1}, holding the OTHER
        # two moderators at their sample means vs at 0? Wait: let's check what linear contrast in 2D means!
        # In Model 2D: log OR(edu_scr_3h=1 vs 0 | P, A, S) = b_edu + b_edu:P * P + b_edu:A * A + b_edu:S * S.
        # If we evaluate at the empirical sample marginal means of the OTHER two moderators in cc,
        # then at m=0 vs m=1 the ratio of ORs is STILL identically exp(b_edu:M), AND the stratum-specific
        # aOR reflects the average adolescent in cc rather than fixing parent_edu_college=0 (<=HS)!
        # Let's check BOTH and verify with res.t_test()!)
        other_mods = [
            c for c in ["parent_edu_college", "acad_decline", "sch_vic"] if c != mcol
        ]
        names_2d = list(res_jnt.params.index)
        c0_2d = np.zeros(len(names_2d), dtype=float)
        c0_2d[names_2d.index("edu_scr_3h")] = 1.0
        for om in other_mods:
            c0_2d[names_2d.index(f"edu_scr_3h:{om}")] = float(cc[om].mean())
        c1_2d = c0_2d.copy()
        c1_2d[names_2d.index(iterm)] = 1.0

        tt0_2d = res_jnt.t_test(c0_2d.reshape(1, -1))
        tt1_2d = res_jnt.t_test(c1_2d.reshape(1, -1))

        def _unpack_ttest(tt_obj: Any, c_vec: np.ndarray) -> dict[str, float]:
            b_v = float(c_vec @ res_jnt.params.to_numpy(dtype=float))
            se_v = float(math.sqrt(float(c_vec @ res_jnt.cov_params().to_numpy(dtype=float) @ c_vec)))
            p_v = float(2.0 * stats.norm.sf(abs(b_v / se_v)))
            assert abs(b_v - float(np.squeeze(tt_obj.effect))) < 1e-10
            assert abs(se_v - float(np.squeeze(tt_obj.sd))) < 1e-10
            assert abs(p_v - float(np.squeeze(tt_obj.pvalue))) < 1e-6
            return {
                "aor": float(math.exp(b_v)),
                "ci_low": float(math.exp(b_v - 1.959963984540054 * se_v)),
                "ci_high": float(math.exp(b_v + 1.959963984540054 * se_v)),
                "p": p_v,
            }

        s0_jnt = _unpack_ttest(tt0_2d, c0_2d)
        s1_jnt = _unpack_ttest(tt1_2d, c1_2d)

        # Multiplicative ratio of ORs
        ror_ind = model_diagnostics[indiv_name]["terms"][iterm]
        ror_jnt = model_diagnostics["Model_2D"]["terms"][iterm]
        lrt_ind = model_diagnostics[indiv_name]["lrt"]

        # Additive interaction RERI & AP (native coding)
        add_native = compute_reri_ap_delta_and_bootstrap(
            df_cc=cc,
            formula=mspec["indiv_formula"],
            res=res_ind,
            x_term="edu_scr_3h",
            m_term=mcol,
            xm_term=iterm,
            recoded_lowest_risk_m=False,
            n_boot=2000,
            seed=100 + len(t4_rows),
        )

        # Cell event/total counts for <3h vs >=3h within each moderator stratum
        def _cell_str(m_val: int) -> str:
            sub0 = cc[(cc[mcol] == m_val) & (cc["edu_scr_3h"] == 0)]
            sub1 = cc[(cc[mcol] == m_val) & (cc["edu_scr_3h"] == 1)]
            return (
                f"<3h: {int(sub0['ODD_CP'].sum())}/{len(sub0)} ({100*sub0['ODD_CP'].mean():.1f}%); "
                f"≥3h: {int(sub1['ODD_CP'].sum())}/{len(sub1)} ({100*sub1['ODD_CP'].mean():.1f}%)"
            )

        t4_rows.append(
            {
                "Model": indiv_name.replace("_", " "),
                "Effect_Modifier": mspec["mod_label"],
                "Coding_Scheme": "Native coding",
                "Stratum_0_Label": mspec["lvl0_label"],
                "Stratum_0_Events_N": _cell_str(0),
                "Stratum_0_aOR_Indiv": format_or_ci_p(
                    s0_ind["aor"], s0_ind["ci_low"], s0_ind["ci_high"], s0_ind["p"]
                ),
                "Stratum_1_Label": mspec["lvl1_label"],
                "Stratum_1_Events_N": _cell_str(1),
                "Stratum_1_aOR_Indiv": format_or_ci_p(
                    s1_ind["aor"], s1_ind["ci_low"], s1_ind["ci_high"], s1_ind["p"]
                ),
                "Stratum_0_aOR_Joint2D": format_or_ci_p(
                    s0_jnt["aor"], s0_jnt["ci_low"], s0_jnt["ci_high"], s0_jnt["p"]
                ),
                "Stratum_1_aOR_Joint2D": format_or_ci_p(
                    s1_jnt["aor"], s1_jnt["ci_low"], s1_jnt["ci_high"], s1_jnt["p"]
                ),
                "Multiplicative_ROR_Indiv": format_or_ci_p(
                    ror_ind["or"], ror_ind["or_ci_low"], ror_ind["or_ci_high"], ror_ind["p"]
                ),
                "Multiplicative_ROR_Joint2D": format_or_ci_p(
                    ror_jnt["or"], ror_jnt["or_ci_low"], ror_jnt["or_ci_high"], ror_jnt["p"]
                ),
                "LRT_P_Indiv": format_p(lrt_ind["p_value"]),
                "RERI_Delta_95CI": (
                    f"{add_native['reri']:+.2f} "
                    f"({add_native['reri_ci_low_delta']:+.2f} to {add_native['reri_ci_high_delta']:+.2f}), "
                    f"{format_p_eq(add_native['reri_p_delta'])}"
                ),
                "RERI_Boot_95CI": (
                    f"{add_native['reri']:+.2f} "
                    f"({add_native['reri_ci_low_boot']:+.2f} to {add_native['reri_ci_high_boot']:+.2f})"
                ),
                "AP_Delta_95CI": (
                    f"{add_native['ap']:+.2f} "
                    f"({add_native['ap_ci_low_delta']:+.2f} to {add_native['ap_ci_high_delta']:+.2f}), "
                    f"{format_p_eq(add_native['ap_p_delta'])}"
                ),
                "AP_Boot_95CI": (
                    f"{add_native['ap']:+.2f} "
                    f"({add_native['ap_ci_low_boot']:+.2f} to {add_native['ap_ci_high_boot']:+.2f})"
                ),
            }
        )

        additive_diagnostics[indiv_name] = {
            "moderator": mcol,
            "stratum_0_indiv": s0_ind,
            "stratum_1_indiv": s1_ind,
            "stratum_0_joint2d_marginal": s0_jnt,
            "stratum_1_joint2d_marginal": s1_jnt,
            "additive_native": add_native,
        }

        # For Model 2A (preventive parental college+ at <3h with qualitative crossover at >=3h),
        # ALSO compute Knol et al. (2011) lowest-risk referent (`College+ & <3h`) RERI & AP!
        if mspec["is_preventive_crossover"]:
            add_lowref = compute_reri_ap_delta_and_bootstrap(
                df_cc=cc,
                formula=mspec["indiv_formula"],
                res=res_ind,
                x_term="edu_scr_3h",
                m_term=mcol,
                xm_term=iterm,
                recoded_lowest_risk_m=True,
                n_boot=2000,
                seed=205,
            )
            additive_diagnostics["Model_2A"]["additive_lowest_risk_referent_college_lt3h"] = add_lowref
            t4_rows.append(
                {
                    "Model": "Model 2A (Lowest-Risk Ref)^a",
                    "Effect_Modifier": "Parental lower education (≤HS vs. College+ referent at <3h)",
                    "Coding_Scheme": "Knol et al. lowest-risk referent (College+ & <3h)",
                    "Stratum_0_Label": "College or higher (0*)",
                    "Stratum_0_Events_N": _cell_str(1),
                    "Stratum_0_aOR_Indiv": format_or_ci_p(
                        s1_ind["aor"], s1_ind["ci_low"], s1_ind["ci_high"], s1_ind["p"]
                    ),
                    "Stratum_1_Label": "≤High school (1*)",
                    "Stratum_1_Events_N": _cell_str(0),
                    "Stratum_1_aOR_Indiv": format_or_ci_p(
                        s0_ind["aor"], s0_ind["ci_low"], s0_ind["ci_high"], s0_ind["p"]
                    ),
                    "Stratum_0_aOR_Joint2D": format_or_ci_p(
                        s1_jnt["aor"], s1_jnt["ci_low"], s1_jnt["ci_high"], s1_jnt["p"]
                    ),
                    "Stratum_1_aOR_Joint2D": format_or_ci_p(
                        s0_jnt["aor"], s0_jnt["ci_low"], s0_jnt["ci_high"], s0_jnt["p"]
                    ),
                    "Multiplicative_ROR_Indiv": (
                        f"{1.0/ror_ind['or']:.2f} "
                        f"({1.0/ror_ind['or_ci_high']:.2f}–{1.0/ror_ind['or_ci_low']:.2f}), "
                        f"{format_p_eq(ror_ind['p'])}"
                    ),
                    "Multiplicative_ROR_Joint2D": (
                        f"{1.0/ror_jnt['or']:.2f} "
                        f"({1.0/ror_jnt['or_ci_high']:.2f}–{1.0/ror_jnt['or_ci_low']:.2f}), "
                        f"{format_p_eq(ror_jnt['p'])}"
                    ),
                    "LRT_P_Indiv": format_p(lrt_ind["p_value"]),
                    "RERI_Delta_95CI": (
                        f"{add_lowref['reri']:+.2f} "
                        f"({add_lowref['reri_ci_low_delta']:+.2f} to {add_lowref['reri_ci_high_delta']:+.2f}), "
                        f"{format_p_eq(add_lowref['reri_p_delta'])}"
                    ),
                    "RERI_Boot_95CI": (
                        f"{add_lowref['reri']:+.2f} "
                        f"({add_lowref['reri_ci_low_boot']:+.2f} to {add_lowref['reri_ci_high_boot']:+.2f})"
                    ),
                    "AP_Delta_95CI": (
                        f"{add_lowref['ap']:+.2f} "
                        f"({add_lowref['ap_ci_low_delta']:+.2f} to {add_lowref['ap_ci_high_delta']:+.2f}), "
                        f"{format_p_eq(add_lowref['ap_p_delta'])}"
                    ),
                    "AP_Boot_95CI": (
                        f"{add_lowref['ap']:+.2f} "
                        f"({add_lowref['ap_ci_low_boot']:+.2f} to {add_lowref['ap_ci_high_boot']:+.2f})"
                    ),
                }
            )

    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(OUT_T4_CSV, index=False)

    t4_md_cols = [
        "Model",
        "Effect_Modifier",
        "Stratum_0_Label",
        "Stratum_0_aOR_Indiv",
        "Stratum_1_Label",
        "Stratum_1_aOR_Indiv",
        "Multiplicative_ROR_Indiv",
        "LRT_P_Indiv",
        "RERI_Delta_95CI",
        "RERI_Boot_95CI",
        "AP_Delta_95CI",
    ]
    t4_md = df_to_markdown(
        "Table 4. Stratum-Specific Adjusted Odds Ratios, Multiplicative Interaction Ratios, and Additive Interaction Metrics (RERI and AP) for Educational Screen Time (≥3 vs. <3 h/day) Across Effect Modifiers (N = 3,355)",
        t4_df[t4_md_cols],
        [
            (
                "Notes: Stratum-specific adjusted odds ratios (aORs) quantify the association of prolonged daily "
                "educational screen time (`≥3 h/day` vs. `<3 h/day`) with adolescent ODD within each level of the "
                "effect modifier, adjusted for age, sex, parental education, PSU (`psu_z`), offline school violence "
                "victimization (`sch_vic`), and (for `Model 2B` and `Model 2D`) recent academic decline (`acad_decline`). "
                "Joint `Model 2D` marginal-mean stratum-specific aORs (evaluated at empirical sample means of the remaining two "
                "modifiers) were `3.26 (2.01–5.31)` vs. `0.80 (0.39–1.64)` for parental college vs. ≤high school, "
                "`5.43 (3.00–9.84)` vs. `1.76 (1.07–2.92)` for recent academic decline vs. none, and "
                "`6.05 (3.14–11.68)` vs. `1.85 (1.15–3.00)` for school violence victimization vs. none. "
                "RERI = relative excess risk due to interaction (`OR_11 - OR_10 - OR_01 + 1`); "
                "AP = attributable proportion due to interaction (`RERI / OR_11`), reported with analytical "
                "Hosmer–Lemeshow Delta-method 95% CIs and `B = 2,000` nonparametric bootstrap percentile 95% CIs."
            ),
            (
                "^a Because parental college education is protective at `<3 h/day` (`aOR = 0.50, p < 0.001`) "
                "but undergoes qualitative crossover reversal at `≥3 h/day`, both the native coding (`referent: ≤High school & <3 h/day`) "
                "and the Knol & VanderWeele [41] preventive lowest-risk referent recoding (`referent: College+ & <3 h/day`, where relative "
                "`aOR`s are `1.00` [`College+ & <3h`], `1.99` [`≤HS & <3h`], `2.79` [`≤HS & ≥3h`], and `4.53` [`College+ & ≥3h`]) "
                "are presented."
            ),
        ],
    )
    OUT_T4_MD.write_text(t4_md, encoding="utf-8")

    # -----------------------------------------------------------------------
    # 6b. Build Slim Publication Main Table 4 (LOCKED SPEC v2.1):
    #     Panel A: 5 narrow columns matching Prof. Do's exact Model 1 (Main Effects) vs Model 2 (Interaction Model)
    #     Panel B: 3-row x 4-column Stratum-Specific aOR summary
    #     (Full Univariable, separate single-interaction Models 2a-2c, RERI/AP, and diagnostics are archived in TableS2a)
    # -----------------------------------------------------------------------
    def _fmt_or_only(tm_d: dict[str, Any]) -> str:
        return f"{tm_d['or']:.2f} ({tm_d['or_ci_low']:.2f}–{tm_d['or_ci_high']:.2f})"

    def _fmt_p_only(p_val: float) -> str:
        return "<0.001" if p_val < 0.001 else f"{p_val:.3f}"

    m1_t = model_diagnostics["Model_1"]["terms"]
    m2_t = model_diagnostics["Model_2D"]["terms"]

    pub_t4_rows: list[dict[str, str]] = []
    for t_key, t_label in t3_terms_spec:
        disp_label = (
            "Educational screen time ≥3 h/day (vs. <3 h/day)^c"
            if t_key == "edu_scr_3h"
            else t_label
        )
        prow: dict[str, str] = {"Term_Code": t_key, "Predictor / Interaction Term": disp_label}
        if t_key in m1_t:
            prow["Model 1 (Main Effects) aOR (95% CI)"] = _fmt_or_only(m1_t[t_key])
            prow["Model 1 p-value"] = _fmt_p_only(float(m1_t[t_key]["p"]))
        else:
            prow["Model 1 (Main Effects) aOR (95% CI)"] = "—"
            prow["Model 1 p-value"] = "—"

        if t_key == "income_100m":
            prow["Model 2 (Interaction Model) aOR (95% CI)"] = "Excluded (non-significant)"
            prow["Model 2 p-value"] = "—"
        elif t_key in m2_t:
            prow["Model 2 (Interaction Model) aOR (95% CI)"] = _fmt_or_only(m2_t[t_key])
            prow["Model 2 p-value"] = _fmt_p_only(float(m2_t[t_key]["p"]))
        else:
            prow["Model 2 (Interaction Model) aOR (95% CI)"] = "—"
            prow["Model 2 p-value"] = "—"
        pub_t4_rows.append(prow)

    pub_t4_df = pd.DataFrame(pub_t4_rows)
    pub_t4_df.to_csv(OUT_T4_LOGISTIC_CSV, index=False)

    p_cols = [c for c in pub_t4_df.columns if c != "Term_Code"]
    t4_pub_lines = [
        "# Table 4. Hierarchical Multivariable Logistic Regression Models (Model 1 and Model 2) for Adolescent ODD (N = 3,355; ODD Events = 177)",
        "",
        "| Predictor / Interaction Term | Model 1 (Main Effects) aOR (95% CI) | P-value | Model 2 (Interaction Model) aOR (95% CI) | P-value |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r_item in pub_t4_df.iterrows():
        t4_pub_lines.append("| " + " | ".join(str(r_item[c]) for c in p_cols) + " |")

    t4_pub_lines.extend(
        [
            "",
            "*Note.* Values are adjusted odds ratios (aORs) or multiplicative interaction ratios of odds ratios (Model 2 interaction rows) with 95% confidence intervals in complete cases (N = 3,355; 177 ODD cases). Model 1 (k = 7, EPV = 25.3, C-statistic = 0.811 [optimism-corrected 0.805]); Model 2 (k = 10, EPV = 17.7, C-statistic = 0.839 [optimism-corrected 0.832], joint 3-df likelihood-ratio test χ² = 26.19, *p* < 0.001 vs. nested 7-main-effect Model 1+; all three interaction terms survive Bonferroni correction at α = 0.0167). Single-modifier stratum-specific aORs of educational screen time ≥3 h/day were 4.53 (2.96–6.93) vs. 1.40 (0.78–2.53) for parental college vs. ≤high school, 5.31 (3.02–9.33) vs. 2.20 (1.40–3.45) for academic decline vs. none, and 5.79 (3.14–10.67) vs. 2.18 (1.43–3.32) for school violence victimization vs. none (complete stratum contrasts and additive RERI/AP metrics are reported in the Supplementary Material).",
            f"^a Monthly household income was non-significant in Model 1 (aOR = {m1_terms['income_100m']['or']:.2f}, *p* = {p_inc_100m:.3f}) and excluded in this baseline specification under the 10:1 EPV parsimony rule (1-df LRT *p* = 0.542; retained in v10 Main Table 4).",
            "^b Recent academic performance decline main effect was added in Model 1+ (k = 7, EPV = 25.3) and retained in Model 2 to preserve statistical hierarchy.",
            "^c In simultaneous three-interaction Model 2, the main-effect term for educational screen time ≥3 h/day (0.56, 95% CI 0.25–1.27, *p* = 0.166) estimates the conditional odds ratio within the triple-reference stratum (≤high school parental education, no academic decline, and no school violence victimization).",
        ]
    )
    OUT_T4_LOGISTIC_MD.write_text("\n".join(t4_pub_lines) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # 7. Compute G-Computation Curves (4-level, Binary, 4 Screen Modalities)
    # -----------------------------------------------------------------------
    edu_4lvl_labels = {1: "<1 h/day", 2: "1–3 h/day", 3: "3–5 h/day", 4: "≥5 h/day"}
    edu_bin_labels = {0: "<3 h/day", 1: "≥3 h/day"}

    curve_mod_configs = [
        (
            "A",
            "parent_edu_college",
            "Parental Highest Education",
            {0: "≤High school", 1: "College or higher"},
            "Model_4L_A",
            "Model_2A",
        ),
        (
            "B",
            "acad_decline",
            "Recent Academic Decline",
            {0: "No academic decline", 1: "Academic decline"},
            "Model_4L_B",
            "Model_2B",
        ),
        (
            "C",
            "sch_vic",
            "School Violence Victimization",
            {0: "No school violence victimization", 1: "School violence victimized"},
            "Model_4L_C",
            "Model_2C",
        ),
    ]

    # (a) 24-row 4-level educational screen-time G-computation curves (for Fig 5)
    rows_4l: list[dict[str, Any]] = []
    for panel_id, mod_col, mod_title, mod_lvls, m4_name, mbin_name in curve_mod_configs:
        res_4l = fitted[m4_name]
        lrt_3df = model_diagnostics[m4_name]["lrt"]
        lrt_1df = model_diagnostics[mbin_name]["lrt"]
        for m_val in (0, 1):
            for s_lvl in (1, 2, 3, 4):
                gc = gcomp_marginal_prob_logit_delta(
                    res=res_4l,
                    df_cc=cc,
                    assignments={"edu_scr_4lvl": s_lvl, mod_col: m_val},
                )
                sub_cell = cc[(cc["edu_scr_4lvl"] == s_lvl) & (cc[mod_col] == m_val)]
                n_level_total = int((cc["edu_scr_4lvl"] == s_lvl).sum())
                rows_4l.append(
                    {
                        "panel": panel_id,
                        "model_name": m4_name,
                        "moderator_col": mod_col,
                        "moderator_title": mod_title,
                        "moderator_level": m_val,
                        "moderator_label": mod_lvls[m_val],
                        "screen_level": s_lvl,
                        "screen_label": edu_4lvl_labels[s_lvl],
                        "n_screen_level_total": n_level_total,
                        "n_cell": int(len(sub_cell)),
                        "events_cell": int(sub_cell["ODD_CP"].sum()),
                        "observed_prev_pct": float(100.0 * sub_cell["ODD_CP"].mean()),
                        "pred_prob_pct": gc["pred_prob_pct"],
                        "ci_low_pct": gc["ci_low_pct"],
                        "ci_high_pct": gc["ci_high_pct"],
                        "se_prob_pct": gc["se_prob_pct"],
                        "logit_est": gc["logit_est"],
                        "logit_se": gc["logit_se"],
                        "jacobian_max_rtol": gc["jacobian_max_rtol"],
                        "lrt_3df_chi2": lrt_3df["chi2"],
                        "lrt_3df_p": lrt_3df["p_value"],
                        "lrt_binary_1df_p": lrt_1df["p_value"],
                    }
                )

    df_curves_4l = pd.DataFrame(rows_4l)
    assert len(df_curves_4l) == 24
    df_curves_4l.to_csv(OUT_CURVES_4L, index=False)

    # (b) 12-row binary (<3h vs >=3h) educational screen-time G-computation curves (for Fig S1)
    rows_bin: list[dict[str, Any]] = []
    for panel_id, mod_col, mod_title, mod_lvls, _, mbin_name in curve_mod_configs:
        res_bin = fitted[mbin_name]
        lrt_1df = model_diagnostics[mbin_name]["lrt"]
        iterm = f"edu_scr_3h:{mod_col}"
        wald_p = model_diagnostics[mbin_name]["terms"][iterm]["p"]
        ror_val = model_diagnostics[mbin_name]["terms"][iterm]["or"]
        for m_val in (0, 1):
            for s_bin in (0, 1):
                gc = gcomp_marginal_prob_logit_delta(
                    res=res_bin,
                    df_cc=cc,
                    assignments={"edu_scr_3h": s_bin, mod_col: m_val},
                )
                sub_cell = cc[(cc["edu_scr_3h"] == s_bin) & (cc[mod_col] == m_val)]
                n_level_total = int((cc["edu_scr_3h"] == s_bin).sum())
                rows_bin.append(
                    {
                        "panel": panel_id,
                        "model_name": mbin_name,
                        "moderator_col": mod_col,
                        "moderator_title": mod_title,
                        "moderator_level": m_val,
                        "moderator_label": mod_lvls[m_val],
                        "screen_binary": s_bin,
                        "screen_label": edu_bin_labels[s_bin],
                        "n_screen_level_total": n_level_total,
                        "n_cell": int(len(sub_cell)),
                        "events_cell": int(sub_cell["ODD_CP"].sum()),
                        "observed_prev_pct": float(100.0 * sub_cell["ODD_CP"].mean()),
                        "pred_prob_pct": gc["pred_prob_pct"],
                        "ci_low_pct": gc["ci_low_pct"],
                        "ci_high_pct": gc["ci_high_pct"],
                        "se_prob_pct": gc["se_prob_pct"],
                        "logit_est": gc["logit_est"],
                        "logit_se": gc["logit_se"],
                        "jacobian_max_rtol": gc["jacobian_max_rtol"],
                        "interaction_ror": ror_val,
                        "interaction_wald_p": wald_p,
                        "lrt_1df_chi2": lrt_1df["chi2"],
                        "lrt_1df_p": lrt_1df["p_value"],
                    }
                )

    df_curves_bin = pd.DataFrame(rows_bin)
    assert len(df_curves_bin) == 12
    df_curves_bin.to_csv(OUT_CURVES_BIN, index=False)

    # (c) 32-row 4 screen modalities (st_edu, st_game, st_video, st_sns) 4-level x acad_decline (for Fig S2)
    screen_modalities_spec = [
        ("a", "st_edu", "edu_scr_4lvl", "edu_scr_3h", "Educational Screen Time"),
        ("b", "st_game", "game_scr_4lvl", "game_scr_3h", "Gaming Screen Time"),
        ("c", "st_video", "video_scr_4lvl", "video_scr_3h", "Video / Streaming Screen Time"),
        ("d", "st_sns", "sns_scr_4lvl", "sns_scr_3h", "Social Networking (SNS) Screen Time"),
    ]
    rows_4st: list[dict[str, Any]] = []
    screen_modality_lrts: dict[str, Any] = {}

    for p_id, st_code, col_4l, col_bin, st_title in screen_modalities_spec:
        res_st_base4 = smf.logit(
            f"ODD_CP ~ age + sex_female + parent_edu_college + psu_z + sch_vic + acad_decline + C({col_4l})",
            data=cc,
        ).fit(disp=False)
        res_st_int4 = smf.logit(
            f"ODD_CP ~ age + sex_female + parent_edu_college + psu_z + sch_vic + C({col_4l}) * acad_decline",
            data=cc,
        ).fit(disp=False)
        chi2_3df = float(2.0 * (res_st_int4.llf - res_st_base4.llf))
        p_3df = float(stats.chi2.sf(max(0.0, chi2_3df), df=3))

        res_st_base2 = smf.logit(
            f"ODD_CP ~ age + sex_female + parent_edu_college + psu_z + sch_vic + acad_decline + {col_bin}",
            data=cc,
        ).fit(disp=False)
        res_st_int2 = smf.logit(
            f"ODD_CP ~ age + sex_female + parent_edu_college + psu_z + sch_vic + {col_bin} * acad_decline",
            data=cc,
        ).fit(disp=False)
        chi2_1df = float(2.0 * (res_st_int2.llf - res_st_base2.llf))
        p_1df = float(stats.chi2.sf(max(0.0, chi2_1df), df=1))
        iterm_bin = f"{col_bin}:acad_decline"
        t_bin = extract_term_stats(res_st_int2)[iterm_bin]

        screen_modality_lrts[st_code] = {
            "col_4lvl": col_4l,
            "col_binary": col_bin,
            "lrt_3df_chi2": chi2_3df,
            "lrt_3df_p": p_3df,
            "lrt_binary_1df_chi2": chi2_1df,
            "lrt_binary_1df_p": p_1df,
            "binary_interaction_ror": t_bin["or"],
            "binary_interaction_wald_p": t_bin["p"],
        }

        acad_labels = {0: "No academic decline", 1: "Academic decline"}
        for m_val in (0, 1):
            for s_lvl in (1, 2, 3, 4):
                gc = gcomp_marginal_prob_logit_delta(
                    res=res_st_int4,
                    df_cc=cc,
                    assignments={col_4l: s_lvl, "acad_decline": m_val},
                )
                sub_cell = cc[(cc[col_4l] == s_lvl) & (cc["acad_decline"] == m_val)]
                n_level_total = int((cc[col_4l] == s_lvl).sum())
                rows_4st.append(
                    {
                        "panel": p_id,
                        "modality_code": st_code,
                        "modality_4lvl_col": col_4l,
                        "modality_title": st_title,
                        "moderator_col": "acad_decline",
                        "moderator_level": m_val,
                        "moderator_label": acad_labels[m_val],
                        "screen_level": s_lvl,
                        "screen_label": edu_4lvl_labels[s_lvl],
                        "n_screen_level_total": n_level_total,
                        "n_cell": int(len(sub_cell)),
                        "events_cell": int(sub_cell["ODD_CP"].sum()),
                        "observed_prev_pct": float(100.0 * sub_cell["ODD_CP"].mean()),
                        "pred_prob_pct": gc["pred_prob_pct"],
                        "ci_low_pct": gc["ci_low_pct"],
                        "ci_high_pct": gc["ci_high_pct"],
                        "se_prob_pct": gc["se_prob_pct"],
                        "logit_est": gc["logit_est"],
                        "logit_se": gc["logit_se"],
                        "jacobian_max_rtol": gc["jacobian_max_rtol"],
                        "lrt_3df_chi2": chi2_3df,
                        "lrt_3df_p": p_3df,
                        "binary_interaction_ror": t_bin["or"],
                        "binary_interaction_wald_p": t_bin["p"],
                        "lrt_binary_1df_p": p_1df,
                    }
                )

    df_curves_4st = pd.DataFrame(rows_4st)
    assert len(df_curves_4st) == 32
    df_curves_4st.to_csv(OUT_CURVES_4ST, index=False)

    # -----------------------------------------------------------------------
    # 8. Supplementary Table S2: No-PSU Logistic Regression (Model 1_noPSU, 2A-2D_noPSU)
    # -----------------------------------------------------------------------
    nopsu_formulas = {
        "Model_1_noPSU": "ODD_CP ~ age + sex_female + income_100m + parent_edu_college + edu_scr_3h + sch_vic",
        "Model_1_noinc_noPSU": "ODD_CP ~ age + sex_female + parent_edu_college + edu_scr_3h + sch_vic",
        "Model_1_plus_noPSU": "ODD_CP ~ age + sex_female + parent_edu_college + edu_scr_3h + sch_vic + acad_decline",
        "Model_2A_noPSU": "ODD_CP ~ age + sex_female + parent_edu_college + edu_scr_3h + sch_vic + edu_scr_3h:parent_edu_college",
        "Model_2B_noPSU": "ODD_CP ~ age + sex_female + parent_edu_college + edu_scr_3h + sch_vic + acad_decline + edu_scr_3h:acad_decline",
        "Model_2C_noPSU": "ODD_CP ~ age + sex_female + parent_edu_college + edu_scr_3h + sch_vic + edu_scr_3h:sch_vic",
        "Model_2D_noPSU": (
            "ODD_CP ~ age + sex_female + parent_edu_college + edu_scr_3h + sch_vic + acad_decline "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
    }
    fitted_nopsu = {k: smf.logit(v, data=cc).fit(disp=False) for k, v in nopsu_formulas.items()}

    ts2_cols_spec = [
        ("Model_1_noPSU", "Model 1_noPSU (k=6, EPV=29.5)"),
        ("Model_2A_noPSU", "Model 2A_noPSU (k=6, EPV=29.5)"),
        ("Model_2B_noPSU", "Model 2B_noPSU (k=7, EPV=25.3)"),
        ("Model_2C_noPSU", "Model 2C_noPSU (k=6, EPV=29.5)"),
        ("Model_2D_noPSU", "Model 2D_noPSU (k=9, EPV=19.7)"),
    ]
    ts2_terms = [t for t in t3_terms_spec if t[0] != "psu_z"]
    ts2_rows: list[dict[str, str]] = []
    for t_key, t_label in ts2_terms:
        r: dict[str, str] = {"Term_Code": t_key, "Predictor / Interaction Term": t_label}
        for m_code, m_col in ts2_cols_spec:
            tm_dict = extract_term_stats(fitted_nopsu[m_code])
            if t_key in tm_dict:
                tm = tm_dict[t_key]
                r[m_col] = format_or_ci_p(tm["or"], tm["or_ci_low"], tm["or_ci_high"], tm["p"])
            else:
                r[m_col] = "—"
        ts2_rows.append(r)

    nopsu_lrt_bases = {
        "Model_2A_noPSU": ("Model_1_noinc_noPSU", 1),
        "Model_2B_noPSU": ("Model_1_plus_noPSU", 1),
        "Model_2C_noPSU": ("Model_1_noinc_noPSU", 1),
        "Model_2D_noPSU": ("Model_1_plus_noPSU", 3),
    }
    nopsu_summary: dict[str, Any] = {}
    for m_code, _ in ts2_cols_spec:
        res_np = fitted_nopsu[m_code]
        p_hat = res_np.predict(cc)
        c_np = float(roc_auc_score(cc["ODD_CP"], p_hat))
        lrt_str = "— (baseline)"
        lrt_p_val = None
        if m_code in nopsu_lrt_bases:
            b_name, df_d = nopsu_lrt_bases[m_code]
            chi2_v = float(2.0 * (res_np.llf - fitted_nopsu[b_name].llf))
            lrt_p_val = float(stats.chi2.sf(max(0.0, chi2_v), df=df_d))
            lrt_str = f"χ²={chi2_v:.2f} (df={df_d}), {format_p_eq(lrt_p_val)}"
        nopsu_summary[m_code] = {
            "k": int(res_np.df_model),
            "EPV": round(n_events / res_np.df_model, 4),
            "C_statistic_apparent": c_np,
            "AIC": float(res_np.aic),
            "lrt_p": lrt_p_val,
            "lrt_text": lrt_str,
        }

    for s_key, s_label, s_fn in [
        ("c_stat", "Apparent C-statistic (vs. With-PSU ΔC)", lambda mc: (
            f"{nopsu_summary[mc]['C_statistic_apparent']:.3f} "
            f"(Δ={nopsu_summary[mc]['C_statistic_apparent'] - model_diagnostics[mc.replace('_noPSU', '')]['C_statistic_apparent']:+.3f})"
        )),
        ("aic", "Akaike Information Criterion (AIC)", lambda mc: f"{nopsu_summary[mc]['AIC']:.1f}"),
        ("lrt", "Nested interaction LRT", lambda mc: nopsu_summary[mc]["lrt_text"]),
    ]:
        sr = {"Term_Code": s_key, "Predictor / Interaction Term": s_label}
        for m_code, m_col in ts2_cols_spec:
            sr[m_col] = s_fn(m_code)
        ts2_rows.append(sr)

    ts2_df = pd.DataFrame(ts2_rows)
    ts2_df.to_csv(OUT_TS2_CSV, index=False)
    delta_c_vals = [
        nopsu_summary[mc]["C_statistic_apparent"]
        - model_diagnostics[mc.replace("_noPSU", "")]["C_statistic_apparent"]
        for mc, _ in ts2_cols_spec
    ]
    OUT_TS2_MD.write_text(
        df_to_markdown(
            "Table S2. Sensitivity Analysis Omitting Problematic Smartphone Use (No-PSU Hierarchical Logistic Models) in the Complete-Case Cohort (N = 3,355; ODD Events = 177)",
            ts2_df.drop(columns=["Term_Code"]),
            [
                (
                    "Notes: All three educational screen-time effect-modification terms (`× Parental college+`, "
                    "`× Academic decline`, `× School violence victimization`) remain statistically significant when PSU is "
                    "omitted, while overall model discrimination (`C-statistic`) drops substantially "
                    f"(`ΔC = {max(delta_c_vals):+.3f}` to `{min(delta_c_vals):+.3f}`), "
                    "confirming PSU's incremental explanatory contribution."
                ),
                "^a Monthly household income was non-significant in Model 1_noPSU and excluded under the 10:1 EPV parsimony rule.",
                "^b Recent academic performance decline main effect was added in Model 1+_noPSU and retained in Model 2B_noPSU and Model 2D_noPSU to preserve statistical hierarchy.",
            ],
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # 9. Supplementary Table S3: Complex Survey-Weighted Domain Logistic Regression (N=3,382 design)
    # -----------------------------------------------------------------------
    dom_cc = df["parent_edu_college"].notna()
    survey_specs = [
        (
            "Survey_Model_1",
            "Model 1 (Weighted)",
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
        ),
        (
            "Survey_Model_1_noinc",
            "Model 1_noinc (Weighted)",
            "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
        ),
        (
            "Survey_Model_2A",
            "Model 2A (Weighted)",
            "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + edu_scr_3h:parent_edu_college",
        ),
        (
            "Survey_Model_2B",
            "Model 2B (Weighted)",
            "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline + edu_scr_3h:acad_decline",
        ),
        (
            "Survey_Model_2C",
            "Model 2C (Weighted)",
            "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + edu_scr_3h:sch_vic",
        ),
        (
            "Survey_Model_2D",
            "Model 2D Joint (Weighted)",
            (
                "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
                "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
            ),
        ),
    ]

    survey_results: dict[str, Any] = {}
    for s_code, _, rhs in survey_specs:
        survey_results[s_code] = fit_survey_domain_logistic(
            df_full=df,
            domain_mask=dom_cc,
            formula_rhs=rhs,
        )

    samplics_audit = verify_against_samplics_on_cc(cc, survey_results["Survey_Model_1_noinc"])

    ts3_rows: list[dict[str, str]] = []
    for t_key, t_label in t3_terms_spec:
        r = {"Term_Code": t_key, "Predictor / Interaction Term": t_label}
        for s_code, s_col, _ in survey_specs:
            st = survey_results[s_code]["terms"]
            if t_key in st:
                tm = st[t_key]
                r[s_col] = format_or_ci_p(tm["or"], tm["or_ci_low"], tm["or_ci_high"], tm["p"])
            else:
                r[s_col] = "—"
        ts3_rows.append(r)

    s_meta = survey_results["Survey_Model_2D"]
    for m_key, m_lbl, m_val in [
        ("design_n", "Full complex survey design N (strata / survey clusters / design df)", f"{s_meta['n_full_design']:,} ({s_meta['n_strata']} / {s_meta['n_survey_clusters']:,} / df={s_meta['design_df']:,})"),
        ("domain_n", "Subpopulation domain N (unweighted ODD events)", f"{s_meta['n_domain']:,} ({s_meta['n_domain_events']})"),
    ]:
        mr = {"Term_Code": m_key, "Predictor / Interaction Term": m_lbl}
        for _, s_col, _ in survey_specs:
            mr[s_col] = m_val
        ts3_rows.append(mr)

    ts3_df = pd.DataFrame(ts3_rows)
    ts3_df.to_csv(OUT_TS3_CSV, index=False)
    OUT_TS3_MD.write_text(
        df_to_markdown(
            "Table S3. Complex Survey-Weighted Domain Logistic Regression Models Using Full-Design Ultimate-Cluster Taylor Linearization (Full Design N = 3,382; Domain N = 3,355; Design df = 1,047)",
            ts3_df.drop(columns=["Term_Code"]),
            [
                (
                    "Notes: Point estimates (`aOR`s) and standard errors were estimated via exact ultimate-cluster "
                    "Taylor-series linearization (`V_design = H^{-1} S_cluster H^{-1}`) using adolescent sampling weights (`wt_s`), "
                    "`43` design strata (`strata`), and all `1,090` survey clusters (`cluster`, `design df = 1,047`) "
                    "of the full `N = 3,382` national cohort with subpopulation domain indicator `parent_edu_college.notna()` "
                    "(`domain N = 3,355`, zero variance loss from excluded survey clusters). Confidence intervals and two-sided p-values "
                    "use the design-degrees-of-freedom Student's *t*-distribution (`df = 1,047`)."
                ),
                "^a Monthly household income was non-significant in weighted Model 1 and excluded prior to weighted interaction modeling.",
                "^b Recent academic performance decline main effect was included in weighted Model 2B and Model 2D Joint to preserve statistical hierarchy.",
            ],
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # 10. Supplementary Table S4: Father/Mother Education, Cyberbullying, Clinical PSU, Comparator Screen Modalities
    # -----------------------------------------------------------------------
    ts4_rows: list[dict[str, Any]] = []

    def _add_ts4_interaction_model(
        panel_label: str,
        model_desc: str,
        sub_df: pd.DataFrame,
        base_fml: str,
        int_fml: str,
        psu_term: str,
        scr_term: str,
        mod_term: str,
        int_term: str,
    ) -> dict[str, Any]:
        res_b = smf.logit(base_fml, data=sub_df).fit(disp=False)
        res_i = smf.logit(int_fml, data=sub_df).fit(disp=False)
        chi2_v = float(2.0 * (res_i.llf - res_b.llf))
        p_lrt_v = float(stats.chi2.sf(max(0.0, chi2_v), df=1))
        tm = extract_term_stats(res_i)
        s0 = compute_stratum_specific_contrast(res_i, scr_term, int_term, mod_level=0)
        s1 = compute_stratum_specific_contrast(res_i, scr_term, int_term, mod_level=1)
        n_sub = int(res_i.nobs)
        ev_sub = int(sub_df["ODD_CP"].sum())
        k_sub = int(res_i.df_model)
        epv_sub = round(ev_sub / k_sub, 2)
        row_dict = {
            "Panel": panel_label,
            "Sensitivity_Specification": model_desc,
            "Sample_N_Events": f"N={n_sub:,} (ODD={ev_sub}, k={k_sub}, EPV={epv_sub:.1f})",
            "PSU_Main_aOR": format_or_ci_p(
                tm[psu_term]["or"], tm[psu_term]["or_ci_low"], tm[psu_term]["or_ci_high"], tm[psu_term]["p"]
            ),
            "Stratum_0_Screen_aOR": format_or_ci_p(s0["aor"], s0["ci_low"], s0["ci_high"], s0["p"]),
            "Stratum_1_Screen_aOR": format_or_ci_p(s1["aor"], s1["ci_low"], s1["ci_high"], s1["p"]),
            "Interaction_ROR": format_or_ci_p(
                tm[int_term]["or"], tm[int_term]["or_ci_low"], tm[int_term]["or_ci_high"], tm[int_term]["p"]
            ),
            "LRT_1df_P": format_p(p_lrt_v),
        }
        ts4_rows.append(row_dict)
        return {
            "nobs": n_sub,
            "events": ev_sub,
            "k": k_sub,
            "epv": epv_sub,
            "interaction_ror": tm[int_term]["or"],
            "interaction_wald_p": tm[int_term]["p"],
            "lrt_p": p_lrt_v,
        }

    # (A) Paternal and maternal college education separately
    df_father = df.loc[df["father_edu_college"].notna()].copy().reset_index(drop=True)
    df_father["father_edu_college"] = df_father["father_edu_college"].astype(int)
    assert len(df_father) == 3159
    s4_father = _add_ts4_interaction_model(
        "A. Disaggregated Parental Education",
        "Paternal college+ (`father_edu_college`) × Educational screen time ≥3 h/day",
        df_father,
        "ODD_CP ~ age + sex_female + father_edu_college + psu_z_full3382 + edu_scr_3h + sch_vic",
        "ODD_CP ~ age + sex_female + father_edu_college + psu_z_full3382 + edu_scr_3h + sch_vic + edu_scr_3h:father_edu_college",
        "psu_z_full3382",
        "edu_scr_3h",
        "father_edu_college",
        "edu_scr_3h:father_edu_college",
    )

    df_mother = df.loc[df["mother_edu_college"].notna()].copy().reset_index(drop=True)
    df_mother["mother_edu_college"] = df_mother["mother_edu_college"].astype(int)
    assert len(df_mother) == 3313
    s4_mother = _add_ts4_interaction_model(
        "A. Disaggregated Parental Education",
        "Maternal college+ (`mother_edu_college`) × Educational screen time ≥3 h/day",
        df_mother,
        "ODD_CP ~ age + sex_female + mother_edu_college + psu_z_full3382 + edu_scr_3h + sch_vic",
        "ODD_CP ~ age + sex_female + mother_edu_college + psu_z_full3382 + edu_scr_3h + sch_vic + edu_scr_3h:mother_edu_college",
        "psu_z_full3382",
        "edu_scr_3h",
        "mother_edu_college",
        "edu_scr_3h:mother_edu_college",
    )

    # (B) Cyberbullying victimization interaction
    s4_cyb = _add_ts4_interaction_model(
        "B. Cyberbullying Victimization",
        "Cyberbullying victimization (`cyb_vic`) × Educational screen time ≥3 h/day",
        cc,
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + cyb_vic",
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + cyb_vic + edu_scr_3h:cyb_vic",
        "psu_z",
        "edu_scr_3h",
        "cyb_vic",
        "edu_scr_3h:cyb_vic",
    )

    # (C) Clinical High-Risk PSU binary cutoff (`psu_clinical_high`: male >=31, female >=33) across 2A, 2B, 2C
    for c_lbl, c_base, c_int, c_mod, c_iterm in [
        (
            "Binary clinical high-risk PSU (`male ≥31 / female ≥33`) in Model 2A (`× Parental college+`)",
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_clinical_high + edu_scr_3h + sch_vic",
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_clinical_high + edu_scr_3h + sch_vic + edu_scr_3h:parent_edu_college",
            "parent_edu_college",
            "edu_scr_3h:parent_edu_college",
        ),
        (
            "Binary clinical high-risk PSU (`male ≥31 / female ≥33`) in Model 2B (`× Academic decline`)",
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_clinical_high + edu_scr_3h + sch_vic + acad_decline",
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_clinical_high + edu_scr_3h + sch_vic + acad_decline + edu_scr_3h:acad_decline",
            "acad_decline",
            "edu_scr_3h:acad_decline",
        ),
        (
            "Binary clinical high-risk PSU (`male ≥31 / female ≥33`) in Model 2C (`× School violence victimization`)",
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_clinical_high + edu_scr_3h + sch_vic",
            "ODD_CP ~ age + sex_female + parent_edu_college + psu_clinical_high + edu_scr_3h + sch_vic + edu_scr_3h:sch_vic",
            "sch_vic",
            "edu_scr_3h:sch_vic",
        ),
    ]:
        _add_ts4_interaction_model(
            "C. Clinical High-Risk PSU Cutoff",
            c_lbl,
            cc,
            c_base,
            c_int,
            "psu_clinical_high",
            "edu_scr_3h",
            c_mod,
            c_iterm,
        )

    # (D) Comparator recreational screen modalities (game_scr_3h, video_scr_3h, sns_scr_3h x 3 moderators)
    leisure_comparator_modalities: list[dict[str, Any]] = []
    for l_col, l_name in [
        ("game_scr_3h", "Gaming ≥3 h/day"),
        ("video_scr_3h", "Video/streaming ≥3 h/day"),
        ("sns_scr_3h", "SNS ≥3 h/day"),
    ]:
        for m_col, m_name, extra_cov in [
            ("parent_edu_college", "Parental college+", ""),
            ("acad_decline", "Academic decline", " + acad_decline"),
            ("sch_vic", "School violence victimization", ""),
        ]:
            b_fml = f"ODD_CP ~ age + sex_female + parent_edu_college + psu_z + {l_col} + sch_vic{extra_cov}"
            i_fml = f"{b_fml} + {l_col}:{m_col}"
            info_nc = _add_ts4_interaction_model(
                "D. Comparator Recreational Screen Modalities",
                f"{l_name} (`{l_col}`) × {m_name} (`{m_col}`)",
                cc,
                b_fml,
                i_fml,
                "psu_z",
                l_col,
                m_col,
                f"{l_col}:{m_col}",
            )
            info_nc["screen_col"] = l_col
            info_nc["moderator_col"] = m_col
            leisure_comparator_modalities.append(info_nc)

    ts4_df = pd.DataFrame(ts4_rows)
    ts4_df.to_csv(OUT_TS4_CSV, index=False)
    OUT_TS4_MD.write_text(
        df_to_markdown(
            "Table S4. Alternative Parental Education Specifications, Cyberbullying Victimization, Clinical PSU Cutoff, and Comparator Screen Modality Interaction Models",
            ts4_df,
            [
                (
                    "Notes: Panel A evaluates paternal (`N = 3,159`) and maternal (`N = 3,313`) college attainment "
                    "separately. Panel B tests cyberbullying victimization (`cyb_vic`) as an alternative peer-victimization "
                    "modifier (`N = 3,355`). Panel C substitutes the validated Korean SAS-SV sex-specific clinical high-risk "
                    "cutoff (`male ≥31`, `female ≥33`) for continuous `psu_z`. Panel D evaluates comparator screen modalities "
                    "across all `3` recreational screen modalities (`gaming`, `video/streaming`, `SNS` `≥3 h/day`) crossed "
                    "with the `3` primary moderators (`9` interaction tests; none statistically significant at `p < 0.05`), "
                    "demonstrating domain specificity to educational screen exposure."
                )
            ],
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # 11. Supplementary Table S5: Parental Psychopathology, Pure ODD (no CD), Current ODD, 4-Item Bullying & Extended Adjustment
    # -----------------------------------------------------------------------
    # (A) Parental PHQ-9 >= 9 + GAD-7 >= 5 adjustment (N = 3,355, k = 12, EPV = 177/12 = 14.75)
    fml_s5_a = (
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
        "+ parent_phq9_ge9 + parent_gad7_ge5 "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
    )
    fml_s5_a_base = (
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
        "+ parent_phq9_ge9 + parent_gad7_ge5"
    )
    res_s5_a = smf.logit(fml_s5_a, data=cc).fit(disp=False)
    res_s5_a_base = smf.logit(fml_s5_a_base, data=cc).fit(disp=False)

    # (B) Pure ODD excluding CD_CP == 1 (N = 3,288, Events = 130, k = 10, EPV = 13.00)
    cc_pure_odd = cc.loc[cc["CD_CP"] == 0].copy().reset_index(drop=True)
    assert len(cc_pure_odd) == 3288 and int(cc_pure_odd["ODD_CP"].sum()) == 130
    res_s5_b = smf.logit(formulas["Model_2D"], data=cc_pure_odd).fit(disp=False)
    res_s5_b_base = smf.logit(formulas["Model_1_plus"], data=cc_pure_odd).fit(disp=False)

    # (C) Current-only ODD_C == 1 (N = 3,355 [or vs Non-ODD 3,178 -> check exact N=3,355 with ODD_C outcome: Events = 115, k = 10, EPV = 11.50])
    assert int(cc["ODD_C"].sum()) == 115
    fml_s5_c = formulas["Model_2D"].replace("ODD_CP ~", "ODD_C ~")
    fml_s5_c_base = formulas["Model_1_plus"].replace("ODD_CP ~", "ODD_C ~")
    res_s5_c = smf.logit(fml_s5_c, data=cc).fit(disp=False)
    res_s5_c_base = smf.logit(fml_s5_c_base, data=cc).fit(disp=False)
    # Also check excluding the 62 past-only ODD cases from controls (`N = 3,293, Events = 115`) for diagnostics completeness
    cc_curr_vs_clean = cc.loc[(cc["ODD_C"] == 1) | (cc["ODD_CP"] == 0)].copy().reset_index(drop=True)
    res_s5_c_clean = smf.logit(fml_s5_c, data=cc_curr_vs_clean).fit(disp=False)

    # (D1) 4-item school violence (`sch_vic_4item`, including SV2_4 online item)
    fml_s5_d1 = (
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic_4item + acad_decline "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic_4item"
    )
    fml_s5_d1_base = "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic_4item + acad_decline"
    res_s5_d1 = smf.logit(fml_s5_d1, data=cc).fit(disp=False)
    res_s5_d1_base = smf.logit(fml_s5_d1_base, data=cc).fit(disp=False)

    # (D2) Extended imbalanced-covariate adjustment (+ game_scr_3h + video_scr_3h + cyb_vic + acad_grade; k = 14, EPV = 12.64)
    fml_s5_d2 = (
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
        "+ game_scr_3h + video_scr_3h + cyb_vic + acad_grade "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
    )
    fml_s5_d2_base = (
        "ODD_CP ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
        "+ game_scr_3h + video_scr_3h + cyb_vic + acad_grade"
    )
    res_s5_d2 = smf.logit(fml_s5_d2, data=cc).fit(disp=False)
    res_s5_d2_base = smf.logit(fml_s5_d2_base, data=cc).fit(disp=False)

    s5_models_spec = [
        ("Panel_A_ParentalPsych", "(A) + Parental PHQ-9≥9 & GAD-7≥5 (N=3,355, EPV=14.75)", res_s5_a, res_s5_a_base, 177),
        ("Panel_B_PureODD_NoCD", "(B) Pure ODD Excluding CD_CP=1 (N=3,288, Events=130, EPV=13.00)", res_s5_b, res_s5_b_base, 130),
        ("Panel_C_CurrentODD", "(C) Current-Only ODD_C=1 (N=3,355, Events=115, EPV=11.50)", res_s5_c, res_s5_c_base, 115),
        ("Panel_D1_4ItemBullying", "(D1) 4-Item Bullying SV2_1..4 (N=3,355, EPV=17.70)", res_s5_d1, res_s5_d1_base, 177),
        ("Panel_D2_ExtendedCov", "(D2) Extended Covariates (N=3,355, k=14, EPV=12.64)", res_s5_d2, res_s5_d2_base, 177),
    ]

    ts5_terms_spec = [
        ("age", "Age (per 1-year increase)"),
        ("sex_female", "Female sex (vs. male)"),
        ("parent_edu_college", "Parental college+ education (vs. ≤high school)"),
        ("psu_z", "Problematic smartphone use, PSU (per 1-SD)"),
        ("edu_scr_3h", "Educational screen time ≥3 h/day (vs. <3 h/day)"),
        ("sch_vic", "School violence victimization (3-item primary; 4-item in D1)"),
        ("acad_decline", "Recent academic performance decline (vs. none)"),
        ("parent_phq9_ge9", "Parental depressive symptoms (PHQ-9 ≥9)"),
        ("parent_gad7_ge5", "Parental anxiety symptoms (GAD-7 ≥5)"),
        ("game_scr_3h", "Gaming screen time ≥3 h/day"),
        ("video_scr_3h", "Video/streaming screen time ≥3 h/day"),
        ("cyb_vic", "Cyberbullying victimization"),
        ("acad_grade", "Academic grade tier (1=top to 5=bottom)"),
        ("edu_scr_3h:parent_edu_college", "Educational screen time ≥3 h/day × Parental college+"),
        ("edu_scr_3h:acad_decline", "Educational screen time ≥3 h/day × Academic decline"),
        ("edu_scr_3h:sch_vic", "Educational screen time ≥3 h/day × School violence victimization"),
    ]

    ts5_rows: list[dict[str, str]] = []
    s5_diag_summary: dict[str, Any] = {}

    for t_key, t_label in ts5_terms_spec:
        r = {"Term_Code": t_key, "Predictor / Interaction Term": t_label}
        for p_code, p_col, res_m, _, _ in s5_models_spec:
            tm_dict = extract_term_stats(res_m)
            lookup_key = t_key
            if p_code == "Panel_D1_4ItemBullying":
                if t_key == "sch_vic":
                    lookup_key = "sch_vic_4item"
                elif t_key == "edu_scr_3h:sch_vic":
                    lookup_key = "edu_scr_3h:sch_vic_4item"
            if lookup_key in tm_dict:
                tm = tm_dict[lookup_key]
                r[p_col] = format_or_ci_p(tm["or"], tm["or_ci_low"], tm["or_ci_high"], tm["p"])
            else:
                r[p_col] = "—"
        ts5_rows.append(r)

    for p_code, p_col, res_m, res_b, ev_cnt in s5_models_spec:
        k_v = int(res_m.df_model)
        epv_v = float(ev_cnt / k_v)
        assert epv_v >= 10.0, f"Table S5 {p_code} violated 10:1 EPV: {epv_v}"
        chi2_3 = float(2.0 * (res_m.llf - res_b.llf))
        p_3 = float(stats.chi2.sf(max(0.0, chi2_3), df=3))
        s5_diag_summary[p_code] = {
            "nobs": int(res_m.nobs),
            "events": ev_cnt,
            "k": k_v,
            "EPV": round(epv_v, 4),
            "AIC": float(res_m.aic),
            "joint_3df_lrt_chi2": chi2_3,
            "joint_3df_lrt_p": p_3,
            "terms": extract_term_stats(res_m),
        }

    s5_diag_summary["Panel_C_CurrentODD_ExclPastControls_N3293"] = {
        "nobs": int(res_s5_c_clean.nobs),
        "events": 115,
        "k": int(res_s5_c_clean.df_model),
        "EPV": 11.5,
        "terms": extract_term_stats(res_s5_c_clean),
    }

    for meta_code, meta_lbl, meta_fn in [
        ("sample_epv", "Analytic N (Events / k / EPV)", lambda pc: (
            f"{s5_diag_summary[pc]['nobs']:,} ({s5_diag_summary[pc]['events']} / "
            f"k={s5_diag_summary[pc]['k']} / EPV={s5_diag_summary[pc]['EPV']:.2f})"
        )),
        ("aic", "Akaike Information Criterion (AIC)", lambda pc: f"{s5_diag_summary[pc]['AIC']:.1f}"),
        ("lrt_3df", "Joint 3-interaction LRT (df=3)", lambda pc: (
            f"χ²={s5_diag_summary[pc]['joint_3df_lrt_chi2']:.2f}, "
            f"{format_p_eq(s5_diag_summary[pc]['joint_3df_lrt_p'])}"
        )),
    ]:
        mr = {"Term_Code": meta_code, "Predictor / Interaction Term": meta_lbl}
        for p_code, p_col, _, _, _ in s5_models_spec:
            mr[p_col] = meta_fn(p_code)
        ts5_rows.append(mr)

    ts5_df = pd.DataFrame(ts5_rows)
    ts5_df.to_csv(OUT_TS5_CSV, index=False)
    OUT_TS5_MD.write_text(
        df_to_markdown(
            "Table S5. Clinical and Methodological Robustness Checks: Parental Psychopathology Adjustment, Pure ODD Excluding Conduct Disorder, Current-Only ODD, 4-Item Bullying Coding, and Extended Imbalanced-Covariate Adjustment",
            ts5_df.drop(columns=["Term_Code"]),
            [
                (
                    "Notes: Every robustness specification preserves `EPV ≥ 10` (`range: 11.50 to 17.70`). "
                    "(A) Adjusts joint `Model 2D` for caregiver depressive (`PHQ-9 ≥9`) and anxiety (`GAD-7 ≥5`) symptoms (`EPV = 14.75`). "
                    "(B) Excludes all adolescents with lifetime conduct disorder (`CD_CP == 1`, `n = 67` in complete cases) to isolate "
                    "pure ODD (`N = 3,288`, `ODD events = 130`, `EPV = 13.00`). "
                    "(C) Restricts the outcome to current active ODD (`ODD_C == 1`, `Events = 115`, `EPV = 11.50`; excluding the `62` "
                    "past-only ODD adolescents from the control pool [`N = 3,293`] yields virtually identical results, recorded in "
                    "`logistic_model_diagnostics.json`). "
                    "(D1) Replaces primary 3-item offline school violence (`SV2_1..3`) with 4-item bullying (`SV2_1..4`). "
                    "(D2) Adds leisure screen exposures (`gaming ≥3h`, `video ≥3h`), cyberbullying victimization (`cyb_vic`), and "
                    "academic grade tier (`acad_grade`) (`k = 14`, `EPV = 12.64`)."
                )
            ],
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # 12. Write Complete Diagnostics JSON (`artifacts_ml/logistic_model_diagnostics.json`)
    # -----------------------------------------------------------------------
    diagnostics_payload = {
        "cohort_integrity": {
            "n_total": 3382,
            "n_complete_case": n_cc,
            "n_missing_parent_edu_excluded": 27,
            "n_odd_cp_events": n_events,
            "n_odd_cp_lost_in_complete_case": 0,
            "n_non_odd_controls": n_non_events,
            "odd_prevalence_pct_cc": round(100.0 * n_events / n_cc, 4),
            "psu_z_mean_on_cc": psu_z_mean_cc,
            "psu_z_sd_on_cc": psu_z_sd_cc,
            "psu_z_vs_psu_z_full3382_abs_aor_diff_model1": delta_aor_m1,
            "psu_z_vs_psu_z_full3382_abs_aor_diff_model2d": delta_aor_m2d,
            "psu_z_equivalence_lt_0_005_passed": True,
        },
        "income_parsimony_evaluation_gate": {
            "income_100m_beta_model1": m1_terms["income_100m"]["beta"],
            "income_100m_or_model1": m1_terms["income_100m"]["or"],
            "income_100m_ci_low_model1": m1_terms["income_100m"]["or_ci_low"],
            "income_100m_ci_high_model1": m1_terms["income_100m"]["or_ci_high"],
            "income_100m_p_model1": p_inc_100m,
            "income_ge500_p_auxiliary_model1": p_inc_ge500,
            "lrt_removing_income_chi2_df1": model_diagnostics["Model_1_noinc"]["lrt"]["chi2"],
            "lrt_removing_income_p": model_diagnostics["Model_1_noinc"]["lrt"]["p_value"],
            "decision": (
                "Both continuous monthly household income (income_100m p >= 0.05) and binary household income "
                "(income_ge500 p >= 0.05) were statistically non-significant in Model 1; income_100m was evaluated "
                "under the 10:1 EPV parsimony criterion prior to fitting baseline interaction models "
                "(retaining income_100m in Model_2D_with_income [k=11, EPV=16.09] leaves all 3 interactions "
                "virtually unchanged)."
            ),
        },
        "vanderweele_e_values": {
            "Model_1_psu_z_per_1sd": evalue_psu_m1,
            "Model_1_edu_scr_3h": evalue_eduscr_m1,
            "Model_2D_psu_z_per_1sd": compute_evalue_rr(
                model_diagnostics["Model_2D"]["terms"]["psu_z"]["or"],
                model_diagnostics["Model_2D"]["terms"]["psu_z"]["or_ci_low"],
                model_diagnostics["Model_2D"]["terms"]["psu_z"]["or_ci_high"],
            ),
        },
        "box_tidwell_linearity": box_tidwell,
        "multicollinearity_main_effects": {
            "Model_1_max_VIF": main_vif_m1["max_vif"],
            "Model_1_VIFs": main_vif_m1["vifs"],
            "Model_1_plus_max_VIF": main_vif_m1_plus["max_vif"],
            "Model_1_plus_VIFs": main_vif_m1_plus["vifs"],
        },
        "univariable_model0": univar_results,
        "models": model_diagnostics,
        "stratum_specific_and_additive_interactions": additive_diagnostics,
        "screen_modality_negative_controls_4lvl_and_binary": screen_modality_lrts,
        "sensitivity_summaries": {
            "TableS2_noPSU": nopsu_summary,
            "TableS3_survey_samplics_verification": samplics_audit,
            "TableS3_survey_Model_2D_terms": survey_results["Survey_Model_2D"]["terms"],
            "TableS4_father_mother_cyber_leisure": {
                "father_edu_N3159": s4_father,
                "mother_edu_N3313": s4_mother,
                "cyber_victimization_N3355": s4_cyb,
                "leisure_9_negative_controls": leisure_neg_controls,
            },
            "TableS5_clinical_robustness": s5_diag_summary,
        },
    }

    OUT_DIAG.write_text(json.dumps(diagnostics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"OK: Gate 3 logistic regression completed on N_cc={n_cc} (ODD_CP={n_events}, Non-ODD={n_non_events}).\n"
        f"  Model 1: k={model_diagnostics['Model_1']['k']}, EPV={model_diagnostics['Model_1']['EPV']:.2f}, "
        f"income_100m p={p_inc_100m:.4f}, income_ge500 p={p_inc_ge500:.4f}, "
        f"psu_z aOR={m1_terms['psu_z']['or']:.3f} (E-value={evalue_psu_m1['e_value_point']:.2f}), "
        f"C_app={model_diagnostics['Model_1']['C_statistic_apparent']:.4f}, "
        f"C_opt_B500={model_diagnostics['Model_1']['C_statistic_optimism_corrected_B500']:.4f}.\n"
        f"  Model 2A (x parent_edu): ROR={model_diagnostics['Model_2A']['terms']['edu_scr_3h:parent_edu_college']['or']:.3f}, "
        f"LRT p={model_diagnostics['Model_2A']['lrt']['p_value']:.5f}.\n"
        f"  Model 2B (x acad_decline): ROR={model_diagnostics['Model_2B']['terms']['edu_scr_3h:acad_decline']['or']:.3f}, "
        f"LRT p={model_diagnostics['Model_2B']['lrt']['p_value']:.5f}, "
        f"RERI={additive_diagnostics['Model_2B']['additive_native']['reri']:.2f}, "
        f"AP={additive_diagnostics['Model_2B']['additive_native']['ap']:.2f}.\n"
        f"  Model 2C (x sch_vic): ROR={model_diagnostics['Model_2C']['terms']['edu_scr_3h:sch_vic']['or']:.3f}, "
        f"LRT p={model_diagnostics['Model_2C']['lrt']['p_value']:.5f}, "
        f"RERI={additive_diagnostics['Model_2C']['additive_native']['reri']:.2f}, "
        f"AP={additive_diagnostics['Model_2C']['additive_native']['ap']:.2f}.\n"
        f"  Model 2D (Joint k=10, EPV=17.70): 3-df LRT chi2={model_diagnostics['Model_2D']['lrt']['chi2']:.3f}, "
        f"p={model_diagnostics['Model_2D']['lrt']['p_value']:.6e}, "
        f"C_app={model_diagnostics['Model_2D']['C_statistic_apparent']:.4f}, "
        f"C_opt_B500={model_diagnostics['Model_2D']['C_statistic_optimism_corrected_B500']:.4f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
