#!/usr/bin/env python3
"""Step 6: Major Revision v10 Comorbidity, Heterogeneity, SAS-SV Overlap, & Survey-Design Suite.

Portable, CLI/environment-parameterized implementation of all seven v10 analytical blocks for
Adolescent Oppositional Defiant Disorder (ODD) and Problematic Smartphone Use (PSU) in NMHSK-CA 2022:

  Block 1: STROBE flow (N = 6,275 -> 3,382 adolescents -> 3,355 complete cases), exact missing/denominator
           audit, survey-weighted ODD prevalence (`wt_s`, 43 strata, 1,090 survey clusters, df = 1,047),
           and unweighted + survey-weighted Table 1 (automatically applying Fisher's exact test whenever
           minimum expected cell count < 5, and Rao-Scott second-order design-adjusted F tests).
  Block 2: Co-primary `Current Active ODD vs Clean Never-ODD (n = 115, N = 3,293)` alongside
           `Lifetime ODD (n = 177, N = 3,355)` Main Table 4 hierarchical logistic models retaining
           `income_100m` and adding `cyb_vic`, plus survey-weighted Taylor-linearized domain models.
  Block 3: Formal heterogeneity tests:
           (a) Multinomial logistic regression (`Current Active ODD` vs `Past-Only Remitted ODD` vs
               `Clean Never-ODD`, N = 3,355) single-parameter and joint 3-df Wald contrasts;
           (b) Paternal vs maternal college attainment joint mutually adjusted models on the complete
               two-parent cohort (N = 3,117) and stacked parent-dyad cluster-robust / GEE 3-way models.
  Block 4: Complete exposure x modifier cell counts (`events / N [unweighted %; survey-weighted %]`),
           stratum-specific aORs, additive interaction (`RERI` and `AP` under native coding and
           Knol-VanderWeele lowest-risk-referent recoding), and G-computation standardized absolute
           risk differences (`RD` in percentage points, analytical Delta-method and bootstrap 95% CIs).
  Block 5: SAS-SV item-overlap sensitivity analyses stripping affective/conflict items:
           8-item score (`SAS8_no_agit_crit`, stripping `SAS1_5` and `SAS1_10`) and strict 6-item
           compulsive score (`SAS6_compulsive`, stripping `SAS1_2`, `SAS1_5`, `SAS1_7`, and `SAS1_10`)
           across hierarchical logistic regression and nested 5x5 Stratified + Survey-Cluster-Grouped ML.
  Block 6: Psychiatric comorbidity and caregiver mental-health adjustment:
           Caregiver-rated `K-DBDRS` 18-item DSM-5 ADHD symptom score (9 inattention + 9 hyperactivity-
           impulsivity items, strictly excluding all ODD and CD items), youth `KSADS-COMP` comorbid
           `MoodD_C/P`, `AnxD_C/P`, `DMDD_C` (= 0), and caregiver `PHQ-9 >= 10` & `GAD-7 >= 10`.
  Block 7: Exact out-of-fold TreeSHAP `2E[|Phi_ij|]` low- vs high-exposure stratum dilution audit
           (`<3 h/day` [81.5%] vs `>=3 h/day` [18.5%]) across CatBoost, Gradient Boosting, and Random Forest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import warnings

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import patsy
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(REPO_ROOT / "outputs")))

FORBIDDEN_MIDDLE_DOTS = ("\u00b7", "\u318d", "\u2219", "\u2027", "\u30fb", "\uff65")

KDBDRS_INATT_9_COLS: list[str] = [
    "KDBDRS_02_9",
    "KDBDRS_03_5",
    "KDBDRS_02_5",
    "KDBDRS_03_3",
    "KDBDRS_04_8",
    "KDBDRS_04_3",
    "KDBDRS_03_10",
    "KDBDRS_01_8",
    "KDBDRS_04_10",
]
KDBDRS_HYPIMP_9_COLS: list[str] = [
    "KDBDRS_01_10",
    "KDBDRS_03_1",
    "KDBDRS_04_1",
    "KDBDRS_02_8",
    "KDBDRS_03_9",
    "KDBDRS_01_6",
    "KDBDRS_02_6",
    "KDBDRS_03_6",
    "KDBDRS_01_1",
]
KDBDRS_ADHD_18_COLS: list[str] = KDBDRS_INATT_9_COLS + KDBDRS_HYPIMP_9_COLS

SAS10_COLS: list[str] = [f"SAS1_{i}" for i in range(1, 11)]
SAS8_NO_AGIT_CRIT_COLS: list[str] = [
    "SAS1_1",
    "SAS1_2",
    "SAS1_3",
    "SAS1_4",
    "SAS1_6",
    "SAS1_7",
    "SAS1_8",
    "SAS1_9",
]
SAS6_COMPULSIVE_COLS: list[str] = [
    "SAS1_1",
    "SAS1_3",
    "SAS1_4",
    "SAS1_6",
    "SAS1_8",
    "SAS1_9",
]

_SPEC_M2 = importlib.util.spec_from_file_location(
    "ml_step2_mod_v10",
    str(REPO_ROOT / "scripts" / "02_train_ml_and_shap.py"),
)
assert _SPEC_M2 and _SPEC_M2.loader
m2 = importlib.util.module_from_spec(_SPEC_M2)
sys.modules["ml_step2_mod_v10"] = m2
_SPEC_M2.loader.exec_module(m2)


# =============================================================================
# Core Biostatistics & Complex-Survey Linearization Helpers
# =============================================================================

def assert_zero_middle_dots(text: str) -> None:
    for ch in FORBIDDEN_MIDDLE_DOTS:
        if ch in text:
            raise ValueError(f"Forbidden middle dot {repr(ch)} detected in output!")


def compute_cronbach_alpha(items_df: pd.DataFrame) -> float:
    k = items_df.shape[1]
    item_var_sum = float(items_df.var(axis=0, ddof=1).sum())
    total_var = float(items_df.sum(axis=1).var(ddof=1))
    if total_var <= 0.0:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - item_var_sum / total_var))


def compute_nagelkerke_r2(llf: float, llnull: float, n: int) -> float:
    r2_cs = 1.0 - math.exp((2.0 / n) * (llnull - llf))
    max_r2_cs = 1.0 - math.exp((2.0 / n) * llnull)
    return float(r2_cs / max_r2_cs) if max_r2_cs > 0 else 0.0


def compute_hosmer_lemeshow(y_true: np.ndarray, y_prob: np.ndarray, g: int = 10) -> dict[str, Any]:
    """Standard 10-group Hosmer-Lemeshow goodness-of-fit test (df = g - 2 = 8)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, g)
    hl_stat = 0.0
    valid_g = 0
    for idx in bins:
        if len(idx) == 0:
            continue
        valid_g += 1
        yb = y[idx]
        pb = p[idx]
        obs1 = float(np.sum(yb))
        exp1 = float(np.sum(pb))
        n_b = float(len(idx))
        obs0 = n_b - obs1
        exp0 = n_b - exp1
        if exp1 > 1e-12:
            hl_stat += ((obs1 - exp1) ** 2) / exp1
        if exp0 > 1e-12:
            hl_stat += ((obs0 - exp0) ** 2) / exp0
    df_hl = max(1, valid_g - 2)
    p_hl = float(stats.chi2.sf(hl_stat, df=df_hl))
    return {"chi2": float(hl_stat), "df": int(df_hl), "p": p_hl, "groups": int(valid_g)}


def compute_max_vif(X_df: pd.DataFrame) -> dict[str, Any]:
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


def extract_logit_full_summary(res: Any, df_sub: pd.DataFrame, formula: str) -> dict[str, Any]:
    """Extract complete parameter table + model fit diagnostics (`aOR, 95% CI, p, EPV, C-stat, AIC, LR chi2, HL p, max VIF`)."""
    design_info = res.model.data.orig_exog.design_info
    X_df = patsy.build_design_matrices([design_info], df_sub, return_type="dataframe")[0]
    y_col = res.model.endog_names
    y_vec = df_sub[y_col].to_numpy(dtype=float)
    p_hat = np.asarray(res.predict(df_sub), dtype=float)

    n_obs = int(res.nobs)
    n_ev = int(np.sum(y_vec))
    k_df = int(res.df_model)
    epv = float(n_ev / k_df)
    c_stat = float(roc_auc_score(y_vec, p_hat))
    hl = compute_hosmer_lemeshow(y_vec, p_hat, g=10)

    main_cols = [c for c in X_df.columns if c != "Intercept" and ":" not in c]
    vif_main = compute_max_vif(X_df[main_cols])
    vif_design = compute_max_vif(X_df)

    lr_chi2 = float(2.0 * (res.llf - res.llnull))
    lr_p = float(stats.chi2.sf(max(0.0, lr_chi2), df=k_df))

    ci = res.conf_int()
    terms: dict[str, dict[str, float]] = {}
    for term in res.params.index:
        b = float(res.params[term])
        se = float(res.bse[term])
        z_val = float(res.tvalues[term])
        pv = float(res.pvalues[term])
        lo = float(ci.loc[term, 0])
        hi = float(ci.loc[term, 1])
        terms[term] = {
            "beta": b,
            "se": se,
            "z": z_val,
            "p": pv,
            "aor": float(math.exp(min(max(b, -50.0), 50.0))),
            "ci_low": float(math.exp(min(max(lo, -50.0), 50.0))),
            "ci_high": float(math.exp(min(max(hi, -50.0), 50.0))),
        }

    return {
        "formula": formula,
        "outcome": y_col,
        "nobs": n_obs,
        "events": n_ev,
        "non_events": int(n_obs - n_ev),
        "df_model": k_df,
        "EPV": round(epv, 4),
        "C_statistic": c_stat,
        "AIC": float(res.aic),
        "BIC": float(res.bic),
        "llf": float(res.llf),
        "llnull": float(res.llnull),
        "LR_chi2": lr_chi2,
        "LR_df": k_df,
        "LR_p": lr_p,
        "Nagelkerke_R2": compute_nagelkerke_r2(float(res.llf), float(res.llnull), n_obs),
        "Hosmer_Lemeshow_chi2": hl["chi2"],
        "Hosmer_Lemeshow_df": hl["df"],
        "Hosmer_Lemeshow_p": hl["p"],
        "max_VIF_main_effects": vif_main["max_vif"],
        "VIFs_main_effects": vif_main["vifs"],
        "max_VIF_full_design": vif_design["max_vif"],
        "terms": terms,
    }


def taylor_ultimate_cluster_cov(
    df_full: pd.DataFrame,
    U_full: np.ndarray,
    strata_col: str = "strata",
    cluster_col: str = "cluster",
) -> tuple[np.ndarray, int, int, int]:
    """Compute exact ultimate-cluster variance matrix sum_h (n_h / (n_h - 1)) sum_c (u_hc - u_bar_h)(u_hc - u_bar_h)'
    across all 43 strata and 1,090 survey clusters of the full `N = 3,382` survey design (`df = 1,047`)."""
    U_mat = U_full[:, None] if U_full.ndim == 1 else U_full
    K = U_mat.shape[1]
    V = np.zeros((K, K), dtype=float)
    n_strata = 0
    n_clusters = 0
    for _, grp in df_full.groupby(strata_col, sort=True):
        n_strata += 1
        idx = grp.index.to_numpy()
        clusters = grp[cluster_col].to_numpy()
        uniq_c = np.unique(clusters)
        nh = len(uniq_c)
        n_clusters += nh
        if nh <= 1:
            raise ValueError(f"Singleton survey-cluster stratum detected: {nh}")
        u_hc = np.vstack([U_mat[idx[clusters == c], :].sum(axis=0) for c in uniq_c])
        diff = u_hc - u_hc.mean(axis=0)
        V += (nh / (nh - 1.0)) * (diff.T @ diff)
    design_df = int(n_clusters - n_strata)
    return V, n_strata, n_clusters, design_df


def survey_domain_proportion(
    df_full: pd.DataFrame,
    indicator: np.ndarray | pd.Series,
    domain_mask: np.ndarray | pd.Series | None = None,
    weight_col: str = "wt_s",
) -> dict[str, Any]:
    """Survey-weighted domain proportion with Taylor-series SE and design-df (`df = 1,047`) logit-transformed 95% CI."""
    y = np.asarray(indicator, dtype=float)
    w = df_full[weight_col].to_numpy(dtype=float)
    dom = np.ones(len(df_full), dtype=bool) if domain_mask is None else np.asarray(domain_mask, dtype=bool)

    wm = w * dom
    W_dom = float(wm.sum())
    n_dom = int(dom.sum())
    n_ev = int(np.sum(y[dom] == 1))

    if W_dom <= 0 or n_dom == 0:
        return {
            "n_unweighted": n_dom,
            "events_unweighted": n_ev,
            "unweighted_pct": 0.0,
            "weighted_prop": 0.0,
            "weighted_pct": 0.0,
            "se_prop": 0.0,
            "se_pct": 0.0,
            "ci_low_pct": 0.0,
            "ci_high_pct": 0.0,
            "design_df": 1047,
        }

    p_hat = float((wm * y).sum() / W_dom)
    u = wm * (y - p_hat) / W_dom
    V, n_st, n_cl, df_des = taylor_ultimate_cluster_cov(df_full, u)
    se_p = float(math.sqrt(max(0.0, V[0, 0])))
    t_crit = float(stats.t.ppf(0.975, df=df_des))

    if 0.0 < p_hat < 1.0 and se_p > 0.0:
        se_logit = se_p / (p_hat * (1.0 - p_hat))
        lam = float(logit(p_hat))
        ci_lo = float(expit(lam - t_crit * se_logit))
        ci_hi = float(expit(lam + t_crit * se_logit))
    else:
        ci_lo = p_hat
        ci_hi = p_hat

    return {
        "n_unweighted": n_dom,
        "events_unweighted": n_ev,
        "unweighted_pct": float(100.0 * n_ev / n_dom),
        "weighted_prop": p_hat,
        "weighted_pct": float(100.0 * p_hat),
        "se_prop": se_p,
        "se_pct": float(100.0 * se_p),
        "ci_low_pct": float(100.0 * ci_lo),
        "ci_high_pct": float(100.0 * ci_hi),
        "n_strata": n_st,
        "n_survey_clusters": n_cl,
        "design_df": df_des,
    }


def survey_continuous_by_group(
    df_full: pd.DataFrame,
    y_col: str,
    group_col: str = "ODD_CP",
    domain_mask: np.ndarray | pd.Series | None = None,
    weight_col: str = "wt_s",
) -> dict[str, Any]:
    """Survey-weighted continuous means +/- SE across Total, Group 0, Group 1, plus design-based Wald t-test."""
    dom = np.ones(len(df_full), dtype=bool) if domain_mask is None else np.asarray(domain_mask, dtype=bool)
    valid = dom & df_full[y_col].notna().to_numpy()
    w = df_full[weight_col].to_numpy(dtype=float)
    y = df_full[y_col].fillna(0.0).to_numpy(dtype=float)
    g = df_full[group_col].to_numpy()

    d_all = valid
    d_0 = valid & (g == 0)
    d_1 = valid & (g == 1)

    def _mu_u(mask_b: np.ndarray) -> tuple[float, np.ndarray]:
        wm = w * mask_b
        W = float(wm.sum())
        mu = float((wm * y).sum() / W)
        u = wm * (y - mu) / W
        return mu, u

    mu_all, u_all = _mu_u(d_all)
    mu_0, u_0 = _mu_u(d_0)
    mu_1, u_1 = _mu_u(d_1)

    V, _, _, df_des = taylor_ultimate_cluster_cov(df_full, np.column_stack([u_all, u_0, u_1]))
    se_all = float(math.sqrt(max(0.0, V[0, 0])))
    se_0 = float(math.sqrt(max(0.0, V[1, 1])))
    se_1 = float(math.sqrt(max(0.0, V[2, 2])))

    diff_10 = mu_1 - mu_0
    se_diff = float(math.sqrt(max(0.0, V[1, 1] + V[2, 2] - 2.0 * V[1, 2])))
    t_stat = diff_10 / se_diff if se_diff > 0 else 0.0
    p_wald = float(2.0 * stats.t.sf(abs(t_stat), df=df_des))

    s_all = df_full.loc[d_all, y_col].astype(float)
    s_0 = df_full.loc[d_0, y_col].astype(float)
    s_1 = df_full.loc[d_1, y_col].astype(float)
    t_unw, p_unw = stats.ttest_ind(s_1.to_numpy(), s_0.to_numpy(), equal_var=False)

    return {
        "unweighted": {
            "total_n": int(len(s_all)),
            "total_mean": float(s_all.mean()),
            "total_sd": float(s_all.std(ddof=1)),
            "group0_n": int(len(s_0)),
            "group0_mean": float(s_0.mean()),
            "group0_sd": float(s_0.std(ddof=1)),
            "group1_n": int(len(s_1)),
            "group1_mean": float(s_1.mean()),
            "group1_sd": float(s_1.std(ddof=1)),
            "test": "Welch two-sample t-test",
            "t_stat": float(t_unw),
            "p_value": float(p_unw),
        },
        "survey_weighted": {
            "total_mean": mu_all,
            "total_se": se_all,
            "group0_mean": mu_0,
            "group0_se": se_0,
            "group1_mean": mu_1,
            "group1_se": se_1,
            "diff_1_minus_0": diff_10,
            "diff_se": se_diff,
            "test": "Design-based survey Wald t-test",
            "t_stat": float(t_stat),
            "df": df_des,
            "p_value": p_wald,
        },
    }


def survey_rao_scott_2nd_order(
    df_full: pd.DataFrame,
    row_series: pd.Series,
    col_series: pd.Series,
    domain_mask: np.ndarray | pd.Series | None = None,
    weight_col: str = "wt_s",
) -> dict[str, Any]:
    """Rao & Scott (1984) second-order Satterthwaite design-adjusted F test (`F_RS2`) for R x C contingency tables."""
    dom = np.ones(len(df_full), dtype=bool) if domain_mask is None else np.asarray(domain_mask, dtype=bool)
    valid = dom & row_series.notna().to_numpy() & col_series.notna().to_numpy()

    r_vals = np.sort(pd.unique(row_series[valid]))
    c_vals = np.sort(pd.unique(col_series[valid]))
    R, C = len(r_vals), len(c_vals)

    w = df_full[weight_col].to_numpy(dtype=float)
    wm = w * valid
    W_dom = float(wm.sum())
    N_dom = int(valid.sum())

    cells: list[np.ndarray] = []
    grid_r: list[Any] = []
    grid_c: list[Any] = []
    for rv in r_vals:
        for cv in c_vals:
            ind = (valid & (row_series.to_numpy() == rv) & (col_series.to_numpy() == cv)).astype(float)
            cells.append(ind)
            grid_r.append(rv)
            grid_c.append(cv)

    Y = np.column_stack(cells)
    p_hat = (wm[:, None] * Y).sum(axis=0) / W_dom
    U = (wm[:, None] * (Y - p_hat[None, :])) / W_dom
    V_des, _, _, df_des = taylor_ultimate_cluster_cov(df_full, U)

    p_mat = p_hat.reshape(R, C)
    p_r = p_mat.sum(axis=1, keepdims=True)
    p_c = p_mat.sum(axis=0, keepdims=True)
    p_null = (p_r @ p_c).ravel()

    chisq_pearson = float(N_dom * np.sum(((p_hat - p_null) ** 2) / p_null))

    gdf = pd.DataFrame(
        {
            "r": pd.Categorical(grid_r, categories=r_vals),
            "c": pd.Categorical(grid_c, categories=c_vals),
        }
    )
    X_full = np.asarray(patsy.dmatrix("1 + r + c + r:c", gdf), dtype=float)
    p_main = 1 + (R - 1) + (C - 1)
    X1 = X_full[:, :p_main]
    X2 = X_full[:, p_main:]

    D_null = np.diag(p_null)
    X2_tilde = X2 - X1 @ np.linalg.inv(X1.T @ D_null @ X1) @ (X1.T @ D_null @ X2)
    Delta = N_dom * np.linalg.inv(X2_tilde.T @ D_null @ X2_tilde) @ (X2_tilde.T @ V_des @ X2_tilde)

    tr1 = float(np.trace(Delta))
    tr2 = float(np.trace(Delta @ Delta))
    df_unadj = int((R - 1) * (C - 1))

    if tr1 > 1e-15 and tr2 > 1e-30:
        f_rs2 = float(chisq_pearson / tr1)
        df1 = float((tr1 ** 2) / tr2)
        df2 = float(df_des * df1)
        p_rs2 = float(stats.f.sf(f_rs2, df1, df2))
    else:
        f_rs2, df1, df2, p_rs2 = np.nan, np.nan, np.nan, np.nan

    return {
        "N_domain": N_dom,
        "R": R,
        "C": C,
        "weighted_cell_props": p_mat.tolist(),
        "pearson_chisq_weighted": chisq_pearson,
        "df_unadj": df_unadj,
        "mean_generalized_deff": float(tr1 / df_unadj),
        "f_stat_second_order": f_rs2,
        "df_num": df1,
        "df_den": df2,
        "design_df_base": df_des,
        "p_value": p_rs2,
        "has_zero_observed_cell_boundary": bool(np.any(p_hat == 0.0)),
    }


def fit_survey_domain_logistic(
    df_full: pd.DataFrame,
    domain_mask: pd.Series | np.ndarray,
    formula_rhs: str,
    outcome_col: str = "ODD_CP",
    weight_col: str = "wt_s",
) -> dict[str, Any]:
    """Exact full-design (`43 strata`, `1,090 survey clusters`, `df = 1,047`) ultimate-cluster
    Taylor-linearized subpopulation/domain logistic regression."""
    dom_bool = np.asarray(domain_mask, dtype=bool)
    df_dom = df_full.loc[dom_bool].copy().reset_index(drop=True)

    X_dom_df = patsy.dmatrix(formula_rhs, df_dom, return_type="dataframe")
    design_info = X_dom_df.design_info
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
    H_inv = np.asarray(glm_res.cov_params(), dtype=float)
    p_hat_dom = np.asarray(glm_res.mu, dtype=float)

    p_dim = X_dom.shape[1]
    scores_full = np.zeros((len(df_full), p_dim), dtype=float)
    scores_full[dom_bool, :] = (w_dom * (y_dom - p_hat_dom))[:, None] * X_dom

    S_cluster, n_strata, n_clusters, design_df = taylor_ultimate_cluster_cov(df_full, scores_full)
    V_design = H_inv @ S_cluster @ H_inv
    se_design = np.sqrt(np.maximum(0.0, np.diag(V_design)))
    t_crit = float(stats.t.ppf(0.975, df=design_df))

    terms_out: dict[str, dict[str, float]] = {}
    for j, cname in enumerate(col_names):
        b = float(beta_hat[j])
        se = float(se_design[j])
        t_stat = b / se if se > 0 else 0.0
        pv = float(2.0 * stats.t.sf(abs(t_stat), df=design_df))
        lo = b - t_crit * se
        hi = b + t_crit * se
        terms_out[cname] = {
            "beta": b,
            "se": se,
            "t": t_stat,
            "p": pv,
            "aor": float(math.exp(b)),
            "ci_low": float(math.exp(lo)),
            "ci_high": float(math.exp(hi)),
        }

    int3 = ["edu_scr_3h:parent_edu_college", "edu_scr_3h:acad_decline", "edu_scr_3h:sch_vic"]
    joint_3df_wald = None
    if all(t in col_names for t in int3):
        idx3 = [col_names.index(t) for t in int3]
        b3 = beta_hat[idx3]
        V3 = V_design[np.ix_(idx3, idx3)]
        w_chi2 = float(b3.T @ np.linalg.inv(V3) @ b3)
        q = 3
        f_unadj = w_chi2 / q
        df_kg = design_df - q + 1
        f_kg = ((design_df - q + 1.0) / (design_df * q)) * w_chi2
        joint_3df_wald = {
            "wald_chi2": w_chi2,
            "F_unadj": f_unadj,
            "p_F_unadj": float(stats.f.sf(f_unadj, q, design_df)),
            "F_korn_graubard": f_kg,
            "df1": q,
            "df2_korn_graubard": df_kg,
            "p_korn_graubard": float(stats.f.sf(f_kg, q, df_kg)),
        }

    c_unw = float(roc_auc_score(y_dom, p_hat_dom))
    c_wt = float(roc_auc_score(y_dom, p_hat_dom, sample_weight=w_dom))

    return {
        "formula_rhs": formula_rhs,
        "outcome": outcome_col,
        "n_full_design": int(len(df_full)),
        "n_domain": int(dom_bool.sum()),
        "events_domain": int(np.sum(y_dom)),
        "df_model": int(p_dim - 1),
        "EPV": round(float(np.sum(y_dom) / (p_dim - 1)), 4),
        "n_strata": n_strata,
        "n_survey_clusters": n_clusters,
        "design_df": design_df,
        "C_statistic_domain_unweighted": c_unw,
        "C_statistic_domain_weighted": c_wt,
        "joint_3df_interaction_wald": joint_3df_wald,
        "terms": terms_out,
        "_internal": {
            "col_names": col_names,
            "beta": beta_hat,
            "cov": V_design,
            "design_info": design_info,
            "df_dom": df_dom,
            "dom_bool": dom_bool,
        },
    }


# =============================================================================
# Block 1: STROBE Flow, Exact Missing/Denominator Audit, & Survey-Weighted Table 1
# =============================================================================

def run_block1_strobe_and_survey_table1(
    raw_all: pd.DataFrame,
    df: pd.DataFrame,
    enforce_exact_n3382: bool = True,
) -> dict[str, Any]:
    print("[Block 1] Running STROBE Flow, Denominator Audit, Survey Prevalence, & Survey Table 1...")
    n_all = int(len(raw_all))
    n_child = int((raw_all["UserType"] == 1).sum()) if "UserType" in raw_all.columns else 0
    adol_raw = (
        raw_all.loc[raw_all["UserType"] == 2].copy().reset_index(drop=True)
        if "UserType" in raw_all.columns
        else raw_all.copy().reset_index(drop=True)
    )
    n_adol = int(len(adol_raw))
    if enforce_exact_n3382:
        assert n_all == 6275 and n_child == 2893 and n_adol == 3382
    assert np.array_equal(adol_raw["ID"].to_numpy(), df["ID"].to_numpy())

    f_val = adol_raw["F4_F"].where(adol_raw["F4_F"].isin([1, 2, 3, 4]))
    m_val = adol_raw["F4_M"].where(adol_raw["F4_M"].isin([1, 2, 3, 4]))

    both_rec = f_val.notna() & m_val.notna()
    mom_only = f_val.isna() & m_val.notna()
    dad_only = f_val.notna() & m_val.isna()
    neither_rec = f_val.isna() & m_val.isna()

    miss_in_odd = int((neither_rec & (df["ODD_CP"] == 1)).sum())
    miss_in_ctrl = int((neither_rec & (df["ODD_CP"] == 0)).sum())
    if enforce_exact_n3382:
        assert int(both_rec.sum()) == 3117
        assert int(mom_only.sum()) == 196
        assert int(dad_only.sum()) == 42
        assert int(neither_rec.sum()) == 27
        assert int(f_val.notna().sum()) == 3159
        assert int(m_val.notna().sum()) == 3313
        assert miss_in_odd == 0 and miss_in_ctrl == 27

    raw_f4_counts = adol_raw.loc[neither_rec, ["F4_F", "F4_M"]].fillna(-1).value_counts().to_dict()
    raw_f4_in_missing = {
        "F4_F_isna_and_F4_M_isna": int(
            (adol_raw.loc[neither_rec, "F4_F"].isna() & adol_raw.loc[neither_rec, "F4_M"].isna()).sum()
        ),
        "F4_F_eq5_or_na_breakdown": {
            f"F4_F={k[0]}_F4_M={k[1]}": int(v) for k, v in raw_f4_counts.items()
        },
    }

    cd_total_full = int(df["CD_CP"].sum())
    cd_in_odd_full = int(((df["CD_CP"] == 1) & (df["ODD_CP"] == 1)).sum())
    cd_in_ctrl_full = int(((df["CD_CP"] == 1) & (df["ODD_CP"] == 0)).sum())
    pure_n_full = int((df["CD_CP"] == 0).sum())
    pure_odd_full = int(((df["CD_CP"] == 0) & (df["ODD_CP"] == 1)).sum())
    pure_ctrl_full = int(((df["CD_CP"] == 0) & (df["ODD_CP"] == 0)).sum())

    cc = df.loc[df["parent_edu_college"].notna()].copy()
    cd_total_cc = int(cc["CD_CP"].sum())
    cd_in_odd_cc = int(((cc["CD_CP"] == 1) & (cc["ODD_CP"] == 1)).sum())
    cd_in_ctrl_cc = int(((cc["CD_CP"] == 1) & (cc["ODD_CP"] == 0)).sum())
    pure_n_cc = int((cc["CD_CP"] == 0).sum())
    pure_odd_cc = int(((cc["CD_CP"] == 0) & (cc["ODD_CP"] == 1)).sum())
    pure_ctrl_cc = int(((cc["CD_CP"] == 0) & (cc["ODD_CP"] == 0)).sum())

    if enforce_exact_n3382:
        assert cd_total_cc == 67 and cd_in_odd_cc == 47 and cd_in_ctrl_cc == 20
        assert pure_n_cc == 3288 and pure_odd_cc == 130 and pure_ctrl_cc == 3158

    df_tmp = df.copy()
    df_tmp["ODD_past_only"] = ((df_tmp["ODD_CP"] == 1) & (df_tmp["ODD_C"] == 0)).astype(int)
    prev_lifetime = survey_domain_proportion(df_tmp, df_tmp["ODD_CP"])
    prev_current = survey_domain_proportion(df_tmp, df_tmp["ODD_C"])
    prev_past_only = survey_domain_proportion(df_tmp, df_tmp["ODD_past_only"])

    mask_0 = (df_tmp["ODD_CP"] == 0).to_numpy()
    mask_1 = (df_tmp["ODD_CP"] == 1).to_numpy()
    n_tot = len(df_tmp)
    n_0 = int(mask_0.sum())
    n_1 = int(mask_1.sum())

    table1_rows: list[dict[str, Any]] = []

    def _add_cont(var_code: str, label: str, col: str) -> None:
        res_c = survey_continuous_by_group(df_tmp, col, group_col="ODD_CP")
        u = res_c["unweighted"]
        sw = res_c["survey_weighted"]
        table1_rows.append(
            {
                "variable_code": var_code,
                "label": label,
                "type": "continuous",
                "unweighted_total": f"{u['total_mean']:.2f} +/- {u['total_sd']:.2f}",
                "unweighted_no_odd": f"{u['group0_mean']:.2f} +/- {u['group0_sd']:.2f}",
                "unweighted_odd": f"{u['group1_mean']:.2f} +/- {u['group1_sd']:.2f}",
                "unweighted_test": u["test"],
                "unweighted_stat": u["t_stat"],
                "unweighted_p": u["p_value"],
                "weighted_total": f"{sw['total_mean']:.2f} +/- {sw['total_se']:.2f}",
                "weighted_no_odd": f"{sw['group0_mean']:.2f} +/- {sw['group0_se']:.2f}",
                "weighted_odd": f"{sw['group1_mean']:.2f} +/- {sw['group1_se']:.2f}",
                "weighted_test": sw["test"],
                "weighted_stat_t": sw["t_stat"],
                "weighted_df": sw["df"],
                "weighted_p": sw["p_value"],
                "raw": res_c,
            }
        )

    def _add_bin(var_code: str, label: str, cond: pd.Series) -> None:
        ind = cond.astype(int)
        c_tot = int(ind.sum())
        c_0 = int(ind[mask_0].sum())
        c_1 = int(ind[mask_1].sum())

        tab = np.array([[c_0, n_0 - c_0], [c_1, n_1 - c_1]], dtype=int)
        if c_tot == 0 or c_tot == n_tot:
            chi2_val, p_chi2, min_exp, p_fisher = 0.0, 1.0, 0.0, 1.0
        else:
            chi2_val, p_chi2, _, expected = stats.chi2_contingency(tab, correction=False)
            min_exp = float(expected.min())
            _, p_fisher = stats.fisher_exact(tab, alternative="two-sided")

        if min_exp < 5.0:
            unw_test = "Fisher's exact test (min expected cell < 5)"
            unw_p = float(p_fisher)
            unw_stat = None
        else:
            unw_test = "Pearson chi-square test"
            unw_p = float(p_chi2)
            unw_stat = float(chi2_val)

        sw_tot = survey_domain_proportion(df_tmp, ind)
        sw_0 = survey_domain_proportion(df_tmp, ind, domain_mask=mask_0)
        sw_1 = survey_domain_proportion(df_tmp, ind, domain_mask=mask_1)
        rs = (
            survey_rao_scott_2nd_order(df_tmp, df_tmp["ODD_CP"], ind)
            if 0 < c_tot < n_tot
            else {
                "f_stat_second_order": np.nan,
                "df_num": np.nan,
                "df_den": np.nan,
                "p_value": 1.0,
                "has_zero_observed_cell_boundary": True,
            }
        )

        table1_rows.append(
            {
                "variable_code": var_code,
                "label": label,
                "type": "binary",
                "counts": {"total": c_tot, "no_odd": c_0, "odd": c_1},
                "min_expected_cell_count": min_exp,
                "unweighted_total": f"{c_tot:,} ({100.0 * c_tot / n_tot:.1f}%)",
                "unweighted_no_odd": f"{c_0:,} ({100.0 * c_0 / n_0:.1f}%)",
                "unweighted_odd": f"{c_1:,} ({100.0 * c_1 / n_1:.1f}%)",
                "unweighted_test": unw_test,
                "unweighted_stat": unw_stat,
                "unweighted_p": unw_p,
                "unweighted_pearson_chi2": float(chi2_val),
                "unweighted_pearson_p": float(p_chi2),
                "unweighted_fisher_exact_p": float(p_fisher),
                "weighted_total_pct": sw_tot["weighted_pct"],
                "weighted_total_ci": [sw_tot["ci_low_pct"], sw_tot["ci_high_pct"]],
                "weighted_no_odd_pct": sw_0["weighted_pct"],
                "weighted_no_odd_ci": [sw_0["ci_low_pct"], sw_0["ci_high_pct"]],
                "weighted_odd_pct": sw_1["weighted_pct"],
                "weighted_odd_ci": [sw_1["ci_low_pct"], sw_1["ci_high_pct"]],
                "weighted_test": (
                    "Rao-Scott second-order F test (zero-cell boundary in ODD noted)"
                    if rs["has_zero_observed_cell_boundary"]
                    else "Rao-Scott second-order F test"
                ),
                "weighted_F": rs["f_stat_second_order"],
                "weighted_df_num": rs["df_num"],
                "weighted_df_den": rs["df_den"],
                "weighted_p": rs["p_value"],
                "has_zero_observed_cell_boundary": rs["has_zero_observed_cell_boundary"],
            }
        )

    _add_cont("psu_total", "Problematic smartphone use (SAS-SV, 10-60)", "psu_total")
    _add_bin("psu_clinical_high", "Clinical high-risk PSU (male >=31, female >=33)", df_tmp["psu_clinical_high"] == 1)
    _add_bin("edu_scr_3h", "Educational screen time >=3 h/day", df_tmp["edu_scr_3h"] == 1)
    _add_bin("game_scr_3h", "Gaming screen time >=3 h/day", df_tmp["game_scr_3h"] == 1)
    _add_bin("video_scr_3h", "Video/streaming screen time >=3 h/day", df_tmp["video_scr_3h"] == 1)
    _add_bin("sns_scr_3h", "Social networking (SNS) screen time >=3 h/day", df_tmp["sns_scr_3h"] == 1)
    _add_bin("sch_vic", "Offline school violence victimization", df_tmp["sch_vic"] == 1)
    _add_bin("sch_perp", "Offline school violence perpetration", df_tmp["sch_perp"] == 1)
    _add_bin("cyb_vic", "Cyberbullying victimization", df_tmp["cyb_vic"] == 1)
    _add_bin("cyb_perp", "Cyberbullying perpetration", df_tmp["cyb_perp"] == 1)
    _add_bin("parent_edu_college", "Parental highest education: college or higher", df_tmp["parent_edu_college"] == 1)
    _add_bin("parent_edu_highschool_or_less", "Parental highest education: high school or lower", df_tmp["parent_edu_college"] == 0)
    _add_bin("parent_edu_missing", "Parental highest education: unknown/missing", df_tmp["parent_edu_college"].isna())
    _add_bin("sex_female", "Female sex", df_tmp["sex_female"] == 1)
    _add_cont("age", "Age (years)", "age")
    _add_cont("income_100m", "Monthly household income (1,000,000 KRW)", "income_100m")
    _add_bin("acad_decline", "Recent academic performance decline", df_tmp["acad_decline"] == 1)
    _add_cont("acad_grade", "Academic achievement tier (1 = top to 5 = bottom)", "acad_grade")

    cc_mask_b = df_tmp["parent_edu_college"].notna().to_numpy()
    rs_paredu_cc_2lvl = survey_rao_scott_2nd_order(
        df_tmp, df_tmp["ODD_CP"], df_tmp["parent_edu_college"], domain_mask=cc_mask_b
    )
    par_3lvl = df_tmp["parent_edu_college"].fillna(2).astype(int)
    rs_paredu_full_3lvl = survey_rao_scott_2nd_order(df_tmp, df_tmp["ODD_CP"], par_3lvl)
    tab_cc_2x2 = np.array(
        [
            [
                int(((df_tmp["ODD_CP"] == 0) & (df_tmp["parent_edu_college"] == 0)).sum()),
                int(((df_tmp["ODD_CP"] == 0) & (df_tmp["parent_edu_college"] == 1)).sum()),
            ],
            [
                int(((df_tmp["ODD_CP"] == 1) & (df_tmp["parent_edu_college"] == 0)).sum()),
                int(((df_tmp["ODD_CP"] == 1) & (df_tmp["parent_edu_college"] == 1)).sum()),
            ],
        ],
        dtype=int,
    )
    chi2_cc2, p_cc2, _, _ = stats.chi2_contingency(tab_cc_2x2, correction=False)

    tab_edu4 = pd.crosstab(df_tmp["ODD_CP"], df_tmp["edu_scr_4lvl"]).to_numpy()
    chi2_edu4, p_edu4, _, exp_edu4 = stats.chi2_contingency(tab_edu4, correction=False)
    rs_edu4 = survey_rao_scott_2nd_order(df_tmp, df_tmp["ODD_CP"], df_tmp["edu_scr_4lvl"])

    return {
        "strobe_flow": {
            "total_nmhsk_ca_2022_N": n_all,
            "excluded_children_6_11_UserType1_n": n_child,
            "analytic_adolescents_12_17_UserType2_N": n_adol,
            "complete_case_parametric_N": int(cc_mask_b.sum()),
            "missing_combined_parental_edu_excluded_n": int(neither_rec.sum()),
            "missing_combined_parental_edu_by_odd_status": {
                "non_odd_controls": miss_in_ctrl,
                "odd_cases": miss_in_odd,
                "raw_F4_breakdown_in_missing": raw_f4_in_missing,
            },
        },
        "exact_denominators": {
            "pure_odd_conduct_disorder_audit": {
                "full_cohort": {
                    "N_total": n_adol,
                    "CD_lifetime_total": cd_total_full,
                    "CD_in_ODD_cases": cd_in_odd_full,
                    "CD_in_nonODD_controls": cd_in_ctrl_full,
                    "pure_sample_excluding_CD_N": pure_n_full,
                    "pure_ODD_cases": pure_odd_full,
                    "pure_nonODD_controls": pure_ctrl_full,
                },
                "complete_case_cohort": {
                    "N_total": int(cc_mask_b.sum()),
                    "CD_lifetime_total": cd_total_cc,
                    "CD_in_ODD_cases": cd_in_odd_cc,
                    "CD_in_nonODD_controls": cd_in_ctrl_cc,
                    "pure_sample_excluding_CD_N": pure_n_cc,
                    "pure_ODD_cases": pure_odd_cc,
                    "pure_nonODD_controls": pure_ctrl_cc,
                },
            },
            "parental_education_denominators": {
                "paternal_valid_N": int(f_val.notna().sum()),
                "paternal_missing_n": int(f_val.isna().sum()),
                "maternal_valid_N": int(m_val.notna().sum()),
                "maternal_missing_n": int(m_val.isna().sum()),
                "two_parent_both_recorded_N": int(both_rec.sum()),
                "two_parent_both_recorded_ODD": int(df.loc[both_rec, "ODD_CP"].sum()),
                "mother_only_recorded_n": int(mom_only.sum()),
                "father_only_recorded_n": int(dad_only.sum()),
                "neither_recorded_n": int(neither_rec.sum()),
            },
        },
        "survey_weighted_prevalence": {
            "design": {
                "weight": "wt_s",
                "n_strata": prev_lifetime["n_strata"],
                "n_survey_clusters": prev_lifetime["n_survey_clusters"],
                "design_df": prev_lifetime["design_df"],
                "ci_method": f"logit-transformed t({prev_lifetime['design_df']})",
            },
            "lifetime_ODD_CP": prev_lifetime,
            "current_active_ODD_C": prev_current,
            "past_only_remitted_ODD": prev_past_only,
        },
        "table1_unweighted_and_survey_weighted": table1_rows,
        "table1_omnibus_categorical_checks": {
            "parental_edu_complete_case_2x2": {
                "pearson_chi2": float(chi2_cc2),
                "pearson_p": float(p_cc2),
                "rao_scott_2nd_order": rs_paredu_cc_2lvl,
            },
            "parental_edu_3cat_with_missing": rs_paredu_full_3lvl,
            "edu_scr_4lvl_2x4": {
                "min_expected_cell": float(exp_edu4.min()),
                "pearson_chi2": float(chi2_edu4),
                "pearson_p": float(p_edu4),
                "rao_scott_2nd_order": rs_edu4,
            },
        },
    }


# =============================================================================
# Block 2: Co-Primary Current Active ODD vs Clean Never-ODD & Main Table 4 Models
# =============================================================================

def run_block2_coprimary_and_main_models(
    df: pd.DataFrame,
    enforce_exact_n3382: bool = True,
) -> dict[str, Any]:
    print("[Block 2] Fitting Lifetime ODD & Co-Primary Current Active ODD vs Clean Never-ODD models...")
    df_full = df.copy()
    df_full["ODD_past_only"] = ((df_full["ODD_CP"] == 1) & (df_full["ODD_C"] == 0)).astype(int)

    dom_cc_lifetime = df_full["parent_edu_college"].notna()
    dom_cc_current_clean = df_full["parent_edu_college"].notna() & (df_full["ODD_past_only"] == 0)

    cc_life = df_full.loc[dom_cc_lifetime].copy().reset_index(drop=True)
    cc_life["parent_edu_college"] = cc_life["parent_edu_college"].astype(int)
    cc_curr = df_full.loc[dom_cc_current_clean].copy().reset_index(drop=True)
    cc_curr["parent_edu_college"] = cc_curr["parent_edu_college"].astype(int)

    if enforce_exact_n3382:
        assert len(cc_life) == 3355 and int(cc_life["ODD_CP"].sum()) == 177
        assert len(cc_curr) == 3293 and int(cc_curr["ODD_C"].sum()) == 115 and int((cc_curr["ODD_CP"] == 0).sum()) == 3178

    rhs_specs = {
        "M1_7var": "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
        "M1_8var_cyb": "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic + cyb_vic",
        "M1_base_noinc_acad": "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic",
        "M1_base_inc_acad": "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic",
        "M1_base_inc_acad_cyb": "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic",
        "M2_noinc": (
            "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        "M2_inc": (
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        "M2_inc_cyb": (
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        "M2_inc_cyb_int4": (
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic + edu_scr_3h:cyb_vic"
        ),
    }

    lifetime_models: dict[str, Any] = {}
    lifetime_res_objs: dict[str, Any] = {}
    for s_key, rhs in rhs_specs.items():
        fml = f"ODD_CP ~ {rhs}"
        res = smf.logit(fml, data=cc_life).fit(disp=False)
        lifetime_res_objs[s_key] = res
        lifetime_models[f"L_{s_key}"] = extract_logit_full_summary(res, cc_life, fml)

    for m2_k, base_k, df_lrt in [
        ("M2_noinc", "M1_base_noinc_acad", 3),
        ("M2_inc", "M1_base_inc_acad", 3),
        ("M2_inc_cyb", "M1_base_inc_acad_cyb", 3),
        ("M2_inc_cyb_int4", "M2_inc_cyb", 1),
    ]:
        c2 = float(2.0 * (lifetime_res_objs[m2_k].llf - lifetime_res_objs[base_k].llf))
        lifetime_models[f"L_{m2_k}"]["nested_interaction_LRT"] = {
            "vs_base": f"L_{base_k}",
            "df": df_lrt,
            "chi2": c2,
            "p": float(stats.chi2.sf(max(0.0, c2), df=df_lrt)),
        }

    current_models: dict[str, Any] = {}
    current_res_objs: dict[str, Any] = {}
    for s_key, rhs in rhs_specs.items():
        fml = f"ODD_C ~ {rhs}"
        res = smf.logit(fml, data=cc_curr).fit(disp=False)
        current_res_objs[s_key] = res
        current_models[f"C_{s_key}"] = extract_logit_full_summary(res, cc_curr, fml)

    for m2_k, base_k, df_lrt in [
        ("M2_noinc", "M1_base_noinc_acad", 3),
        ("M2_inc", "M1_base_inc_acad", 3),
        ("M2_inc_cyb", "M1_base_inc_acad_cyb", 3),
        ("M2_inc_cyb_int4", "M2_inc_cyb", 1),
    ]:
        c2 = float(2.0 * (current_res_objs[m2_k].llf - current_res_objs[base_k].llf))
        current_models[f"C_{m2_k}"]["nested_interaction_LRT"] = {
            "vs_base": f"C_{base_k}",
            "df": df_lrt,
            "chi2": c2,
            "p": float(stats.chi2.sf(max(0.0, c2), df=df_lrt)),
        }

    df_sw = df_full.copy()
    df_sw["parent_edu_college"] = df_sw["parent_edu_college"].fillna(0).astype(int)

    survey_models: dict[str, Any] = {}
    for sw_name, dom_m, y_col, rhs_k in [
        ("Survey_L_M1_7var", dom_cc_lifetime, "ODD_CP", "M1_7var"),
        ("Survey_L_M1_8var_cyb", dom_cc_lifetime, "ODD_CP", "M1_8var_cyb"),
        ("Survey_L_M2_noinc", dom_cc_lifetime, "ODD_CP", "M2_noinc"),
        ("Survey_L_M2_inc", dom_cc_lifetime, "ODD_CP", "M2_inc"),
        ("Survey_L_M2_inc_cyb", dom_cc_lifetime, "ODD_CP", "M2_inc_cyb"),
        ("Survey_C_M1_7var", dom_cc_current_clean, "ODD_C", "M1_7var"),
        ("Survey_C_M1_8var_cyb", dom_cc_current_clean, "ODD_C", "M1_8var_cyb"),
        ("Survey_C_M2_noinc", dom_cc_current_clean, "ODD_C", "M2_noinc"),
        ("Survey_C_M2_inc", dom_cc_current_clean, "ODD_C", "M2_inc"),
        ("Survey_C_M2_inc_cyb", dom_cc_current_clean, "ODD_C", "M2_inc_cyb"),
    ]:
        sw_fit = fit_survey_domain_logistic(
            df_full=df_sw,
            domain_mask=dom_m,
            formula_rhs=rhs_specs[rhs_k],
            outcome_col=y_col,
        )
        survey_models[sw_name] = {k: v for k, v in sw_fit.items() if k != "_internal"}

    return {
        "lifetime_ODD_unweighted": lifetime_models,
        "coprimary_current_active_ODD_vs_clean_never_unweighted": current_models,
        "survey_weighted_taylor_domain_models": survey_models,
    }


# =============================================================================
# Block 3: Formal Heterogeneity Tests (Multinomial & Paternal vs Maternal)
# =============================================================================

def _mnlogit_wald_contrasts(res_mn: Any, terms_to_test: list[str]) -> dict[str, Any]:
    """Compute exact Wald heterogeneity contrasts `H0: beta_current (cat 1) - beta_past (cat 2) = 0`."""
    params = res_mn.params
    cov = res_mn.cov_params()

    single_tests: dict[str, Any] = {}
    for term in terms_to_test:
        b_cur = float(params.loc[term, 0])
        b_pst = float(params.loc[term, 1])
        se_cur = float(math.sqrt(cov.loc[("1", term), ("1", term)]))
        se_pst = float(math.sqrt(cov.loc[("2", term), ("2", term)]))
        diff = b_cur - b_pst
        var_diff = float(
            cov.loc[("1", term), ("1", term)]
            + cov.loc[("2", term), ("2", term)]
            - 2.0 * cov.loc[("1", term), ("2", term)]
        )
        se_diff = float(math.sqrt(max(0.0, var_diff)))
        z_val = diff / se_diff if se_diff > 0 else 0.0
        chi2_1 = z_val ** 2
        p_het = float(2.0 * stats.norm.sf(abs(z_val)))
        zcrit = 1.959963984540054
        single_tests[term] = {
            "current_beta": b_cur,
            "current_OR_or_ROR": float(math.exp(b_cur)),
            "current_ci_low": float(math.exp(b_cur - zcrit * se_cur)),
            "current_ci_high": float(math.exp(b_cur + zcrit * se_cur)),
            "current_p": float(2.0 * stats.norm.sf(abs(b_cur / se_cur))),
            "past_beta": b_pst,
            "past_OR_or_ROR": float(math.exp(b_pst)),
            "past_ci_low": float(math.exp(b_pst - zcrit * se_pst)),
            "past_ci_high": float(math.exp(b_pst + zcrit * se_pst)),
            "past_p": float(2.0 * stats.norm.sf(abs(b_pst / se_pst))),
            "diff_beta_current_minus_past": diff,
            "se_diff": se_diff,
            "ratio_current_over_past": float(math.exp(diff)),
            "ratio_ci_low": float(math.exp(diff - zcrit * se_diff)),
            "ratio_ci_high": float(math.exp(diff + zcrit * se_diff)),
            "z": z_val,
            "chi2_df1": chi2_1,
            "p_het": p_het,
        }

    int3 = ["edu_scr_3h:parent_edu_college", "edu_scr_3h:acad_decline", "edu_scr_3h:sch_vic"]
    d_vec = np.array([float(params.loc[t, 0] - params.loc[t, 1]) for t in int3], dtype=float)
    V_3 = np.zeros((3, 3), dtype=float)
    for a, ta in enumerate(int3):
        for b, tb in enumerate(int3):
            V_3[a, b] = float(
                cov.loc[("1", ta), ("1", tb)]
                + cov.loc[("2", ta), ("2", tb)]
                - cov.loc[("1", ta), ("2", tb)]
                - cov.loc[("2", ta), ("1", tb)]
            )
    chi2_3 = float(d_vec.T @ np.linalg.inv(V_3) @ d_vec)
    p_het_3 = float(stats.chi2.sf(max(0.0, chi2_3), df=3))

    return {
        "contrasts": single_tests,
        "joint_3df_interactions_heterogeneity": {
            "terms": int3,
            "chi2_df3": chi2_3,
            "df": 3,
            "p_het": p_het_3,
        },
    }


def run_block3_heterogeneity_tests(
    df: pd.DataFrame,
    enforce_exact_n3382: bool = True,
) -> dict[str, Any]:
    print("[Block 3] Running Formal Multinomial (Current vs Past-Only ODD) & Paternal vs Maternal Heterogeneity Tests...")
    cc = df.loc[df["parent_edu_college"].notna()].copy().reset_index(drop=True)
    cc["parent_edu_college"] = cc["parent_edu_college"].astype(int)
    cc["odd_3cat"] = np.where(cc["ODD_C"] == 1, 1, np.where(cc["ODD_CP"] == 1, 2, 0))
    if enforce_exact_n3382:
        assert cc["odd_3cat"].value_counts().to_dict() == {0: 3178, 1: 115, 2: 62}

    mn_specs = {
        "MNLogit_10df_noinc": (
            "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        "MNLogit_11df_inc": (
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
        "MNLogit_12df_inc_cyb": (
            "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        ),
    }

    focal_terms = [
        "edu_scr_3h:parent_edu_college",
        "edu_scr_3h:acad_decline",
        "edu_scr_3h:sch_vic",
        "psu_z",
        "edu_scr_3h",
        "parent_edu_college",
        "acad_decline",
        "sch_vic",
    ]

    mn_results: dict[str, Any] = {}
    for m_key, rhs in mn_specs.items():
        X_mn = patsy.dmatrix(rhs, cc, return_type="dataframe")
        mod_mn = sm.MNLogit(cc["odd_3cat"], X_mn)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res_iid = mod_mn.fit(method="newton", maxiter=200, disp=False)
                res_clu = mod_mn.fit(
                    method="newton",
                    maxiter=200,
                    disp=False,
                    cov_type="cluster",
                    cov_kwds={"groups": cc["cluster"].to_numpy()},
                )
            except Exception:
                res_iid = mod_mn.fit(method="bfgs", maxiter=300, disp=False)
                res_clu = mod_mn.fit(
                    method="bfgs",
                    maxiter=300,
                    disp=False,
                    cov_type="cluster",
                    cov_kwds={"groups": cc["cluster"].to_numpy()},
                )
        terms_avail = [t for t in focal_terms if t in X_mn.columns]
        if "cyb_vic" in X_mn.columns:
            terms_avail.append("cyb_vic")
        mn_results[m_key] = {
            "nobs": int(res_iid.nobs),
            "category_counts": {
                "0_Never_ODD": int((cc["odd_3cat"] == 0).sum()),
                "1_Current_Active_ODD": int((cc["odd_3cat"] == 1).sum()),
                "2_Past_Only_Remitted_ODD": int((cc["odd_3cat"] == 2).sum()),
            },
            "df_per_equation": int(X_mn.shape[1] - 1),
            "AIC": float(res_iid.aic),
            "llf": float(res_iid.llf),
            "mle_iid_covariance": _mnlogit_wald_contrasts(res_iid, terms_avail),
            "survey_cluster_robust_covariance": _mnlogit_wald_contrasts(res_clu, terms_avail),
        }

    tp = df.loc[df["father_edu_college"].notna() & df["mother_edu_college"].notna()].copy().reset_index(drop=True)
    tp["pat_col"] = tp["father_edu_college"].astype(int)
    tp["mat_col"] = tp["mother_edu_college"].astype(int)
    tp["ODD_past_only"] = ((tp["ODD_CP"] == 1) & (tp["ODD_C"] == 0)).astype(int)
    if enforce_exact_n3382:
        assert len(tp) == 3117

    def _fit_joint_two_parent(sub_df: pd.DataFrame, y_col: str, add_cyb: bool = False) -> dict[str, Any]:
        cyb_str = " + cyb_vic" if add_cyb else ""
        fml = (
            f"{y_col} ~ age + sex_female + income_100m + psu_z + edu_scr_3h + acad_decline + sch_vic{cyb_str} "
            "+ pat_col + mat_col + edu_scr_3h:pat_col + edu_scr_3h:mat_col + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        )
        res_iid = smf.logit(fml, data=sub_df).fit(disp=False)
        res_clu = smf.logit(fml, data=sub_df).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": sub_df["cluster"].to_numpy()}
        )
        out_covs: dict[str, Any] = {}
        for cname, r_obj in [("iid", res_iid), ("survey_cluster_robust", res_clu)]:
            b_pat = float(r_obj.params["edu_scr_3h:pat_col"])
            b_mat = float(r_obj.params["edu_scr_3h:mat_col"])
            se_pat = float(r_obj.bse["edu_scr_3h:pat_col"])
            se_mat = float(r_obj.bse["edu_scr_3h:mat_col"])
            V = r_obj.cov_params()
            diff = b_pat - b_mat
            var_d = float(
                V.loc["edu_scr_3h:pat_col", "edu_scr_3h:pat_col"]
                + V.loc["edu_scr_3h:mat_col", "edu_scr_3h:mat_col"]
                - 2.0 * V.loc["edu_scr_3h:pat_col", "edu_scr_3h:mat_col"]
            )
            se_d = float(math.sqrt(max(0.0, var_d)))
            z_d = diff / se_d if se_d > 0 else 0.0
            p_het = float(2.0 * stats.norm.sf(abs(z_d)))
            zcrit = 1.959963984540054
            out_covs[cname] = {
                "pat_col_main_aor": float(math.exp(r_obj.params["pat_col"])),
                "pat_col_main_p": float(r_obj.pvalues["pat_col"]),
                "mat_col_main_aor": float(math.exp(r_obj.params["mat_col"])),
                "mat_col_main_p": float(r_obj.pvalues["mat_col"]),
                "edu_x_pat_col_ROR": float(math.exp(b_pat)),
                "edu_x_pat_col_ci": [float(math.exp(b_pat - zcrit * se_pat)), float(math.exp(b_pat + zcrit * se_pat))],
                "edu_x_pat_col_p": float(r_obj.pvalues["edu_scr_3h:pat_col"]),
                "edu_x_mat_col_ROR": float(math.exp(b_mat)),
                "edu_x_mat_col_ci": [float(math.exp(b_mat - zcrit * se_mat)), float(math.exp(b_mat + zcrit * se_mat))],
                "edu_x_mat_col_p": float(r_obj.pvalues["edu_scr_3h:mat_col"]),
                "diff_beta_pat_minus_mat": diff,
                "se_diff": se_d,
                "ratio_of_RORs_pat_over_mat": float(math.exp(diff)),
                "ratio_ci": [float(math.exp(diff - zcrit * se_d)), float(math.exp(diff + zcrit * se_d))],
                "z": z_d,
                "chi2_df1": z_d ** 2,
                "p_het": p_het,
            }
        return {
            "nobs": int(len(sub_df)),
            "events": int(sub_df[y_col].sum()),
            "formula": fml,
            **out_covs,
        }

    joint_two_parent_lifetime = _fit_joint_two_parent(tp, "ODD_CP", add_cyb=False)
    joint_two_parent_lifetime_cyb = _fit_joint_two_parent(tp, "ODD_CP", add_cyb=True)
    tp_curr = tp.loc[tp["ODD_past_only"] == 0].copy().reset_index(drop=True)
    joint_two_parent_current = _fit_joint_two_parent(tp_curr, "ODD_C", add_cyb=True)

    sep_pat = smf.logit(
        "ODD_CP ~ age + sex_female + income_100m + psu_z + edu_scr_3h + acad_decline + sch_vic + pat_col "
        "+ edu_scr_3h:pat_col + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic",
        data=tp,
    ).fit(disp=False)
    sep_mat = smf.logit(
        "ODD_CP ~ age + sex_female + income_100m + psu_z + edu_scr_3h + acad_decline + sch_vic + mat_col "
        "+ edu_scr_3h:mat_col + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic",
        data=tp,
    ).fit(disp=False)

    def _fit_stacked_dyad(df_source: pd.DataFrame, label: str) -> dict[str, Any]:
        p_rows = df_source.loc[df_source["father_edu_college"].notna()].copy()
        p_rows["parent_college"] = p_rows["father_edu_college"].astype(int)
        p_rows["parent_sex_father"] = 1

        m_rows = df_source.loc[df_source["mother_edu_college"].notna()].copy()
        m_rows["parent_college"] = m_rows["mother_edu_college"].astype(int)
        m_rows["parent_sex_father"] = 0

        stk = pd.concat([p_rows, m_rows], ignore_index=True)

        fml_sat = (
            "ODD_CP ~ (age + sex_female + income_100m + psu_z + edu_scr_3h + acad_decline + sch_vic "
            "+ parent_college + edu_scr_3h:parent_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic) * parent_sex_father"
        )
        fml_common = (
            "ODD_CP ~ age + sex_female + income_100m + psu_z + acad_decline + sch_vic "
            "+ edu_scr_3h:acad_decline + edu_scr_3h:sch_vic + edu_scr_3h * parent_college * parent_sex_father"
        )

        out_stk: dict[str, Any] = {
            "dataset": label,
            "n_rows": int(len(stk)),
            "n_father_rows": int(len(p_rows)),
            "n_mother_rows": int(len(m_rows)),
        }
        term3 = "edu_scr_3h:parent_college:parent_sex_father"
        zcrit = 1.959963984540054
        for m_lbl, fml in [("fully_interacted_dyad", fml_sat), ("common_confounder_dyad", fml_common)]:
            r_id = smf.logit(fml, data=stk).fit(disp=False, cov_type="cluster", cov_kwds={"groups": stk["ID"].to_numpy()})
            r_cl = smf.logit(fml, data=stk).fit(disp=False, cov_type="cluster", cov_kwds={"groups": stk["cluster"].to_numpy()})
            gee_id = smf.gee(
                fml,
                groups="ID",
                data=stk,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            ).fit()
            out_stk[m_lbl] = {}
            for c_lbl, robj in [
                ("cluster_participant_ID", r_id),
                ("cluster_survey_cluster", r_cl),
                ("GEE_exchangeable_ID", gee_id),
            ]:
                b3 = float(robj.params[term3])
                se3 = float(robj.bse[term3])
                z3 = float(b3 / se3)
                p3 = float(2.0 * stats.norm.sf(abs(z3)))
                b_m = float(robj.params["edu_scr_3h:parent_college"])
                b_f = b_m + b3
                out_stk[m_lbl][c_lbl] = {
                    "maternal_ROR": float(math.exp(b_m)),
                    "paternal_ROR": float(math.exp(b_f)),
                    "three_way_diff_beta": b3,
                    "three_way_se": se3,
                    "ratio_of_RORs_father_over_mother": float(math.exp(b3)),
                    "ratio_ci": [float(math.exp(b3 - zcrit * se3)), float(math.exp(b3 + zcrit * se3))],
                    "z": z3,
                    "p_het": p3,
                }
        return out_stk

    stacked_all_available = _fit_stacked_dyad(df, "All available paternal + maternal dyad rows")
    stacked_complete_twoparent = _fit_stacked_dyad(tp, "Complete two-parent subset dyad rows")

    return {
        "multinomial_current_vs_past_ODD": mn_results,
        "paternal_vs_maternal_college_heterogeneity": {
            "two_parent_complete_subset": {
                "separate_marginal_models": {
                    "paternal_only_ROR": float(math.exp(sep_pat.params["edu_scr_3h:pat_col"])),
                    "paternal_only_p": float(sep_pat.pvalues["edu_scr_3h:pat_col"]),
                    "maternal_only_ROR": float(math.exp(sep_mat.params["edu_scr_3h:mat_col"])),
                    "maternal_only_p": float(sep_mat.pvalues["edu_scr_3h:mat_col"]),
                    "pat_mat_college_phi_corr": float(np.corrcoef(tp["pat_col"], tp["mat_col"])[0, 1]),
                },
                "joint_mutually_adjusted_lifetime_ODD": joint_two_parent_lifetime,
                "joint_mutually_adjusted_lifetime_ODD_with_cyb": joint_two_parent_lifetime_cyb,
                "joint_mutually_adjusted_current_ODD_with_cyb": joint_two_parent_current,
            },
            "stacked_parent_dyad_3way_interaction": {
                "all_available_rows": stacked_all_available,
                "complete_two_parent_rows": stacked_complete_twoparent,
            },
        },
    }


# =============================================================================
# Block 4: Complete Cell Counts, Stratum-Specific aORs, Additive RERI, & G-Comp RDs
# =============================================================================

def gcomp_prob_and_rd_unweighted(
    res: Any,
    df_sub: pd.DataFrame,
    fixed_mod_assignments: dict[str, Any],
    exposure_col: str = "edu_scr_3h",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute unweighted G-computation standardized absolute risks `Pr[Y=1 | edu=1, M=m]`, `Pr[Y=1 | edu=0, M=m]`,
    and Absolute Risk Difference `RD = Pr_1 - Pr_0` (percentage points), with analytical Delta-method SE/95% CI/p
    and outcome-stratified bootstrap 95% CI."""
    design_info = res.model.data.orig_exog.design_info
    y_col = res.model.endog_names

    df_0 = df_sub.copy()
    df_1 = df_sub.copy()
    for k, v in fixed_mod_assignments.items():
        df_0[k] = v
        df_1[k] = v
    df_0[exposure_col] = 0
    df_1[exposure_col] = 1

    X0 = patsy.build_design_matrices([design_info], df_0, return_type="dataframe")[0].to_numpy(dtype=float)
    X1 = patsy.build_design_matrices([design_info], df_1, return_type="dataframe")[0].to_numpy(dtype=float)
    X_obs = patsy.build_design_matrices([design_info], df_sub, return_type="dataframe")[0].to_numpy(dtype=float)
    y_obs = df_sub[y_col].to_numpy(dtype=float)

    beta = res.params.to_numpy(dtype=float)
    V = res.cov_params().to_numpy(dtype=float)

    p0_i = expit(X0 @ beta)
    p1_i = expit(X1 @ beta)
    p0 = float(np.mean(p0_i))
    p1 = float(np.mean(p1_i))
    rd = p1 - p0

    g0 = np.mean((p0_i * (1.0 - p0_i))[:, None] * X0, axis=0)
    g1 = np.mean((p1_i * (1.0 - p1_i))[:, None] * X1, axis=0)
    g_rd = g1 - g0

    se_p0 = float(math.sqrt(max(0.0, float(g0 @ V @ g0))))
    se_p1 = float(math.sqrt(max(0.0, float(g1 @ V @ g1))))
    se_rd = float(math.sqrt(max(0.0, float(g_rd @ V @ g_rd))))

    zcrit = 1.959963984540054
    lam0, se_lam0 = float(logit(p0)), se_p0 / (p0 * (1.0 - p0))
    lam1, se_lam1 = float(logit(p1)), se_p1 / (p1 * (1.0 - p1))

    z_rd = rd / se_rd if se_rd > 0 else 0.0
    p_rd_delta = float(2.0 * stats.norm.sf(abs(z_rd)))

    boot_rd: list[float] = []
    boot_p0: list[float] = []
    boot_p1: list[float] = []
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        pos_idx = np.flatnonzero(y_obs == 1)
        neg_idx = np.flatnonzero(y_obs == 0)
        attempts = 0
        while len(boot_rd) < n_boot and attempts < n_boot * 3:
            attempts += 1
            b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            b_idx = np.concatenate([b_pos, b_neg])
            yb = y_obs[b_idx]
            Xb = X_obs[b_idx]
            try:
                bb, _, _, conv = fit_logit_matrix(yb, Xb)
                if not conv or not np.all(np.isfinite(bb)):
                    continue
                bp0 = float(np.mean(expit(X0[b_idx] @ bb)))
                bp1 = float(np.mean(expit(X1[b_idx] @ bb)))
                boot_p0.append(100.0 * bp0)
                boot_p1.append(100.0 * bp1)
                boot_rd.append(100.0 * (bp1 - bp0))
            except Exception:
                continue

    if boot_rd:
        rd_arr = np.asarray(boot_rd, dtype=float)
        p_boot_emp = max(2.0 * min(float(np.mean(rd_arr <= 0.0)), float(np.mean(rd_arr >= 0.0))), 1.0 / len(rd_arr))
        ci_p0_boot = [float(np.percentile(boot_p0, 2.5)), float(np.percentile(boot_p0, 97.5))]
        ci_p1_boot = [float(np.percentile(boot_p1, 2.5)), float(np.percentile(boot_p1, 97.5))]
        ci_rd_boot = [float(np.percentile(rd_arr, 2.5)), float(np.percentile(rd_arr, 97.5))]
    else:
        p_boot_emp = p_rd_delta
        ci_p0_boot = [100.0 * float(expit(lam0 - zcrit * se_lam0)), 100.0 * float(expit(lam0 + zcrit * se_lam0))]
        ci_p1_boot = [100.0 * float(expit(lam1 - zcrit * se_lam1)), 100.0 * float(expit(lam1 + zcrit * se_lam1))]
        ci_rd_boot = [100.0 * (rd - zcrit * se_rd), 100.0 * (rd + zcrit * se_rd)]

    return {
        "risk_lt3h_pct": 100.0 * p0,
        "risk_lt3h_ci_delta_pct": [100.0 * float(expit(lam0 - zcrit * se_lam0)), 100.0 * float(expit(lam0 + zcrit * se_lam0))],
        "risk_lt3h_ci_boot_pct": ci_p0_boot,
        "risk_ge3h_pct": 100.0 * p1,
        "risk_ge3h_ci_delta_pct": [100.0 * float(expit(lam1 - zcrit * se_lam1)), 100.0 * float(expit(lam1 + zcrit * se_lam1))],
        "risk_ge3h_ci_boot_pct": ci_p1_boot,
        "RD_pct_points": 100.0 * rd,
        "RD_se_delta_pct_points": 100.0 * se_rd,
        "RD_ci_delta_pct_points": [100.0 * (rd - zcrit * se_rd), 100.0 * (rd + zcrit * se_rd)],
        "RD_z_delta": z_rd,
        "RD_p_delta": p_rd_delta,
        "RD_ci_boot_pct_points": ci_rd_boot,
        "RD_p_boot_emp": p_boot_emp,
        "n_boot_completed": len(boot_rd),
    }


def gcomp_prob_and_rd_survey(
    sw_fit: dict[str, Any],
    fixed_mod_assignments: dict[str, Any],
    exposure_col: str = "edu_scr_3h",
    weight_col: str = "wt_s",
) -> dict[str, Any]:
    """Survey-weighted G-computation standardized absolute risks and Risk Difference (`RD` in percentage points)."""
    internal = sw_fit["_internal"]
    design_info = internal["design_info"]
    df_dom = internal["df_dom"]
    beta = internal["beta"]
    V = internal["cov"]
    df_des = sw_fit["design_df"]
    tcrit = float(stats.t.ppf(0.975, df=df_des))

    w = df_dom[weight_col].to_numpy(dtype=float)
    w_norm = w / float(w.sum())

    df_0 = df_dom.copy()
    df_1 = df_dom.copy()
    for k, v in fixed_mod_assignments.items():
        df_0[k] = v
        df_1[k] = v
    df_0[exposure_col] = 0
    df_1[exposure_col] = 1

    X0 = patsy.build_design_matrices([design_info], df_0, return_type="dataframe")[0].to_numpy(dtype=float)
    X1 = patsy.build_design_matrices([design_info], df_1, return_type="dataframe")[0].to_numpy(dtype=float)

    p0_i = expit(X0 @ beta)
    p1_i = expit(X1 @ beta)
    p0 = float(np.sum(w_norm * p0_i))
    p1 = float(np.sum(w_norm * p1_i))
    rd = p1 - p0

    g0 = np.sum((w_norm * p0_i * (1.0 - p0_i))[:, None] * X0, axis=0)
    g1 = np.sum((w_norm * p1_i * (1.0 - p1_i))[:, None] * X1, axis=0)
    g_rd = g1 - g0

    se_p0 = float(math.sqrt(max(0.0, float(g0 @ V @ g0))))
    se_p1 = float(math.sqrt(max(0.0, float(g1 @ V @ g1))))
    se_rd = float(math.sqrt(max(0.0, float(g_rd @ V @ g_rd))))

    lam0, se_lam0 = float(logit(p0)), se_p0 / (p0 * (1.0 - p0))
    lam1, se_lam1 = float(logit(p1)), se_p1 / (p1 * (1.0 - p1))
    t_rd = rd / se_rd if se_rd > 0 else 0.0
    p_rd = float(2.0 * stats.t.sf(abs(t_rd), df=df_des))

    return {
        "weighted_risk_lt3h_pct": 100.0 * p0,
        "weighted_risk_lt3h_ci_pct": [100.0 * float(expit(lam0 - tcrit * se_lam0)), 100.0 * float(expit(lam0 + tcrit * se_lam0))],
        "weighted_risk_ge3h_pct": 100.0 * p1,
        "weighted_risk_ge3h_ci_pct": [100.0 * float(expit(lam1 - tcrit * se_lam1)), 100.0 * float(expit(lam1 + tcrit * se_lam1))],
        "weighted_RD_pct_points": 100.0 * rd,
        "weighted_RD_se_pct_points": 100.0 * se_rd,
        "weighted_RD_ci_pct_points": [100.0 * (rd - tcrit * se_rd), 100.0 * (rd + tcrit * se_rd)],
        "weighted_RD_t": t_rd,
        "design_df": df_des,
        "weighted_RD_p": p_rd,
    }


def compute_reri_ap_both_codings(
    res: Any,
    df_sub: pd.DataFrame,
    x_term: str,
    m_term: str,
    xm_term: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute both native-coded RERI/AP (`referent: X=0, M=0`) and Knol & VanderWeele (2011, 2012)
    lowest-risk-cell-referent recoded RERI/AP."""
    names = list(res.params.index)
    ix, im, ixm = names.index(x_term), names.index(m_term), names.index(xm_term)
    sub_idx = [ix, im, ixm]

    beta_full = res.params.to_numpy(dtype=float)
    cov_full = res.cov_params().to_numpy(dtype=float)
    b_sub = beta_full[sub_idx]
    V_sub = cov_full[np.ix_(sub_idx, sub_idx)]

    design_info = res.model.data.orig_exog.design_info
    X_mat = patsy.build_design_matrices([design_info], df_sub, return_type="dataframe")[0].to_numpy(dtype=float)
    y_vec = df_sub[res.model.endog_names].to_numpy(dtype=float)

    boot_b_subs: list[np.ndarray] = []
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        pos_idx = np.flatnonzero(y_vec == 1)
        neg_idx = np.flatnonzero(y_vec == 0)
        attempts = 0
        while len(boot_b_subs) < n_boot and attempts < n_boot * 3:
            attempts += 1
            b_idx = np.concatenate([
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ])
            try:
                bb, _, _, conv = fit_logit_matrix(y_vec[b_idx], X_mat[b_idx])
                if conv and np.all(np.isfinite(bb)) and np.max(np.abs(bb[sub_idx])) < 12.0:
                    boot_b_subs.append(bb[sub_idx])
            except Exception:
                continue

    bx, bm, bxm = float(b_sub[0]), float(b_sub[1]), float(b_sub[2])
    cell_etas = {(0, 0): 0.0, (1, 0): bx, (0, 1): bm, (1, 1): bx + bm + bxm}
    lowest_cell = min(cell_etas, key=cell_etas.get)

    T_map = {
        (0, 0): np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        (0, 1): np.array([[1.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
        (1, 0): np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, -1.0]]),
        (1, 1): np.array([[-1.0, 0.0, -1.0], [0.0, -1.0, -1.0], [0.0, 0.0, 1.0]]),
    }

    def _eval_T(T: np.ndarray, ref_desc: str) -> dict[str, Any]:
        b1, b2, b3 = T @ b_sub
        V = T @ V_sub @ T.T
        or10 = math.exp(b1)
        or01 = math.exp(b2)
        or11 = math.exp(b1 + b2 + b3)
        reri = or11 - or10 - or01 + 1.0
        ap = reri / or11

        g_reri = np.array([or11 - or10, or11 - or01, or11], dtype=float)
        se_reri = float(math.sqrt(max(0.0, float(g_reri @ V @ g_reri))))
        z_reri = reri / se_reri if se_reri > 0 else 0.0
        p_reri = float(2.0 * stats.norm.sf(abs(z_reri)))

        g_ap = np.array([(or01 - 1.0) / or11, (or10 - 1.0) / or11, (or10 + or01 - 1.0) / or11], dtype=float)
        se_ap = float(math.sqrt(max(0.0, float(g_ap @ V @ g_ap))))
        z_ap = ap / se_ap if se_ap > 0 else 0.0
        p_ap = float(2.0 * stats.norm.sf(abs(z_ap)))

        zcrit = 1.959963984540054
        if boot_b_subs:
            br_list, ba_list = [], []
            for bb_s in boot_b_subs:
                bb1, bb2, bb3 = T @ bb_s
                bo10, bo01, bo11 = math.exp(bb1), math.exp(bb2), math.exp(bb1 + bb2 + bb3)
                br = bo11 - bo10 - bo01 + 1.0
                br_list.append(br)
                ba_list.append(br / bo11)
            reri_boot_ci = [float(np.percentile(br_list, 2.5)), float(np.percentile(br_list, 97.5))]
            ap_boot_ci = [float(np.percentile(ba_list, 2.5)), float(np.percentile(ba_list, 97.5))]
        else:
            reri_boot_ci = [reri - zcrit * se_reri, reri + zcrit * se_reri]
            ap_boot_ci = [ap - zcrit * se_ap, ap + zcrit * se_ap]

        return {
            "referent": ref_desc,
            "OR_10_exposure_only": or10,
            "OR_01_modifier_only": or01,
            "OR_11_joint": or11,
            "RERI": reri,
            "RERI_se_delta": se_reri,
            "RERI_ci_delta": [reri - zcrit * se_reri, reri + zcrit * se_reri],
            "RERI_p_delta": p_reri,
            "RERI_ci_boot": reri_boot_ci,
            "AP": ap,
            "AP_se_delta": se_ap,
            "AP_ci_delta": [ap - zcrit * se_ap, ap + zcrit * se_ap],
            "AP_p_delta": p_ap,
            "AP_ci_boot": ap_boot_ci,
        }

    return {
        "lowest_risk_cell_X_M": [int(lowest_cell[0]), int(lowest_cell[1])],
        "native_coding": _eval_T(T_map[(0, 0)], f"{x_term}=0 & {m_term}=0 (native)"),
        "knol_vanderweele_lowest_risk_referent": _eval_T(
            T_map[lowest_cell],
            f"{x_term}={lowest_cell[0]} & {m_term}={lowest_cell[1]} (Knol-VanderWeele lowest-risk cell referent)",
        ),
    }


def linear_contrast_aor(res: Any, weights_map: dict[str, float], df_t: int | None = None) -> dict[str, float]:
    """Compute exp(c' beta) aOR, 95% CI, and p-value from statsmodels result or survey dict."""
    if isinstance(res, dict) and "_internal" in res:
        names = res["_internal"]["col_names"]
        beta = res["_internal"]["beta"]
        V = res["_internal"]["cov"]
        df_use = res["design_df"]
    else:
        names = list(res.params.index)
        beta = res.params.to_numpy(dtype=float)
        V = res.cov_params().to_numpy(dtype=float)
        df_use = df_t

    c = np.zeros(len(names), dtype=float)
    for k, w_val in weights_map.items():
        c[names.index(k)] = w_val

    est = float(c @ beta)
    se = float(math.sqrt(max(0.0, float(c @ V @ c))))
    stat_v = est / se if se > 0 else 0.0
    if df_use is not None:
        pv = float(2.0 * stats.t.sf(abs(stat_v), df=df_use))
        crit = float(stats.t.ppf(0.975, df=df_use))
    else:
        pv = float(2.0 * stats.norm.sf(abs(stat_v)))
        crit = 1.959963984540054
    return {
        "beta": est,
        "se": se,
        "stat": stat_v,
        "p": pv,
        "aor": float(math.exp(est)),
        "ci_low": float(math.exp(est - crit * se)),
        "ci_high": float(math.exp(est + crit * se)),
    }


def run_block4_cells_strata_reri_gcomp(
    df: pd.DataFrame,
    n_boot: int = 2000,
) -> dict[str, Any]:
    print("[Block 4] Computing Complete Cell Counts, Stratum aORs, RERI (Native & K-V), & G-Computation RDs...")
    df_full = df.copy()
    df_full["ODD_past_only"] = ((df_full["ODD_CP"] == 1) & (df_full["ODD_C"] == 0)).astype(int)

    dom_life = df_full["parent_edu_college"].notna().to_numpy()
    dom_curr = (df_full["parent_edu_college"].notna() & (df_full["ODD_past_only"] == 0)).to_numpy()

    df_sw = df_full.copy()
    df_sw["parent_edu_college"] = df_sw["parent_edu_college"].fillna(0).astype(int)

    def _cell_entry(cell_mask_full: np.ndarray, y_col: str) -> dict[str, Any]:
        sp = survey_domain_proportion(df_sw, df_sw[y_col], domain_mask=cell_mask_full)
        return {
            "events": sp["events_unweighted"],
            "N": sp["n_unweighted"],
            "unweighted_pct": round(sp["unweighted_pct"], 2),
            "weighted_pct": round(sp["weighted_pct"], 2),
            "weighted_ci_pct": [round(sp["ci_low_pct"], 2), round(sp["ci_high_pct"], 2)],
            "display": f"{sp['events_unweighted']}/{sp['n_unweighted']} ({sp['unweighted_pct']:.1f}%; wt {sp['weighted_pct']:.1f}%)",
        }

    cell_counts: dict[str, Any] = {}
    for out_key, dom_m, y_col in [
        ("Lifetime_ODD", dom_life, "ODD_CP"),
        ("Current_Active_ODD_vs_CleanNever", dom_curr, "ODD_C"),
    ]:
        overall_bin = {
            "lt3h": _cell_entry(dom_m & (df_sw["edu_scr_3h"].to_numpy() == 0), y_col),
            "ge3h": _cell_entry(dom_m & (df_sw["edu_scr_3h"].to_numpy() == 1), y_col),
        }
        tier_labels = {1: "lt1h", 2: "1_to_lt3h", 3: "3_to_lt5h", 4: "ge5h"}
        overall_4tier = {
            t_lbl: _cell_entry(dom_m & (df_sw["edu_scr_4lvl"].to_numpy() == t_k), y_col)
            for t_k, t_lbl in tier_labels.items()
        }

        by_mod_2x2: dict[str, Any] = {}
        by_mod_4tier: dict[str, Any] = {}
        for m_col in ["parent_edu_college", "acad_decline", "sch_vic"]:
            by_mod_2x2[m_col] = {}
            by_mod_4tier[m_col] = {}
            for m_val in (0, 1):
                m_mask = dom_m & (df_sw[m_col].to_numpy() == m_val)
                by_mod_2x2[m_col][f"M={m_val}"] = {
                    "lt3h": _cell_entry(m_mask & (df_sw["edu_scr_3h"].to_numpy() == 0), y_col),
                    "ge3h": _cell_entry(m_mask & (df_sw["edu_scr_3h"].to_numpy() == 1), y_col),
                }
                by_mod_4tier[m_col][f"M={m_val}"] = {
                    t_lbl: _cell_entry(m_mask & (df_sw["edu_scr_4lvl"].to_numpy() == t_k), y_col)
                    for t_k, t_lbl in tier_labels.items()
                }

        cells_2x8: dict[str, Any] = {}
        for p_v in (0, 1):
            for a_v in (0, 1):
                for s_v in (0, 1):
                    c_mask = (
                        dom_m
                        & (df_sw["parent_edu_college"].to_numpy() == p_v)
                        & (df_sw["acad_decline"].to_numpy() == a_v)
                        & (df_sw["sch_vic"].to_numpy() == s_v)
                    )
                    cells_2x8[f"par{p_v}_acad{a_v}_vic{s_v}"] = {
                        "lt3h": _cell_entry(c_mask & (df_sw["edu_scr_3h"].to_numpy() == 0), y_col),
                        "ge3h": _cell_entry(c_mask & (df_sw["edu_scr_3h"].to_numpy() == 1), y_col),
                    }

        mod_sum = (
            df_sw["parent_edu_college"].to_numpy()
            + df_sw["acad_decline"].to_numpy()
            + df_sw["sch_vic"].to_numpy()
        )
        by_mod_count = {
            "0_modifiers_triple_unexposed_000": {
                "lt3h": _cell_entry(dom_m & (mod_sum == 0) & (df_sw["edu_scr_3h"].to_numpy() == 0), y_col),
                "ge3h": _cell_entry(dom_m & (mod_sum == 0) & (df_sw["edu_scr_3h"].to_numpy() == 1), y_col),
            },
            "1_modifier": {
                "lt3h": _cell_entry(dom_m & (mod_sum == 1) & (df_sw["edu_scr_3h"].to_numpy() == 0), y_col),
                "ge3h": _cell_entry(dom_m & (mod_sum == 1) & (df_sw["edu_scr_3h"].to_numpy() == 1), y_col),
            },
            "ge2_modifiers": {
                "lt3h": _cell_entry(dom_m & (mod_sum >= 2) & (df_sw["edu_scr_3h"].to_numpy() == 0), y_col),
                "ge3h": _cell_entry(dom_m & (mod_sum >= 2) & (df_sw["edu_scr_3h"].to_numpy() == 1), y_col),
            },
        }

        cell_counts[out_key] = {
            "overall_binary_edu_scr_3h": overall_bin,
            "overall_4tier_edu_scr": overall_4tier,
            "pairwise_2x2_by_modifier": by_mod_2x2,
            "four_tier_by_modifier": by_mod_4tier,
            "joint_2x8_all_modifier_combinations": cells_2x8,
            "modifier_count_strata": by_mod_count,
        }

    cc_life = df_sw.loc[dom_life].copy().reset_index(drop=True)
    cc_curr = df_sw.loc[dom_curr].copy().reset_index(drop=True)

    def _analyze_cohort_interactions(
        sub_df: pd.DataFrame,
        dom_mask: np.ndarray,
        y_col: str,
        include_cyb: bool,
        seed_base: int,
    ) -> dict[str, Any]:
        cyb_part = " + cyb_vic" if include_cyb else ""
        rhs_full = (
            f"age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic{cyb_part} "
            "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
        )
        res_full = smf.logit(f"{y_col} ~ {rhs_full}", data=sub_df).fit(disp=False)
        sw_full = fit_survey_domain_logistic(df_sw, dom_mask, rhs_full, outcome_col=y_col)

        rhs_base_all = f"age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic{cyb_part}"
        pairwise_out: dict[str, Any] = {}
        full_model_strata_out: dict[str, Any] = {}

        mods = ["parent_edu_college", "acad_decline", "sch_vic"]
        for idx_m, m_col in enumerate(mods):
            iterm = f"edu_scr_3h:{m_col}"
            rhs_pw = f"{rhs_base_all} + {iterm}"
            res_pw = smf.logit(f"{y_col} ~ {rhs_pw}", data=sub_df).fit(disp=False)
            sw_pw = fit_survey_domain_logistic(df_sw, dom_mask, rhs_pw, outcome_col=y_col)

            pw_s0 = linear_contrast_aor(res_pw, {"edu_scr_3h": 1.0})
            pw_s1 = linear_contrast_aor(res_pw, {"edu_scr_3h": 1.0, iterm: 1.0})
            pw_sw_s0 = linear_contrast_aor(sw_pw, {"edu_scr_3h": 1.0})
            pw_sw_s1 = linear_contrast_aor(sw_pw, {"edu_scr_3h": 1.0, iterm: 1.0})
            pw_reri = compute_reri_ap_both_codings(
                res_pw, sub_df, "edu_scr_3h", m_col, iterm, n_boot=n_boot, seed=seed_base + idx_m * 10
            )
            pw_gcomp_m0 = gcomp_prob_and_rd_unweighted(
                res_pw, sub_df, {m_col: 0}, n_boot=n_boot, seed=seed_base + idx_m * 10 + 1
            )
            pw_gcomp_m1 = gcomp_prob_and_rd_unweighted(
                res_pw, sub_df, {m_col: 1}, n_boot=n_boot, seed=seed_base + idx_m * 10 + 2
            )

            pairwise_out[m_col] = {
                "interaction_ROR_unweighted": extract_logit_full_summary(res_pw, sub_df, f"{y_col} ~ {rhs_pw}")["terms"][iterm],
                "interaction_ROR_weighted": sw_pw["terms"][iterm],
                "stratum_M0_aOR_unweighted": pw_s0,
                "stratum_M1_aOR_unweighted": pw_s1,
                "stratum_M0_aOR_weighted": pw_sw_s0,
                "stratum_M1_aOR_weighted": pw_sw_s1,
                "additive_RERI_AP": pw_reri,
                "gcomp_M0_unweighted": pw_gcomp_m0,
                "gcomp_M1_unweighted": pw_gcomp_m1,
                "gcomp_M0_weighted": gcomp_prob_and_rd_survey(sw_pw, {m_col: 0}),
                "gcomp_M1_weighted": gcomp_prob_and_rd_survey(sw_pw, {m_col: 1}),
            }

            other_mods = [om for om in mods if om != m_col]
            w_m0_at_zero = {"edu_scr_3h": 1.0}
            w_m1_at_zero = {"edu_scr_3h": 1.0, iterm: 1.0}
            w_m0_at_mean = {"edu_scr_3h": 1.0, **{f"edu_scr_3h:{om}": float(sub_df[om].mean()) for om in other_mods}}
            w_m1_at_mean = {**w_m0_at_mean, iterm: 1.0}

            full_model_strata_out[m_col] = {
                "holding_other_modifiers_at_0_unweighted": {
                    "M0": linear_contrast_aor(res_full, w_m0_at_zero),
                    "M1": linear_contrast_aor(res_full, w_m1_at_zero),
                },
                "holding_other_modifiers_at_0_weighted": {
                    "M0": linear_contrast_aor(sw_full, w_m0_at_zero),
                    "M1": linear_contrast_aor(sw_full, w_m1_at_zero),
                },
                "at_empirical_means_of_other_modifiers_unweighted": {
                    "M0": linear_contrast_aor(res_full, w_m0_at_mean),
                    "M1": linear_contrast_aor(res_full, w_m1_at_mean),
                },
                "at_empirical_means_of_other_modifiers_weighted": {
                    "M0": linear_contrast_aor(sw_full, w_m0_at_mean),
                    "M1": linear_contrast_aor(sw_full, w_m1_at_mean),
                },
                "gcomp_empirical_distribution_unweighted": {
                    "M0": gcomp_prob_and_rd_unweighted(res_full, sub_df, {m_col: 0}, n_boot=n_boot, seed=seed_base + idx_m * 10 + 3),
                    "M1": gcomp_prob_and_rd_unweighted(res_full, sub_df, {m_col: 1}, n_boot=n_boot, seed=seed_base + idx_m * 10 + 4),
                },
                "gcomp_empirical_distribution_weighted": {
                    "M0": gcomp_prob_and_rd_survey(sw_full, {m_col: 0}),
                    "M1": gcomp_prob_and_rd_survey(sw_full, {m_col: 1}),
                },
            }

        triple_unexp = {
            "aOR_unweighted": linear_contrast_aor(res_full, {"edu_scr_3h": 1.0}),
            "aOR_weighted": linear_contrast_aor(sw_full, {"edu_scr_3h": 1.0}),
            "gcomp_unweighted": gcomp_prob_and_rd_unweighted(
                res_full,
                sub_df,
                {"parent_edu_college": 0, "acad_decline": 0, "sch_vic": 0},
                n_boot=n_boot,
                seed=seed_base + 90,
            ),
            "gcomp_weighted": gcomp_prob_and_rd_survey(
                sw_full,
                {"parent_edu_college": 0, "acad_decline": 0, "sch_vic": 0},
            ),
        }

        return {
            "pairwise_single_interaction_models": pairwise_out,
            "joint_3_interaction_model_strata_and_gcomp": full_model_strata_out,
            "triple_unexposed_stratum_000": triple_unexp,
        }

    return {
        "cell_counts": cell_counts,
        "lifetime_ODD_with_income_and_cyb": _analyze_cohort_interactions(cc_life, dom_life, "ODD_CP", include_cyb=True, seed_base=400),
        "lifetime_ODD_with_income_no_cyb": _analyze_cohort_interactions(cc_life, dom_life, "ODD_CP", include_cyb=False, seed_base=500),
        "current_active_ODD_vs_clean_never_with_income_and_cyb": _analyze_cohort_interactions(cc_curr, dom_curr, "ODD_C", include_cyb=True, seed_base=600),
        "current_active_ODD_vs_clean_never_with_income_no_cyb": _analyze_cohort_interactions(cc_curr, dom_curr, "ODD_C", include_cyb=False, seed_base=700),
    }


# =============================================================================
# Block 5: SAS-SV Item-Overlap Sensitivity Analysis (SAS10 vs SAS8 vs SAS6)
# =============================================================================

def build_sas_reduced_features(raw_all: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Derive 10-item, 8-item (`SAS8_no_agit_crit`, stripping `SAS1_5, SAS1_10`), and
    6-item (`SAS6_compulsive`, stripping `SAS1_2, SAS1_5, SAS1_7, SAS1_10`) continuous, z-scored,
    and proportional/upper-quartile binary PSU scores."""
    adol = (
        raw_all.loc[raw_all["UserType"] == 2].copy().reset_index(drop=True)
        if "UserType" in raw_all.columns
        else raw_all.copy().reset_index(drop=True)
    )
    assert np.array_equal(adol["ID"].to_numpy(), df["ID"].to_numpy())

    df_sas = df.copy()
    df_sas["sas10_cont"] = adol[SAS10_COLS].sum(axis=1).astype(float)
    df_sas["sas8_cont"] = adol[SAS8_NO_AGIT_CRIT_COLS].sum(axis=1).astype(float)
    df_sas["sas6_cont"] = adol[SAS6_COMPULSIVE_COLS].sum(axis=1).astype(float)
    assert np.array_equal(df_sas["sas10_cont"].to_numpy(), df["psu_total"].to_numpy().astype(float))

    female = df_sas["sex_female"].to_numpy()
    df_sas["psu10_bin"] = (((female == 0) & (df_sas["sas10_cont"] >= 31)) | ((female == 1) & (df_sas["sas10_cont"] >= 33))).astype(int)
    df_sas["sas8_bin_prop"] = (((female == 0) & (df_sas["sas8_cont"] >= 25)) | ((female == 1) & (df_sas["sas8_cont"] >= 27))).astype(int)
    df_sas["sas6_bin_prop"] = (((female == 0) & (df_sas["sas6_cont"] >= 19)) | ((female == 1) & (df_sas["sas6_cont"] >= 20))).astype(int)
    df_sas["sas8_bin_q75"] = (df_sas["sas8_cont"] >= 27).astype(int)
    df_sas["sas6_bin_q75"] = (df_sas["sas6_cont"] >= 21).astype(int)

    cc_mask = df_sas["parent_edu_college"].notna()
    for col_c, col_z in [("sas10_cont", "sas10_z"), ("sas8_cont", "sas8_z"), ("sas6_cont", "sas6_z")]:
        mu_c = float(df_sas.loc[cc_mask, col_c].mean())
        sd_c = float(df_sas.loc[cc_mask, col_c].std(ddof=1))
        df_sas[col_z] = (df_sas[col_c] - mu_c) / sd_c
    return df_sas


def _ml_nested_cv_worker(
    args: tuple[pd.DataFrame, np.ndarray, np.ndarray | None, list[str], str, bool, int]
) -> tuple[str, dict[str, Any]]:
    """Worker running Nested CV (either individual-stratified or survey-cluster-grouped StratifiedGroupKFold)."""
    df_in, y_in, groups_in, feat_cols, model_name, use_grouped, n_splits = args
    specs = m2.get_classifier_specs()
    mspec = specs[model_name]

    orig_cont = list(m2.CONTINUOUS_CANDIDATES)
    for c in feat_cols:
        if c.startswith("sas") and c.endswith("_cont") and c not in m2.CONTINUOUS_CANDIDATES:
            m2.CONTINUOUS_CANDIDATES.append(c)

    if not use_grouped:
        outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        outer_splits = list(outer_cv.split(df_in[feat_cols], y_in))
        res = m2.run_nested_cv_for_model(
            df=df_in,
            y=y_in,
            feature_cols=feat_cols,
            model_name=model_name,
            model_spec=mspec,
            outer_splits=outer_splits,
            inner_seed=42,
            extract_treeshap=False,
        )
        oof_prob = res["oof_prob"]
    else:
        assert groups_in is not None
        scale_cont = bool(mspec["scale_continuous"])
        configs = mspec["configs"]
        outer_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        outer_splits = list(outer_cv.split(df_in[feat_cols], y_in, groups_in))
        oof_prob = np.zeros(len(df_in), dtype=np.float64)
        for tr_idx, te_idx in outer_splits:
            assert len(set(groups_in[tr_idx]) & set(groups_in[te_idx])) == 0
            X_tr, y_tr, g_tr = df_in.iloc[tr_idx], y_in[tr_idx], groups_in[tr_idx]
            X_te = df_in.iloc[te_idx]
            inner_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
            inner_splits = list(inner_cv.split(X_tr[feat_cols], y_tr, g_tr))
            best_idx, best_auc, best_ap = 0, -np.inf, -np.inf
            for c_idx, cfg in enumerate(configs):
                est = cfg["estimator"]
                in_oof = np.zeros(len(X_tr), dtype=np.float64)
                for in_tr, in_va in inner_splits:
                    pipe = m2.make_pipeline(feature_cols, scale_cont, est)
                    pipe.fit(X_tr.iloc[in_tr], y_tr[in_tr])
                    in_oof[in_va] = pipe.predict_proba(X_tr.iloc[in_va])[:, 1]
                iauc = float(roc_auc_score(y_tr, in_oof))
                iap = float(average_precision_score(y_tr, in_oof))
                if (iauc > best_auc + 1e-12) or (abs(iauc - best_auc) <= 1e-12 and iap > best_ap):
                    best_idx, best_auc, best_ap = c_idx, iauc, iap
            outer_pipe = m2.make_pipeline(feature_cols, scale_cont, configs[best_idx]["estimator"])
            outer_pipe.fit(X_tr, y_tr)
            oof_prob[te_idx] = outer_pipe.predict_proba(X_te)[:, 1]

    m2.CONTINUOUS_CANDIDATES = orig_cont

    auroc = float(roc_auc_score(y_in, oof_prob))
    auprc = float(average_precision_score(y_in, oof_prob))
    n = float(len(y_in))
    prev = float(np.mean(y_in))
    dca: dict[str, Any] = {}
    for pt in (0.05, 0.10, 0.15, 0.20):
        pred_pos = oof_prob >= pt
        tp = float(np.sum((pred_pos == 1) & (y_in == 1)))
        fp = float(np.sum((pred_pos == 1) & (y_in == 0)))
        nb_mod = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nb_all = prev - (1.0 - prev) * (pt / (1.0 - pt))
        dca[f"pt_{int(round(pt * 100))}pct"] = {
            "threshold": pt,
            "net_benefit_model": float(nb_mod),
            "net_benefit_treat_all": float(nb_all),
            "net_benefit_treat_none": 0.0,
        }
    return f"{model_name}__{'ClusterCV' if use_grouped else 'StratCV'}", {
        "auroc": auroc,
        "auprc": auprc,
        "dca_net_benefit": dca,
        "oof_prob": oof_prob,
    }


def run_block5_sas_sv_item_overlap(
    raw_all: pd.DataFrame,
    df: pd.DataFrame,
    n_workers: int = 8,
    run_ml: bool = True,
    n_splits: int = 5,
    n_boot: int = 2000,
) -> dict[str, Any]:
    print("[Block 5] Running SAS-SV Item-Overlap Sensitivity Analyses (SAS10 vs SAS8 vs SAS6 vs No-PSU)...")
    adol = (
        raw_all.loc[raw_all["UserType"] == 2].copy().reset_index(drop=True)
        if "UserType" in raw_all.columns
        else raw_all.copy().reset_index(drop=True)
    )
    df_sas = build_sas_reduced_features(raw_all, df)

    cc_mask = df_sas["parent_edu_college"].notna()
    df_sas["ODD_past_only"] = ((df_sas["ODD_CP"] == 1) & (df_sas["ODD_C"] == 0)).astype(int)
    cc_life = df_sas.loc[cc_mask].copy().reset_index(drop=True)
    cc_life["parent_edu_college"] = cc_life["parent_edu_college"].astype(int)
    cc_curr = cc_life.loc[cc_life["ODD_past_only"] == 0].copy().reset_index(drop=True)

    psu_variants = [
        ("SAS10_continuous_z", "sas10_z"),
        ("SAS8_no_agit_crit_continuous_z", "sas8_z"),
        ("SAS6_compulsive_continuous_z", "sas6_z"),
        ("SAS10_binary_31M_33F", "psu10_bin"),
        ("SAS8_binary_prop_25M_27F", "sas8_bin_prop"),
        ("SAS6_binary_prop_19M_20F", "sas6_bin_prop"),
        ("SAS8_binary_upperquartile_ge27", "sas8_bin_q75"),
        ("SAS6_binary_upperquartile_ge21", "sas6_bin_q75"),
    ]

    logistic_sas_results: dict[str, Any] = {"Lifetime_ODD": {}, "Current_Active_ODD": {}}
    for cohort_key, sub_df, y_col in [
        ("Lifetime_ODD", cc_life, "ODD_CP"),
        ("Current_Active_ODD", cc_curr, "ODD_C"),
    ]:
        for v_label, p_var in psu_variants:
            fml_m1 = f"{y_col} ~ age + sex_female + income_100m + parent_edu_college + {p_var} + edu_scr_3h + sch_vic + cyb_vic"
            fml_m2 = (
                f"{y_col} ~ age + sex_female + income_100m + parent_edu_college + {p_var} + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
                "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
            )
            r1 = smf.logit(fml_m1, data=sub_df).fit(disp=False)
            r2 = smf.logit(fml_m2, data=sub_df).fit(disp=False)
            s1 = extract_logit_full_summary(r1, sub_df, fml_m1)
            s2 = extract_logit_full_summary(r2, sub_df, fml_m2)
            logistic_sas_results[cohort_key][v_label] = {
                "psu_variable": p_var,
                "Model1_inc_cyb": {
                    "C_statistic": s1["C_statistic"],
                    "AIC": s1["AIC"],
                    "psu_term": s1["terms"][p_var],
                    "edu_scr_3h_term": s1["terms"]["edu_scr_3h"],
                },
                "Model2_inc_cyb": {
                    "C_statistic": s2["C_statistic"],
                    "AIC": s2["AIC"],
                    "psu_term": s2["terms"][p_var],
                    "edu_scr_3h_triple_ref": s2["terms"]["edu_scr_3h"],
                    "edu_x_parent_edu_college": s2["terms"]["edu_scr_3h:parent_edu_college"],
                    "edu_x_acad_decline": s2["terms"]["edu_scr_3h:acad_decline"],
                    "edu_x_sch_vic": s2["terms"]["edu_scr_3h:sch_vic"],
                },
            }

    ml_out: dict[str, Any] = {}
    if run_ml:
        ml_14 = [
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
        ml_feature_sets = {
            "a_Full_10item_PSU_binary": ["psu10_bin"] + ml_14,
            "b_SAS8_no_agit_crit_binary": ["sas8_bin_prop"] + ml_14,
            "c_SAS6_compulsive_binary": ["sas6_bin_prop"] + ml_14,
            "d_No_PSU_14features": ml_14,
            "e_Full_10item_PSU_continuous": ["sas10_cont"] + ml_14,
            "f_SAS8_no_agit_crit_continuous": ["sas8_cont"] + ml_14,
            "g_SAS6_compulsive_continuous": ["sas6_cont"] + ml_14,
        }

        y_all = df_sas["ODD_CP"].to_numpy(dtype=np.int64)
        groups_all = df_sas["cluster"].to_numpy()

        ml_tasks = []
        task_keys = []
        for fs_key, fcols in ml_feature_sets.items():
            for clf_name in ("CatBoost", "Logistic Regression"):
                for use_grp in (False, True):
                    ml_tasks.append((df_sas, y_all, groups_all, fcols, clf_name, use_grp, n_splits))
                    task_keys.append((
                        fs_key,
                        clf_name,
                        "Survey_Cluster_Grouped_5x5_CV" if use_grp else "Stratified_5x5_OOF_CV",
                    ))

        ml_out = {"Stratified_5x5_OOF_CV": {}, "Survey_Cluster_Grouped_5x5_CV": {}}
        oof_store: dict[tuple[str, str, str], np.ndarray] = {}

        if n_workers > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                mapped = list(pool.map(_ml_nested_cv_worker, ml_tasks))
        else:
            mapped = [_ml_nested_cv_worker(t) for t in ml_tasks]

        for (fs_key, clf_name, cv_mode), (_, res_d) in zip(task_keys, mapped):
            oof_store[(cv_mode, clf_name, fs_key)] = res_d["oof_prob"]
            ml_out[cv_mode].setdefault(clf_name, {})[fs_key] = {
                "auroc": res_d["auroc"],
                "auprc": res_d["auprc"],
                "dca_net_benefit": res_d["dca_net_benefit"],
            }

        rng = np.random.default_rng(42)
        pos_i = np.flatnonzero(y_all == 1)
        neg_i = np.flatnonzero(y_all == 0)
        boot_indices = [
            np.concatenate([rng.choice(pos_i, size=len(pos_i), replace=True), rng.choice(neg_i, size=len(neg_i), replace=True)])
            for _ in range(n_boot)
        ]
        for cv_mode in ("Stratified_5x5_OOF_CV", "Survey_Cluster_Grouped_5x5_CV"):
            for clf_name in ("CatBoost", "Logistic Regression"):
                p_nopsu = oof_store[(cv_mode, clf_name, "d_No_PSU_14features")]
                for fs_key in ml_feature_sets:
                    p_cur = oof_store[(cv_mode, clf_name, fs_key)]
                    aucs_cur = np.array([roc_auc_score(y_all[bi], p_cur[bi]) for bi in boot_indices])
                    ml_out[cv_mode][clf_name][fs_key]["auroc_ci_boot"] = [
                        float(np.percentile(aucs_cur, 2.5)),
                        float(np.percentile(aucs_cur, 97.5)),
                    ]
                    if fs_key != "d_No_PSU_14features":
                        aucs_no = np.array([roc_auc_score(y_all[bi], p_nopsu[bi]) for bi in boot_indices])
                        diffs = aucs_cur - aucs_no
                        obs_d = ml_out[cv_mode][clf_name][fs_key]["auroc"] - ml_out[cv_mode][clf_name]["d_No_PSU_14features"]["auroc"]
                        p_emp = max(2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0))), 1.0 / max(1, n_boot))
                        ml_out[cv_mode][clf_name][fs_key]["delta_auroc_vs_no_psu"] = {
                            "delta": float(obs_d),
                            "ci_boot": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                            "p_boot": float(p_emp),
                        }

    return {
        "psychometrics": {
            "SAS10_full": {
                "items": SAS10_COLS,
                "mean": float(df_sas["sas10_cont"].mean()),
                "sd": float(df_sas["sas10_cont"].std(ddof=1)),
                "cronbach_alpha": compute_cronbach_alpha(adol[SAS10_COLS]),
                "binary_cutoff_31M_33F_n": int(df_sas["psu10_bin"].sum()),
                "binary_cutoff_31M_33F_pct": float(100.0 * df_sas["psu10_bin"].mean()),
            },
            "SAS8_no_agit_crit": {
                "stripped_items": ["SAS1_5 (withdrawal restlessness/agitation)", "SAS1_10 (interpersonal/family criticism)"],
                "kept_items": SAS8_NO_AGIT_CRIT_COLS,
                "mean": float(df_sas["sas8_cont"].mean()),
                "sd": float(df_sas["sas8_cont"].std(ddof=1)),
                "cronbach_alpha": compute_cronbach_alpha(adol[SAS8_NO_AGIT_CRIT_COLS]),
                "pearson_r_with_SAS10": float(np.corrcoef(df_sas["sas8_cont"], df_sas["sas10_cont"])[0, 1]),
                "binary_prop_25M_27F_n": int(df_sas["sas8_bin_prop"].sum()),
                "binary_prop_25M_27F_pct": float(100.0 * df_sas["sas8_bin_prop"].mean()),
            },
            "SAS6_compulsive": {
                "stripped_items": [
                    "SAS1_5 (withdrawal restlessness/agitation)",
                    "SAS1_10 (interpersonal/family criticism)",
                    "SAS1_7 (persistence despite real-life problems)",
                    "SAS1_2 (schoolwork concentration difficulty)",
                ],
                "kept_items": SAS6_COMPULSIVE_COLS,
                "mean": float(df_sas["sas6_cont"].mean()),
                "sd": float(df_sas["sas6_cont"].std(ddof=1)),
                "cronbach_alpha": compute_cronbach_alpha(adol[SAS6_COMPULSIVE_COLS]),
                "pearson_r_with_SAS10": float(np.corrcoef(df_sas["sas6_cont"], df_sas["sas10_cont"])[0, 1]),
                "binary_prop_19M_20F_n": int(df_sas["sas6_bin_prop"].sum()),
                "binary_prop_19M_20F_pct": float(100.0 * df_sas["sas6_bin_prop"].mean()),
            },
        },
        "logistic_regression_sensitivity": logistic_sas_results,
        "machine_learning_nested_cv_and_dca": ml_out,
    }


# =============================================================================
# Block 6: Psychiatric Comorbidity & Caregiver PHQ-9>=10 / GAD-7>=10 Sensitivity
# =============================================================================

def build_comorbidity_dataframe(raw_all: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct youth KSADS-COMP Mood/Anxiety/DMDD indicators, caregiver K-DBDRS 18-item DSM-5 ADHD
    score (strictly excluding ODD and CD items), and caregiver PHQ-9 >= 10 / GAD-7 >= 10 indicators."""
    adol = (
        raw_all.loc[raw_all["UserType"] == 2].copy().reset_index(drop=True)
        if "UserType" in raw_all.columns
        else raw_all.copy().reset_index(drop=True)
    )
    assert np.array_equal(adol["ID"].to_numpy(), df["ID"].to_numpy())
    assert len(set(KDBDRS_ADHD_18_COLS)) == 18
    assert adol[KDBDRS_ADHD_18_COLS].notna().all().all()

    dfc = df.copy()
    dfc["MoodD_C"] = (adol["MoodD_C"] == 1).astype(int)
    dfc["MoodD_P"] = (adol["MoodD_P"] == 1).astype(int)
    dfc["MoodD_CP"] = ((dfc["MoodD_C"] == 1) | (dfc["MoodD_P"] == 1)).astype(int)

    dfc["AnxD_C"] = (adol["AnxD_C"] == 1).astype(int)
    dfc["AnxD_P"] = (adol["AnxD_P"] == 1).astype(int)
    dfc["AnxD_CP"] = ((dfc["AnxD_C"] == 1) | (dfc["AnxD_P"] == 1)).astype(int)

    dmdd_c_count = int((adol["DMDD_C"] == 1).sum()) if "DMDD_C" in adol.columns else 0

    dfc["kdbdrs_inatt9"] = adol[KDBDRS_INATT_9_COLS].sum(axis=1).astype(float)
    dfc["kdbdrs_hypimp9"] = adol[KDBDRS_HYPIMP_9_COLS].sum(axis=1).astype(float)
    dfc["kdbdrs_adhd18"] = adol[KDBDRS_ADHD_18_COLS].sum(axis=1).astype(float)

    inatt_symp_ge2 = (adol[KDBDRS_INATT_9_COLS] >= 2).sum(axis=1)
    hypimp_symp_ge2 = (adol[KDBDRS_HYPIMP_9_COLS] >= 2).sum(axis=1)
    dfc["adhd_dsm5_pos"] = ((inatt_symp_ge2 >= 6) | (hypimp_symp_ge2 >= 6)).astype(int)
    p90_val = float(np.percentile(dfc["kdbdrs_adhd18"], 90))
    dfc["adhd_ge_p90"] = (dfc["kdbdrs_adhd18"] >= p90_val).astype(int)

    dfc["parent_phq9_ge10"] = (dfc["parent_phq9_total"] >= 10).astype(int)
    dfc["parent_gad7_ge10"] = (dfc["parent_gad7_total"] >= 10).astype(int)

    cc_mask = dfc["parent_edu_college"].notna()
    adhd_mu_cc = float(dfc.loc[cc_mask, "kdbdrs_adhd18"].mean())
    adhd_sd_cc = float(dfc.loc[cc_mask, "kdbdrs_adhd18"].std(ddof=1))
    dfc["kdbdrs_adhd18_z"] = (dfc["kdbdrs_adhd18"] - adhd_mu_cc) / adhd_sd_cc
    dfc["ODD_past_only"] = ((dfc["ODD_CP"] == 1) & (dfc["ODD_C"] == 0)).astype(int)

    meta = {
        "DMDD_C_cases": dmdd_c_count,
        "kdbdrs_adhd18_mean": float(dfc["kdbdrs_adhd18"].mean()),
        "kdbdrs_adhd18_sd": float(dfc["kdbdrs_adhd18"].std(ddof=1)),
        "kdbdrs_adhd18_p90": p90_val,
        "cronbach_alpha": {
            "adhd18_total": compute_cronbach_alpha(adol[KDBDRS_ADHD_18_COLS]),
            "inattention_9": compute_cronbach_alpha(adol[KDBDRS_INATT_9_COLS]),
            "hyperactivity_impulsivity_9": compute_cronbach_alpha(adol[KDBDRS_HYPIMP_9_COLS]),
        },
    }
    return dfc, meta


def run_block6_comorbidity_and_caregiver_mental_health(
    raw_all: pd.DataFrame,
    df: pd.DataFrame,
) -> dict[str, Any]:
    print("[Block 6] Running Psychiatric Comorbidity (MoodD, AnxD, DMDD, K-DBDRS 18-item ADHD) & Caregiver PHQ-9>=10/GAD-7>=10 Models...")
    dfc, meta = build_comorbidity_dataframe(raw_all, df)
    cc_mask = dfc["parent_edu_college"].notna()
    cc_life = dfc.loc[cc_mask].copy().reset_index(drop=True)
    cc_life["parent_edu_college"] = cc_life["parent_edu_college"].astype(int)
    cc_curr = cc_life.loc[cc_life["ODD_past_only"] == 0].copy().reset_index(drop=True)

    base_m2_rhs = (
        "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + acad_decline + sch_vic + cyb_vic "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
    )

    lifetime_comorb_specs = {
        "L_Comorb_A_YouthMoodAnx_CP": f"ODD_CP ~ {base_m2_rhs} + MoodD_CP + AnxD_CP",
        "L_Comorb_B1_CaregiverADHD18_z": f"ODD_CP ~ {base_m2_rhs} + kdbdrs_adhd18_z",
        "L_Comorb_B2_CaregiverADHD_DSM5pos": f"ODD_CP ~ {base_m2_rhs} + adhd_dsm5_pos",
        "L_Comorb_B3_CaregiverADHD_geP90": f"ODD_CP ~ {base_m2_rhs} + adhd_ge_p90",
        "L_Comorb_Caregiver_PHQ10_GAD10_only": f"ODD_CP ~ {base_m2_rhs} + parent_phq9_ge10 + parent_gad7_ge10",
        "L_Comorb_C_FullJoint_ADHDz_MoodAnxCP_PHQ10_GAD10": (
            f"ODD_CP ~ {base_m2_rhs} + kdbdrs_adhd18_z + MoodD_CP + AnxD_CP + parent_phq9_ge10 + parent_gad7_ge10"
        ),
    }

    current_comorb_specs = {
        "C_Comorb_A1_YouthMoodAnx_CP": f"ODD_C ~ {base_m2_rhs} + MoodD_CP + AnxD_CP",
        "C_Comorb_A2_YouthMoodAnx_Current": f"ODD_C ~ {base_m2_rhs} + MoodD_C + AnxD_C",
        "C_Comorb_B1_CaregiverADHD18_z": f"ODD_C ~ {base_m2_rhs} + kdbdrs_adhd18_z",
        "C_Comorb_B2_CaregiverADHD_DSM5pos": f"ODD_C ~ {base_m2_rhs} + adhd_dsm5_pos",
        "C_Comorb_B3_CaregiverADHD_geP90": f"ODD_C ~ {base_m2_rhs} + adhd_ge_p90",
        "C_Comorb_Caregiver_PHQ10_GAD10_only": f"ODD_C ~ {base_m2_rhs} + parent_phq9_ge10 + parent_gad7_ge10",
        "C_Comorb_C1_FullJoint_ADHDz_MoodAnxCP_PHQ10_GAD10": (
            f"ODD_C ~ {base_m2_rhs} + kdbdrs_adhd18_z + MoodD_CP + AnxD_CP + parent_phq9_ge10 + parent_gad7_ge10"
        ),
        "C_Comorb_C2_FullJoint_ADHDz_MoodAnxCurrent_PHQ10_GAD10": (
            f"ODD_C ~ {base_m2_rhs} + kdbdrs_adhd18_z + MoodD_C + AnxD_C + parent_phq9_ge10 + parent_gad7_ge10"
        ),
    }

    life_comorb_out = {
        k: extract_logit_full_summary(smf.logit(fml, data=cc_life).fit(disp=False), cc_life, fml)
        for k, fml in lifetime_comorb_specs.items()
    }
    curr_comorb_out = {
        k: extract_logit_full_summary(smf.logit(fml, data=cc_curr).fit(disp=False), cc_curr, fml)
        for k, fml in current_comorb_specs.items()
    }

    return {
        "ksads_and_kdbdrs_summary": meta,
        "lifetime_ODD_comorbidity_models": life_comorb_out,
        "current_active_ODD_vs_clean_never_comorbidity_models": curr_comorb_out,
    }


# =============================================================================
# Block 7: SHAP 2E[|Phi_ij|] Exact Quantitative Stratum Dilution Audit
# =============================================================================

def audit_shap_interaction_dilution_tensor(
    df: pd.DataFrame,
    siv: np.ndarray,
    fnames: list[str],
    scale_unit: str = "log_odds",
) -> dict[str, Any]:
    """Audit exact convex decomposition of global `2E[|Phi_{st_edu, parent_edu_college}|]` across
    `<3 h/day` vs `>=3 h/day` educational screen-time strata."""
    i_edu = fnames.index("st_edu")
    i_par = fnames.index("parent_edu_college")

    m_ge3 = (df["edu_scr_3h"] == 1).to_numpy()
    m_lt3 = (df["edu_scr_3h"] == 0).to_numpy()
    w_ge3 = float(m_ge3.mean())
    w_lt3 = float(m_lt3.mean())

    pair_abs = np.abs(siv[:, i_edu, i_par]) + np.abs(siv[:, i_par, i_edu])
    pair_signed = siv[:, i_edu, i_par] + siv[:, i_par, i_edu]

    mean_global = float(np.mean(pair_abs))
    mean_ge3 = float(np.mean(pair_abs[m_ge3]))
    mean_lt3 = float(np.mean(pair_abs[m_lt3]))

    reconstructed = w_lt3 * mean_lt3 + w_ge3 * mean_ge3
    assert abs(mean_global - reconstructed) < 1e-12

    par_imp = df["parent_edu_college"].fillna(1.0).to_numpy()
    cells_2x2 = {}
    for e_v, e_lbl in [(0, "lt3h"), (1, "ge3h")]:
        for p_v, p_lbl in [(0, "HS_or_less"), (1, "College_plus")]:
            cm = (df["edu_scr_3h"].to_numpy() == e_v) & (par_imp == p_v)
            if int(cm.sum()) > 0:
                cells_2x2[f"{e_lbl}__{p_lbl}"] = {
                    "n": int(cm.sum()),
                    "pct": round(100.0 * float(cm.mean()), 2),
                    "mean_2abs_Phi": float(np.mean(pair_abs[cm])),
                    "mean_2signed_Phi": float(np.mean(pair_signed[cm])),
                }

    partner_table = []
    for j, p_name in enumerate(fnames):
        if j == i_edu:
            continue
        p_abs = np.abs(siv[:, i_edu, j]) + np.abs(siv[:, j, i_edu])
        partner_table.append(
            {
                "partner": p_name,
                "global_2E_abs_Phi": float(np.mean(p_abs)),
                "ge3h_2E_abs_Phi": float(np.mean(p_abs[m_ge3])),
                "lt3h_2E_abs_Phi": float(np.mean(p_abs[m_lt3])),
                "fold_amplification_ge3h_over_lt3h": float(
                    np.mean(p_abs[m_ge3]) / max(float(np.mean(p_abs[m_lt3])), 1e-15)
                ),
            }
        )
    partner_df = pd.DataFrame(partner_table).sort_values("global_2E_abs_Phi", ascending=False).reset_index(drop=True)
    partner_df["rank_global_of_14"] = np.arange(1, len(partner_df) + 1)
    partner_df["rank_in_ge3h_of_14"] = partner_df["ge3h_2E_abs_Phi"].rank(ascending=False, method="min").astype(int)

    return {
        "scale_unit": scale_unit,
        "st_edu_x_parent_edu_college": {
            "global_2E_abs_Phi": mean_global,
            "ge3h_stratum_2E_abs_Phi": mean_ge3,
            "lt3h_stratum_2E_abs_Phi": mean_lt3,
            "fold_ratio_ge3h_over_lt3h": float(mean_ge3 / max(mean_lt3, 1e-15)),
            "exact_convex_decomposition": {
                "weight_lt3h": w_lt3,
                "weight_ge3h": w_ge3,
                "lt3h_contribution_to_global": float(w_lt3 * mean_lt3),
                "ge3h_contribution_to_global": float(w_ge3 * mean_ge3),
                "reconstructed_global": float(reconstructed),
                "max_abs_decomposition_error": float(abs(mean_global - reconstructed)),
            },
            "cells_2x2_breakdown": cells_2x2,
        },
        "all_14_st_edu_partners": partner_df.to_dict(orient="records"),
    }


def run_block7_shap_dilution_audit(df: pd.DataFrame, art_dir: Path) -> dict[str, Any]:
    print("[Block 7] Auditing CatBoost, Gradient Boosting, & Random Forest OOF TreeSHAP 15x15 Interaction Dilution...")
    out: dict[str, Any] = {
        "stratum_sample_sizes": {
            "total_N": int(len(df)),
            "edu_ge3h_n": int((df["edu_scr_3h"] == 1).sum()),
            "edu_ge3h_pct": round(100.0 * float((df["edu_scr_3h"] == 1).mean()), 2),
            "edu_lt3h_n": int((df["edu_scr_3h"] == 0).sum()),
            "edu_lt3h_pct": round(100.0 * float((df["edu_scr_3h"] == 0).mean()), 2),
        }
    }
    for key, fname, unit in [
        ("CatBoost_primary_OOF_TreeSHAP", "oof_shap_cat_full15.npz", "log_odds"),
        ("GradientBoosting_OOF_TreeSHAP", "oof_shap_gb_full15.npz", "log_odds"),
        ("RandomForest_OOF_TreeSHAP", "oof_shap_rf_full15.npz", "probability"),
    ]:
        npz_path = art_dir / fname
        if npz_path.is_file():
            npz = np.load(npz_path, allow_pickle=True)
            fnames = [str(x) for x in npz["feature_names"]]
            out[key] = audit_shap_interaction_dilution_tensor(
                df=df,
                siv=npz["shap_interaction_values"],
                fnames=fnames,
                scale_unit=unit,
            )
    return out


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run v10 major-revision comorbidity, heterogeneity, SAS-SV item-overlap, and survey-weighted suite."
    )
    parser.add_argument(
        "--raw-xlsx",
        type=Path,
        default=Path(os.environ.get("NMHSK_RAW_DATA_PATH", "")),
        help="Path to authorized NMHSK-CA 2022 raw Excel/CSV microdata file (or set NMHSK_RAW_DATA_PATH).",
    )
    parser.add_argument(
        "--input-parquet",
        type=Path,
        default=None,
        help="Optional path to analytic parquet produced by 01_prepare_dataset.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output root directory (git-ignored; defaults to ./outputs or ODD_OUTPUT_DIR).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=8,
        help="Number of parallel worker processes for SAS-SV nested CV sensitivity runs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not str(args.raw_xlsx) or str(args.raw_xlsx) == ".":
        raise SystemExit(
            "ERROR: Raw NMHSK-CA 2022 microdata path required (--raw-xlsx /path/to/adolescents_data.xlsx "
            "or set NMHSK_RAW_DATA_PATH). For a zero-data smoke test, run: python scripts/verify_synthetic_demo.py"
        )
    if not args.raw_xlsx.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {args.raw_xlsx}")

    out_root = args.output_dir.resolve()
    in_pq = (
        args.input_parquet.resolve()
        if args.input_parquet is not None
        else (out_root / "processed" / "odd_psu_analytic_n3382.parquet")
    )
    if not in_pq.is_file():
        raise SystemExit(f"ERROR: Analytic parquet not found at {in_pq}. Run 01_prepare_dataset.py first.")

    t0 = time.time()
    if args.raw_xlsx.suffix.lower() in (".xlsx", ".xls"):
        raw_all = pd.read_excel(args.raw_xlsx)
    else:
        raw_all = pd.read_csv(args.raw_xlsx)
    df = pd.read_parquet(in_pq)

    b1 = run_block1_strobe_and_survey_table1(raw_all, df, enforce_exact_n3382=True)
    b2 = run_block2_coprimary_and_main_models(df, enforce_exact_n3382=True)
    b3 = run_block3_heterogeneity_tests(df, enforce_exact_n3382=True)
    b4 = run_block4_cells_strata_reri_gcomp(df, n_boot=2000)
    b5 = run_block5_sas_sv_item_overlap(raw_all, df, n_workers=max(1, args.n_workers), run_ml=True, n_splits=5, n_boot=2000)
    b6 = run_block6_comorbidity_and_caregiver_mental_health(raw_all, df)
    b7 = run_block7_shap_dilution_audit(df, out_root / "artifacts_ml")

    payload = {
        "metadata": {
            "version": "v10_major_revision_analyses",
            "raw_source_filename": args.raw_xlsx.name,
            "analytic_parquet_filename": in_pq.name,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "block1_strobe_denominators_and_survey_table1": b1,
        "block2_coprimary_current_odd_and_main_models": b2,
        "block3_formal_heterogeneity_tests": b3,
        "block4_cell_counts_stratum_aors_reri_and_gcomp_rd": b4,
        "block5_sas_sv_item_overlap_sensitivity": b5,
        "block6_psychiatric_comorbidity_and_caregiver_phq10": b6,
        "block7_shap_interaction_dilution_audit": b7,
    }

    json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    assert_zero_middle_dots(json_text)

    out_json = out_root / "results" / "v10_major_revision_analyses.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json_text, encoding="utf-8")
    print(f"[OK] Saved v10 major-revision suite ({len(json_text):,} bytes) -> {out_json} in {payload['metadata']['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
