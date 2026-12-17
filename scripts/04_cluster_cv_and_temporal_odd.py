#!/usr/bin/env python3
"""Step 4: Survey-Cluster-Grouped Nested 5x5 Cross-Validation & Temporal ODD Disaggregation.

Implements two key robustness evaluations for the manuscript:
  1. Complex-Survey Cluster-Grouped Nested 5x5 Cross-Validation
     (`StratifiedGroupKFold` grouped strictly on the 1,090 survey clusters [`cluster`] at BOTH
     outer and inner 5-fold splits, zero survey-cluster overlap across train/validation or train/test)
     + 2,000-replicate whole-cluster resampled paired bootstrap (`w/ PSU` vs `w/o PSU`)
     across all 8 supervised classifiers (`Supplementary Table 3`).
  2. Clean Never-ODD Control (`n = 3,178`) Temporal Disaggregation of Hierarchical Logistic
     Regression (`Model 2`, `Supplementary Table 9` Columns C1-C2):
       - Lifetime ODD (`n = 177` vs Never-ODD `n = 3,178`; `N = 3,355`, `EPV = 17.7`)
       - Current Active ODD (`n = 115` vs Clean Never-ODD `n = 3,178`; `N = 3,293`, `EPV = 11.5`)
       - Past-Only ODD (`n = 62` vs Clean Never-ODD `n = 3,178`; `N = 3,240`, `EPV = 6.2`
         joint and `EPV = 7.8-8.9` single-modifier verification).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import statsmodels.formula.api as smf

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(REPO_ROOT / "outputs")))

_SPEC_M2 = importlib.util.spec_from_file_location(
    "ml_step2_mod",
    str(REPO_ROOT / "scripts" / "02_train_ml_and_shap.py"),
)
assert _SPEC_M2 and _SPEC_M2.loader
m2 = importlib.util.module_from_spec(_SPEC_M2)
sys.modules["ml_step2_mod"] = m2
_SPEC_M2.loader.exec_module(m2)

ML_15_COLS = [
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
ML_14_COLS = [c for c in ML_15_COLS if c != "psu_total"]

DISPLAY_MODEL_ORDER = [
    "CatBoost",
    "Linear SVM",
    "Logistic Regression",
    "XGBoost",
    "Random Forest",
    "Gradient Boosting",
    "HistGradientBoosting",
    "Gaussian Naive Bayes",
]


def _run_grouped_nested_cv_one(
    args: tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str], str]
) -> tuple[str, int, dict[str, Any]]:
    df, y, groups, feature_cols, model_name = args
    specs = m2.get_classifier_specs()
    model_spec = specs[model_name]
    scale_cont = bool(model_spec["scale_continuous"])
    configs = model_spec["configs"]

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    outer_splits = list(outer_cv.split(df[feature_cols], y, groups))

    n = len(df)
    oof_prob = np.zeros(n, dtype=np.float64)
    oof_pred_youden = np.zeros(n, dtype=np.int64)
    fold_aurocs: list[float] = []
    fold_auprcs: list[float] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0, f"Outer survey-cluster leakage in fold {fold_idx}"
        X_tr = df.iloc[tr_idx]
        y_tr = y[tr_idx]
        g_tr = groups[tr_idx]
        X_te = df.iloc[te_idx]
        y_te = y[te_idx]

        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        inner_splits = list(inner_cv.split(X_tr[feature_cols], y_tr, g_tr))
        for in_tr, in_va in inner_splits:
            assert len(set(g_tr[in_tr]) & set(g_tr[in_va])) == 0, "Inner survey-cluster leakage"

        best_cfg_idx = -1
        best_auroc = -np.inf
        best_auprc = -np.inf
        best_inner_oof = np.zeros(len(X_tr), dtype=np.float64)

        for cfg_idx, cfg in enumerate(configs):
            est = cfg["estimator"]
            if hasattr(est, "set_params") and "allow_writing_files" in est.get_params():
                est.set_params(allow_writing_files=False)
            inner_oof = np.zeros(len(X_tr), dtype=np.float64)
            for in_tr, in_va in inner_splits:
                pipe = m2.make_pipeline(feature_cols, scale_cont, est)
                pipe.fit(X_tr.iloc[in_tr], y_tr[in_tr])
                inner_oof[in_va] = pipe.predict_proba(X_tr.iloc[in_va])[:, 1]
            in_auroc = float(roc_auc_score(y_tr, inner_oof))
            in_auprc = float(average_precision_score(y_tr, inner_oof))
            if (in_auroc > best_auroc + 1e-12) or (abs(in_auroc - best_auroc) <= 1e-12 and in_auprc > best_auprc):
                best_cfg_idx = cfg_idx
                best_auroc = in_auroc
                best_auprc = in_auprc
                best_inner_oof = inner_oof.copy()

        chosen_est = configs[best_cfg_idx]["estimator"]
        if hasattr(chosen_est, "set_params") and "allow_writing_files" in chosen_est.get_params():
            chosen_est.set_params(allow_writing_files=False)
        tau_k = m2.select_youden_threshold(y_tr, best_inner_oof)

        outer_pipe = m2.make_pipeline(feature_cols, scale_cont, chosen_est)
        outer_pipe.fit(X_tr, y_tr)
        te_prob = outer_pipe.predict_proba(X_te)[:, 1]
        te_pred = (te_prob >= tau_k).astype(np.int64)

        oof_prob[te_idx] = te_prob
        oof_pred_youden[te_idx] = te_pred
        fold_aurocs.append(float(roc_auc_score(y_te, te_prob)))
        fold_auprcs.append(float(average_precision_score(y_te, te_prob)))

    eval_summary = m2.evaluate_oof_predictions(y, oof_prob, oof_pred_youden)
    return (
        model_name,
        len(feature_cols),
        {
            "oof_prob": oof_prob,
            "metrics": eval_summary,
            "fold_mean_auroc": float(np.mean(fold_aurocs)),
            "fold_sd_auroc": float(np.std(fold_aurocs, ddof=1)),
            "fold_mean_auprc": float(np.mean(fold_auprcs)),
            "fold_sd_auprc": float(np.std(fold_auprcs, ddof=1)),
        },
    )


def psu_cluster_paired_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    prob_with: np.ndarray,
    prob_without: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """2,000-replicate outcome-stratified whole-survey-cluster bootstrap."""
    uniq_clusters = np.unique(groups)
    cluster_to_idx = {c: np.flatnonzero(groups == c) for c in uniq_clusters}
    pos_clusters = np.array([c for c in uniq_clusters if y[cluster_to_idx[c]].sum() > 0])
    neg_clusters = np.array([c for c in uniq_clusters if y[cluster_to_idx[c]].sum() == 0])

    rng = np.random.default_rng(seed)
    auc_w = np.empty(n_boot, dtype=np.float64)
    auc_wo = np.empty(n_boot, dtype=np.float64)
    deltas = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        s_pos = rng.choice(pos_clusters, size=len(pos_clusters), replace=True)
        s_neg = rng.choice(neg_clusters, size=len(neg_clusters), replace=True)
        idx_b = np.concatenate([cluster_to_idx[c] for c in np.concatenate([s_pos, s_neg])])
        yb = y[idx_b]
        aw = roc_auc_score(yb, prob_with[idx_b])
        awo = roc_auc_score(yb, prob_without[idx_b])
        auc_w[b] = aw
        auc_wo[b] = awo
        deltas[b] = aw - awo

    obs_w = float(roc_auc_score(y, prob_with))
    obs_wo = float(roc_auc_score(y, prob_without))
    obs_delta = obs_w - obs_wo
    p_emp = 2.0 * min(float(np.mean(deltas <= 0.0)), float(np.mean(deltas >= 0.0)))
    p_emp = max(p_emp, 1.0 / n_boot)
    se_delta = float(np.std(deltas, ddof=1))
    p_norm = float(2.0 * stats.norm.sf(abs(obs_delta) / se_delta)) if se_delta > 0 else 1.0

    return {
        "auroc_with_psu": obs_w,
        "auroc_with_ci_low": float(np.percentile(auc_w, 2.5)),
        "auroc_with_ci_high": float(np.percentile(auc_w, 97.5)),
        "auroc_without_psu": obs_wo,
        "auroc_without_ci_low": float(np.percentile(auc_wo, 2.5)),
        "auroc_without_ci_high": float(np.percentile(auc_wo, 97.5)),
        "delta_auroc": obs_delta,
        "delta_ci_low": float(np.percentile(deltas, 2.5)),
        "delta_ci_high": float(np.percentile(deltas, 97.5)),
        "p_value_cluster_boot_emp": p_emp,
        "p_value_cluster_boot_norm": p_norm,
    }


def compute_clean_temporal_odd_models(df: pd.DataFrame) -> dict[str, Any]:
    """Compare Lifetime ODD (n=177), Current ODD (n=115), and Past-Only ODD (n=62) vs clean Never-ODD (n=3,178)."""
    cc = df.dropna(subset=["parent_edu_college"]).copy()
    cc["psu_z"] = (cc["psu_total"] - cc["psu_total"].mean()) / cc["psu_total"].std(ddof=1)
    cc["ODD_past_only"] = ((cc["ODD_CP"] == 1) & (cc["ODD_C"] == 0)).astype(int)

    rhs_full = (
        "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline "
        "+ edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
    )
    rhs_base = "age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline"

    specs = [
        ("Lifetime_ODD_vs_CleanNever_n177_N3355", cc, "ODD_CP"),
        ("Current_ODD_vs_CleanNever_n115_N3293", cc[cc["ODD_past_only"] == 0].copy(), "ODD_C"),
        ("PastOnly_ODD_vs_CleanNever_n62_N3240", cc[cc["ODD_C"] == 0].copy(), "ODD_past_only"),
        ("Current_ODD_vs_AllNonCurrent_n115_N3355", cc, "ODD_C"),
    ]

    out: dict[str, Any] = {}
    for key, sub, ycol in specs:
        res_f = smf.logit(f"{ycol} ~ {rhs_full}", data=sub).fit(disp=False)
        res_b = smf.logit(f"{ycol} ~ {rhs_base}", data=sub).fit(disp=False)
        lrt_chi2 = float(2.0 * (res_f.llf - res_b.llf))
        lrt_p = float(stats.chi2.sf(lrt_chi2, df=3))
        ev = int(sub[ycol].sum())
        k = int(res_f.df_model)
        terms: dict[str, Any] = {}
        for t in res_f.params.index:
            if t == "Intercept":
                continue
            b = float(res_f.params[t])
            ci = res_f.conf_int().loc[t]
            pv = float(res_f.pvalues[t])
            terms[t] = {
                "or": float(np.exp(b)),
                "ci_low": float(np.exp(ci[0])),
                "ci_high": float(np.exp(ci[1])),
                "p": pv,
            }
        single_mods: dict[str, Any] = {}
        for mname, f_m1, f_m0, iterm in [
            (
                "Model2A_ParentCollege",
                f"{ycol} ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + edu_scr_3h:parent_edu_college",
                f"{ycol} ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
                "edu_scr_3h:parent_edu_college",
            ),
            (
                "Model2B_AcadDecline",
                f"{ycol} ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline + edu_scr_3h:acad_decline",
                f"{ycol} ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + acad_decline",
                "edu_scr_3h:acad_decline",
            ),
            (
                "Model2C_SchoolViolence",
                f"{ycol} ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic + edu_scr_3h:sch_vic",
                f"{ycol} ~ age + sex_female + parent_edu_college + psu_z + edu_scr_3h + sch_vic",
                "edu_scr_3h:sch_vic",
            ),
        ]:
            rf1 = smf.logit(f_m1, data=sub).fit(disp=False)
            rf0 = smf.logit(f_m0, data=sub).fit(disp=False)
            c2 = float(2.0 * (rf1.llf - rf0.llf))
            cp = float(stats.chi2.sf(c2, df=1))
            ci_i = rf1.conf_int().loc[iterm]
            single_mods[mname] = {
                "k": int(rf1.df_model),
                "EPV": round(ev / int(rf1.df_model), 2),
                "ror": float(np.exp(rf1.params[iterm])),
                "ci_low": float(np.exp(ci_i[0])),
                "ci_high": float(np.exp(ci_i[1])),
                "wald_p": float(rf1.pvalues[iterm]),
                "lrt_p": cp,
            }

        out[key] = {
            "nobs": int(res_f.nobs),
            "events": ev,
            "k": k,
            "EPV": round(ev / k, 2),
            "AIC": float(res_f.aic),
            "joint_3df_lrt_chi2": lrt_chi2,
            "joint_3df_lrt_p": lrt_p,
            "terms": terms,
            "single_modifier_models": single_mods,
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run 1,090-survey-cluster-grouped nested 5x5 CV (Supplementary Table 3) and clean never-ODD temporal disaggregation (Supplementary Table 9)."
    )
    p.add_argument("--input-parquet", type=Path, default=None, help="Path to analytic parquet produced by 01_prepare_dataset.py.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_ROOT, help="Output root directory (git-ignored; defaults to ./outputs or ODD_OUTPUT_DIR).")
    p.add_argument("--n-workers", type=int, default=8, help="Parallel worker processes for grouped nested CV.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_root = args.output_dir.resolve()
    in_pq = args.input_parquet.resolve() if args.input_parquet else (out_root / "processed" / "odd_psu_analytic_n3382.parquet")
    if not in_pq.is_file():
        raise SystemExit(
            f"ERROR: Analytic dataset not found at {in_pq}. Run 01_prepare_dataset.py first "
            "(or scripts/verify_synthetic_demo.py for synthetic verification)."
        )

    out_json = out_root / "results" / "cluster_cv_and_temporal_odd_checks.json"
    out_st3_csv = out_root / "tables" / "SupplementaryTable3_ClusterGrouped_NestedCV.csv"

    t0 = time.time()
    df = pd.read_parquet(in_pq)
    y = df["ODD_CP"].to_numpy(dtype=np.int64)
    groups = df["cluster"].to_numpy()

    tasks = []
    for mname in DISPLAY_MODEL_ORDER:
        tasks.append((df, y, groups, ML_15_COLS, mname))
        tasks.append((df, y, groups, ML_14_COLS, mname))

    grouped_raw: dict[tuple[str, int], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.n_workers)) as ex:
        for mname, ncols, res_d in ex.map(_run_grouped_nested_cv_one, tasks):
            grouped_raw[(mname, ncols)] = res_d
            print(
                f"[Survey-Cluster-Grouped CV] {mname:22s} ({ncols} feats): "
                f"Pooled AUROC={res_d['metrics']['auroc']:.3f}, "
                f"5-fold mean={res_d['fold_mean_auroc']:.3f}±{res_d['fold_sd_auroc']:.3f}, "
                f"AUPRC={res_d['metrics']['auprc']:.3f}"
            )

    cluster_cv_table: dict[str, Any] = {}
    st3_rows: list[dict[str, Any]] = []
    for mname in DISPLAY_MODEL_ORDER:
        r15 = grouped_raw[(mname, 15)]
        r14 = grouped_raw[(mname, 14)]
        boot = psu_cluster_paired_bootstrap(
            y=y,
            groups=groups,
            prob_with=r15["oof_prob"],
            prob_without=r14["oof_prob"],
            n_boot=2000,
            seed=42,
        )
        rec = {
            **boot,
            "auprc_with_psu": r15["metrics"]["auprc"],
            "auprc_without_psu": r14["metrics"]["auprc"],
            "fold_mean_auroc_with": r15["fold_mean_auroc"],
            "fold_sd_auroc_with": r15["fold_sd_auroc"],
            "brier_with": r15["metrics"]["brier"],
            "cal_slope_with": r15["metrics"]["cal_slope"],
            "sens_with": r15["metrics"]["youden_oof"]["sensitivity"],
            "spec_with": r15["metrics"]["youden_oof"]["specificity"],
        }
        cluster_cv_table[mname] = rec
        st3_rows.append({"Classifier": mname, **rec})

    temporal_odd = compute_clean_temporal_odd_models(df)

    payload = {
        "n_participants": int(len(df)),
        "n_odd_cases": int(y.sum()),
        "n_survey_clusters": int(len(np.unique(groups))),
        "survey_cluster_case_count_distribution": {
            str(int(k)): int(v)
            for k, v in pd.Series(df.groupby("cluster")["ODD_CP"].sum()).value_counts().sort_index().items()
        },
        "psu_cluster_grouped_nested_5x5_cv": cluster_cv_table,
        "clean_never_odd_temporal_disaggregation": temporal_odd,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_st3_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(st3_rows).to_csv(out_st3_csv, index=False)
    print(f"[OK] Saved {out_json} and {out_st3_csv} in {payload['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
