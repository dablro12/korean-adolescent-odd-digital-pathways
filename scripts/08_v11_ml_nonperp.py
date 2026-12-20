#!/usr/bin/env python3
"""v11 Tier B ML: 13 non-perpetration predictors as co-primary across all 8 classifiers,
paired bootstrap, cross-classifier tests, subgroup AUROC, calibration CIs, pure-ODD ML.
Output: results/v11_ml_nonperp.json and artifacts_ml/v11_oof_nonperp.npz
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(ROOT / "outputs")))
(OUT_ROOT / "results").mkdir(parents=True, exist_ok=True)
(OUT_ROOT / "artifacts_ml").mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("m02", str(ROOT / "scripts" / "02_train_ml_and_shap.py"))
m02 = importlib.util.module_from_spec(spec)
sys.modules["m02"] = m02
spec.loader.exec_module(m02)

B = 2000


def cal(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p))
    sl = sm.Logit(y, sm.add_constant(lg)).fit(disp=False)
    it = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lg).fit()
    return dict(slope=float(sl.params[1]), slope_ci=[float(x) for x in sl.conf_int()[1]],
                citl=float(it.params[0]), citl_ci=[float(x) for x in it.conf_int()[0]], brier=float(np.mean((p - y) ** 2)))


def nb(y, p, pt=0.10):
    n = len(y); pred = p >= pt
    tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
    return float(tp / n - fp / n * pt / (1 - pt))


def boot_pair(y, pa, pb, B=B, seed=42):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    d = np.empty(B)
    for i in range(B):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d[i] = roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix])
    obs = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    p = float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B))
    return dict(delta=float(obs), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p=p)


def auc_ci(y, p, B=B, seed=42):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    a = np.empty(B)
    for i in range(B):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a[i] = roc_auc_score(y[ix], p[ix])
    return float(roc_auc_score(y, p)), [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def run_set(df, y, feats, specs, splits, names):
    out = {}
    for nm in names:
        print("  run", nm, len(feats), flush=True)
        r = m02.run_nested_cv_for_model(df=df, y=y, feature_cols=feats, model_name=nm, model_spec=specs[nm],
                                        outer_splits=splits, inner_seed=m02.INNER_SEED, extract_treeshap=False)
        out[nm] = r["oof_prob"]
    return out


def main():
    df = pd.read_parquet(OUT_ROOT / "processed" / "odd_psu_analytic_n3382.parquet")
    cb = json.loads((OUT_ROOT / "processed" / "codebook_15vars.json").read_text(encoding="utf-8"))
    f15, f13, f12 = list(cb["ml_15_features"]), list(cb["ml_13_nonperp_with_psu"]), list(cb["ml_12_nonperp_no_psu"])
    y = df["ODD_CP"].to_numpy(dtype=int)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=m02.OUTER_SEED).split(df[f15], y))
    specs = m02.get_classifier_specs()
    names = list(m02.CLASSIFIER_ORDER)
    res = {}
    p13 = run_set(df, y, f13, specs, splits, names)
    p12 = run_set(df, y, f12, specs, splits, names)
    rows = {}
    for nm in names:
        a13, c13 = auc_ci(y, p13[nm]); a12, c12 = auc_ci(y, p12[nm])
        rows[nm] = dict(auroc13=a13, auroc13_ci=c13, auroc12=a12, auroc12_ci=c12, delta=boot_pair(y, p13[nm], p12[nm]),
                        auprc13=float(average_precision_score(y, p13[nm])), auprc12=float(average_precision_score(y, p12[nm])),
                        cal13=cal(y, p13[nm]), nb10_13=nb(y, p13[nm]), nb10_12=nb(y, p12[nm]))
    res["nonperp_all8"] = rows
    res["cross_classifier_13"] = {f"{a}_vs_{b}": boot_pair(y, p13[a], p13[b]) for a, b in
                                  [("CatBoost", "Logistic Regression"), ("CatBoost", "Random Forest"), ("Logistic Regression", "Random Forest")]}
    sub = {}
    groups = {"male": df.sex_female == 0, "female": df.sex_female == 1, "age12_14": df.age < 15, "age15_17": df.age >= 15,
              "parent_hs_or_less": df.parent_edu_college == 0, "parent_college": df.parent_edu_college == 1}
    for nm in ["CatBoost", "Logistic Regression"]:
        sub[nm] = {}
        for g, mask in groups.items():
            m = mask.fillna(False).to_numpy()
            yy, pp = y[m], p13[nm][m]
            if yy.sum() >= 5:
                a, c = auc_ci(yy, pp, B=1000)
                sub[nm][g] = dict(n=int(m.sum()), events=int(yy.sum()), auroc13=a, ci=c, auprc13=float(average_precision_score(yy, pp)))
    res["subgroup_13"] = sub
    # calibration curve for GNB etc. (13-feature OOF)
    curves = {}
    for nm in ["CatBoost", "Logistic Regression", "Random Forest", "Gaussian Naive Bayes"]:
        q = pd.qcut(p13[nm], 10, duplicates="drop")
        g = pd.DataFrame({"p": p13[nm], "y": y, "q": q}).groupby("q", observed=True).agg(mean_p=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
        curves[nm] = g.reset_index(drop=True).to_dict(orient="list")
    res["calibration_deciles_13"] = curves
    np.savez_compressed(OUT_ROOT / "artifacts_ml" / "v11_oof_nonperp.npz", **{f"p13_{k.replace(' ', '_')}": v for k, v in p13.items()}, **{f"p12_{k.replace(' ', '_')}": v for k, v in p12.items()})
    (OUT_ROOT / "results" / "v11_ml_nonperp.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("saved nonperp", flush=True)

    # pure ODD (exclude lifetime CD)
    pure = df[df["CD_CP"] == 0].reset_index(drop=True)
    yp = pure["ODD_CP"].to_numpy(dtype=int)
    sp = list(StratifiedKFold(5, shuffle=True, random_state=m02.OUTER_SEED).split(pure[f15], yp))
    pr = {}
    for nm in ["CatBoost", "Logistic Regression", "Random Forest"]:
        for tag, feats in [("f15", f15), ("f13", f13)]:
            p = run_set(pure, yp, feats, specs, sp, [nm])[nm]
            a, c = auc_ci(yp, p, B=1000)
            pr[f"{nm}_{tag}"] = dict(n=len(pure), events=int(yp.sum()), auroc=a, ci=c, auprc=float(average_precision_score(yp, p)))
    res["pure_odd_ml"] = pr
    (OUT_ROOT / "results" / "v11_ml_nonperp.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("saved pure", flush=True)


if __name__ == "__main__":
    main()
