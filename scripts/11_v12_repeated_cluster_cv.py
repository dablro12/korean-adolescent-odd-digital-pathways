#!/usr/bin/env python3
"""v12: repeated survey-cluster-grouped CV (20 repeats) with cluster-bootstrap CIs, treat-all decision curves,
13 non-perpetration predictors. Fixed hyperparameters (no tuning) to isolate split variance.
Output: results/v12_repeated_cluster_cv.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
import os
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(ROOT / "outputs")))
R, B = 20, 1000


def nb(y, p, pt):
    n = len(y); pr = p >= pt
    return float(((pr & (y == 1)).sum() - (pr & (y == 0)).sum() * pt / (1 - pt)) / n)


def main():
    df = pd.read_parquet(OUT_ROOT / "processed" / "odd_psu_analytic_n3382.parquet")
    cb = json.loads((OUT_ROOT / "processed" / "codebook_15vars.json").read_text())
    f13, f12 = list(cb["ml_13_nonperp_with_psu"]), list(cb["ml_12_nonperp_no_psu"])
    y = df.ODD_CP.to_numpy(int); g = df.cluster.to_numpy()
    models = {
        "Logistic Regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "HistGradientBoosting": lambda: make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=0)),
    }
    out = {}
    oof = {}
    for nm, mk in models.items():
        for tag, feats in (("f13", f13), ("f12", f12)):
            P = np.zeros((R, len(df))); aucs = []
            for r in range(R):
                cv = StratifiedGroupKFold(5, shuffle=True, random_state=100 + r)
                for tr, te in cv.split(df[feats], y, g):
                    m = mk().fit(df.iloc[tr][feats], y[tr])
                    P[r, te] = m.predict_proba(df.iloc[te][feats])[:, 1]
                aucs.append(roc_auc_score(y, P[r]))
            oof[(nm, tag)] = P.mean(0)
            out[f"{nm}_{tag}"] = dict(auroc_mean_over_repeats=float(np.mean(aucs)), auroc_sd_over_repeats=float(np.std(aucs, ddof=1)))
            print(nm, tag, np.mean(aucs), flush=True)
    rng = np.random.default_rng(42)
    cl = np.unique(g); idx = {c_: np.flatnonzero(g == c_) for c_ in cl}
    stats = {k: [] for k in ["LR13", "HGB13", "LR_d", "HGB_d"] + [f"nb_LR_{t}" for t in (5, 10, 15, 20)] + [f"nb_all_{t}" for t in (5, 10, 15, 20)]}
    for _ in range(B):
        ix = np.concatenate([idx[c_] for c_ in rng.choice(cl, len(cl))])
        yy = y[ix]
        if yy.sum() < 10: continue
        a = {k: roc_auc_score(yy, oof[k][ix]) for k in oof}
        stats["LR13"].append(a[("Logistic Regression", "f13")]); stats["HGB13"].append(a[("HistGradientBoosting", "f13")])
        stats["LR_d"].append(a[("Logistic Regression", "f13")] - a[("Logistic Regression", "f12")])
        stats["HGB_d"].append(a[("HistGradientBoosting", "f13")] - a[("HistGradientBoosting", "f12")])
        for t in (5, 10, 15, 20):
            stats[f"nb_LR_{t}"].append(nb(yy, oof[("Logistic Regression", "f13")][ix], t / 100))
            stats[f"nb_all_{t}"].append(nb(yy, np.ones(len(yy)), t / 100))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["cluster_bootstrap"] = {k: dict(mean=float(np.mean(v)), ci=ci(v)) for k, v in stats.items()}
    out["pooled_point"] = {f"{k[0]}_{k[1]}": float(roc_auc_score(y, v)) for k, v in oof.items()}
    out["n_repeats"] = R; out["n_boot"] = B
    (OUT_ROOT / "results" / "v12_repeated_cluster_cv.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
