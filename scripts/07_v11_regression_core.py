#!/usr/bin/env python3
"""v11 Tier B core regression: locked primary specification, cluster-robust SE,
Holm/BH-FDR, Firth, crude ORs, cutoff sensitivity, caregiver ODD cross-informant.
Read-only access to raw xlsx. Output: <ODD_OUTPUT_DIR>/results/v11_regression_core.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import roc_auc_score, cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("NMHSK_RAW_DATA_PATH", ""))
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(ROOT / "outputs")))
OUT = OUT_ROOT / "results" / "v11_regression_core.json"

BASE = "age + sex_female + income_100m + parent_edu_college + psu_z + edu_scr_3h + sch_vic + cyb_vic"
M2 = BASE + " + acad_decline + edu_scr_3h:parent_edu_college + edu_scr_3h:acad_decline + edu_scr_3h:sch_vic"
INTS = ["edu_scr_3h:parent_edu_college", "edu_scr_3h:acad_decline", "edu_scr_3h:sch_vic"]
ODD8 = ["KDBDRS_03_4", "KDBDRS_03_2", "KDBDRS_02_10", "KDBDRS_01_3", "KDBDRS_02_4", "KDBDRS_04_5", "KDBDRS_02_2", "KDBDRS_02_1"]


def load() -> pd.DataFrame:
    pq = pd.read_parquet(OUT_ROOT / "processed" / "odd_psu_analytic_n3382.parquet")
    if not RAW.is_file():
        raise SystemExit("Set NMHSK_RAW_DATA_PATH to the authorized NMHSK-CA 2022 adolescent xlsx (restricted; never commit).")
    raw = pd.read_excel(RAW)
    raw = raw[raw["UserType"] == 2].reset_index(drop=True)
    assert len(raw) == len(pq) == 3382
    assert (raw["ID"].values == pq["ID"].values).all()
    pq["kdbdrs_odd8"] = raw[ODD8].sum(axis=1).values
    for c in ODD8:
        pq[c] = raw[c].values
    pq["cs3_sleep"] = raw["CS3"].values
    pq["grade_code"] = raw["ksQ13_t"].values
    pq["high_school"] = (raw["ksQ13_t"].values >= 12).astype(int)
    pq["extra_in"] = raw["ksQ17_t"].values
    pq["extra_out"] = (raw["ksQ21_1_t"].values != 9998).astype(int)
    pq["st_edu_ord"] = raw["ST1_4"].values
    pq["MoodD_C"] = raw["MoodD_C"].values
    pq["AnxD_C"] = raw["AnxD_C"].values
    return pq


def tidy(res, keys=None):
    ci = res.conf_int()
    out = {}
    for k in res.params.index:
        if keys and k not in keys:
            continue
        out[k] = dict(beta=float(res.params[k]), se=float(res.bse[k]), p=float(res.pvalues[k]),
                      aor=float(np.exp(res.params[k])), ci_low=float(np.exp(ci.loc[k, 0])), ci_high=float(np.exp(ci.loc[k, 1])))
    return out


def fit(formula, d, robust=True):
    m = smf.logit(formula, data=d)
    if robust:
        return m.fit(disp=False, cov_type="cluster", cov_kwds={"groups": d["cluster"].values}, maxiter=200)
    return m.fit(disp=False, maxiter=200)


def firth(formula, d, maxit=200, tol=1e-10):
    y, X = smf.logit(formula, data=d).endog, smf.logit(formula, data=d).exog
    names = smf.logit(formula, data=d).exog_names
    beta = np.zeros(X.shape[1])
    for _ in range(maxit):
        eta = X @ beta
        pi = 1 / (1 + np.exp(-eta))
        W = pi * (1 - pi)
        XtWX = X.T @ (X * W[:, None])
        inv = np.linalg.inv(XtWX)
        h = np.einsum("ij,jk,ik->i", X, inv, X) * W
        U = X.T @ (y - pi + h * (0.5 - pi))
        step = inv @ U
        # step halving
        mx = np.abs(step).max()
        if mx > 5:
            step *= 5 / mx
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    eta = X @ beta
    pi = 1 / (1 + np.exp(-eta))
    W = pi * (1 - pi)
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    out = {}
    for i, n in enumerate(names):
        out[n] = dict(beta=float(beta[i]), se=float(se[i]), p=float(p[i]), aor=float(np.exp(beta[i])),
                      ci_low=float(np.exp(beta[i] - 1.96 * se[i])), ci_high=float(np.exp(beta[i] + 1.96 * se[i])))
    return out, float(np.abs(step).max())


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def bh(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); prev = 1
    for r in range(m - 1, -1, -1):
        i = o[r]; prev = min(prev, p[i] * m / (r + 1)); adj[i] = prev
    return adj


def c_stat(res, d, y):
    return float(roc_auc_score(d[y], res.predict(d)))


def optimism(formula, d, y, B=500, seed=42):
    rng = np.random.default_rng(seed)
    cl = d["cluster"].unique()
    grp = {c: idx for c, idx in d.groupby("cluster").indices.items()}
    base = fit(formula, d, robust=False)
    app = c_stat(base, d, y)
    opts = []
    for _ in range(B):
        sel = rng.choice(cl, len(cl), replace=True)
        idx = np.concatenate([grp[c] for c in sel])
        bs = d.iloc[idx].reset_index(drop=True)
        try:
            mb = smf.logit(formula, data=bs).fit(disp=False, maxiter=100)
            opts.append(roc_auc_score(bs[y], mb.predict(bs)) - roc_auc_score(d[y], mb.predict(d)))
        except Exception:
            continue
    return dict(apparent=app, optimism=float(np.mean(opts)), optimism_corrected=app - float(np.mean(opts)), n_boot=len(opts))


def main():
    d0 = load()
    life = d0.dropna(subset=["parent_edu_college"]).copy()
    life["y"] = life["ODD_CP"].astype(int)
    cur = life[(life["ODD_P"] == 0)].copy()
    cur["y"] = cur["ODD_C"].astype(int)
    past = life[(life["ODD_C"] == 0)].copy()
    past["y"] = past["ODD_P"].astype(int)
    res = {"n": dict(life=len(life), life_ev=int(life.y.sum()), cur=len(cur), cur_ev=int(cur.y.sum()), past=len(past), past_ev=int(past.y.sum()))}
    print(res["n"])

    # Block 1: primary models, cluster-robust vs iid
    blk = {}
    primary_p = {}
    for tag, d in [("lifetime", life), ("current", cur)]:
        m1 = fit("y ~ " + BASE, d); m1i = fit("y ~ " + BASE, d, False)
        m2 = fit("y ~ " + M2, d); m2i = fit("y ~ " + M2, d, False)
        blk[tag] = dict(
            model1_cluster=tidy(m1), model1_iid=tidy(m1i), model2_cluster=tidy(m2), model2_iid=tidy(m2i),
            model2_firth=firth("y ~ " + M2, d)[0],
            model1_optimism=optimism("y ~ " + BASE, d, "y"), model2_optimism=optimism("y ~ " + M2, d, "y"),
            model2_k=len(m2.params) - 1, epv=float(d.y.sum() / (len(m2.params) - 1)),
        )
        blk[tag]["model2_LRT_3df_vs_main"] = None
        main = fit("y ~ " + BASE + " + acad_decline", d, False)
        lrt = 2 * (m2i.llf - main.llf)
        blk[tag]["model2_LRT_3df_vs_main"] = dict(chi2=float(lrt), p=float(1 - stats.chi2.cdf(lrt, 3)))
        primary_p[tag] = [m2.pvalues[k] for k in INTS]
        # crude ORs
        crude = {}
        for v in ["age", "sex_female", "income_100m", "parent_edu_college", "psu_z", "edu_scr_3h", "acad_decline", "sch_vic", "cyb_vic"]:
            crude[v] = tidy(fit(f"y ~ {v}", d), [v])[v]
        blk[tag]["crude_cluster_robust"] = crude
        print(tag, "done", flush=True)
    allp = primary_p["lifetime"] + primary_p["current"]
    hp, bp = holm(allp), bh(allp)
    labels = [f"{t}:{k}" for t in ("lifetime", "current") for k in INTS]
    blk["multiplicity_6_tests"] = {l: dict(p_raw=float(a), holm=float(h), bh_q=float(b)) for l, a, h, b in zip(labels, allp, hp, bp)}
    pl = primary_p["lifetime"]
    blk["multiplicity_3_lifetime"] = {k: dict(p_raw=float(a), holm=float(h), bh_q=float(b)) for k, a, h, b in zip(INTS, pl, holm(pl), bh(pl))}
    res["block1_primary"] = blk

    # Firth for past-only + current comorbidity
    res["firth_past_model2"] = firth("y ~ " + M2, past)[0]
    res["past_model2_cluster"] = tidy(fit("y ~ " + M2, past))

    # cutoff sensitivity
    cs = {}
    for tag, d in [("lifetime", life), ("current", cur)]:
        d = d.copy()
        for nm, thr in [("ge1h", 2), ("ge3h", 3), ("ge5h", 4)]:
            d["exp"] = (d["st_edu_ord"] >= thr).astype(int)
            f = ("y ~ age + sex_female + income_100m + parent_edu_college + psu_z + sch_vic + cyb_vic + acad_decline + exp"
                 " + exp:parent_edu_college + exp:acad_decline + exp:sch_vic")
            m = fit(f, d)
            cs[f"{tag}_{nm}"] = dict(prevalence_exposed=float(d.exp.mean()), terms=tidy(m, ["exp:parent_edu_college", "exp:acad_decline", "exp:sch_vic", "exp"]))
        f = ("y ~ age + sex_female + income_100m + parent_edu_college + psu_z + sch_vic + cyb_vic + acad_decline + st_edu_ord"
             " + st_edu_ord:parent_edu_college + st_edu_ord:acad_decline + st_edu_ord:sch_vic")
        cs[f"{tag}_ordinal_trend"] = tidy(fit(f, d), ["st_edu_ord", "st_edu_ord:parent_edu_college", "st_edu_ord:acad_decline", "st_edu_ord:sch_vic"])
    res["block1_cutoff_sensitivity"] = cs

    # design diagnostics
    w = d0["wt_s"].values
    cl = d0.groupby("cluster").size()
    res["block1_design"] = dict(
        cluster_size=dict(n=int(len(cl)), mean=float(cl.mean()), sd=float(cl.std()), median=float(cl.median()), q1=float(cl.quantile(.25)), q3=float(cl.quantile(.75)), min=int(cl.min()), max=int(cl.max())),
        weights=dict(mean=float(w.mean()), sd=float(w.std()), cv=float(w.std() / w.mean()), min=float(w.min()), median=float(np.median(w)), max=float(w.max()),
                     kish_neff=float(w.sum() ** 2 / (w ** 2).sum()), kish_deff=float(1 + (w.std() / w.mean()) ** 2)))
    cells = {}
    for mod in ["parent_edu_college", "acad_decline", "sch_vic"]:
        for e in (0, 1):
            for mv in (0, 1):
                s = life[(life.edu_scr_3h == e) & (life[mod] == mv)]
                cells[f"{mod}_edu{e}_mod{mv}"] = dict(n=int(len(s)), mean_wt=float(s.wt_s.mean()), events=int(s.y.sum()))
    res["block1_weight_by_cell"] = cells
    tp = d0.copy()
    both = tp["father_edu_college"].notna() & tp["mother_edu_college"].notna()
    sel = {}
    for nm, s in [("two_parent", tp[both]), ("other", tp[~both])]:
        sel[nm] = dict(n=int(len(s)), odd=int(s.ODD_CP.sum()), odd_pct=float(s.ODD_CP.mean() * 100), age=float(s.age.mean()), female=float(s.sex_female.mean() * 100),
                       psu=float(s.psu_total.mean()), edu3h=float(s.edu_scr_3h.mean() * 100))
    res["block1_two_parent_selection"] = sel

    # Block 5: caregiver ODD cross-informant
    o = d0
    odd = o["ODD_CP"].values
    g = {}
    for nm, mask in [("never", o.ODD_CP == 0), ("lifetime", o.ODD_CP == 1), ("current", o.ODD_C == 1), ("past_only", (o.ODD_P == 1) & (o.ODD_C == 0))]:
        s = o.loc[mask, "kdbdrs_odd8"]
        g[nm] = dict(n=int(len(s)), mean=float(s.mean()), sd=float(s.std()), median=float(s.median()), q1=float(s.quantile(.25)), q3=float(s.quantile(.75)))
    a = o.loc[o.ODD_CP == 1, "kdbdrs_odd8"]; b = o.loc[o.ODD_CP == 0, "kdbdrs_odd8"]
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    dd = (a.mean() - b.mean()) / sp
    se_d = np.sqrt((len(a) + len(b)) / (len(a) * len(b)) + dd ** 2 / (2 * (len(a) + len(b))))
    items = o[ODD8]; k = len(ODD8)
    alpha = k / (k - 1) * (1 - items.var().sum() / items.sum(axis=1).var())
    boots = []
    rng = np.random.default_rng(42)
    for _ in range(1000):
        ix = rng.integers(0, len(o), len(o)); boots.append(roc_auc_score(o.ODD_CP.values[ix], o.kdbdrs_odd8.values[ix]))
    cur_mask = o.ODD_P == 0
    auc_cur = roc_auc_score(o.loc[cur_mask, "ODD_C"], o.loc[cur_mask, "kdbdrs_odd8"])
    agree = {}
    for cut in (3, 4, 5, 6):
        yc = (o.kdbdrs_odd8 >= cut).astype(int)
        tn = ((yc == 0) & (o.ODD_CP == 0)).sum(); tpn = ((yc == 1) & (o.ODD_CP == 1)).sum()
        agree[f"ge{cut}"] = dict(n_pos=int(yc.sum()), pct=float(yc.mean() * 100), kappa_life=float(cohen_kappa_score(o.ODD_CP, yc)),
                                 kappa_current=float(cohen_kappa_score(o.ODD_C, yc)), sens=float(tpn / (o.ODD_CP == 1).sum()), spec=float(tn / (o.ODD_CP == 0).sum()))
    res["block5_caregiver_agreement"] = dict(alpha=float(alpha), groups=g, cohen_d=float(dd), d_ci=[float(dd - 1.96 * se_d), float(dd + 1.96 * se_d)],
                                              welch_p=float(stats.ttest_ind(a, b, equal_var=False).pvalue), mwu_p=float(stats.mannwhitneyu(a, b).pvalue),
                                              auroc_life=float(roc_auc_score(odd, o.kdbdrs_odd8)), auroc_life_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                              auroc_current_vs_never=float(auc_cur), thresholds=agree)
    cg = {}
    for nm, ycol in [("dual_ge3", (life.ODD_CP == 1) & (life.kdbdrs_odd8 >= 3)), ("dual_ge4", (life.ODD_CP == 1) & (life.kdbdrs_odd8 >= 4)),
                     ("caregiver_only_ge4", life.kdbdrs_odd8 >= 4), ("caregiver_only_ge5", life.kdbdrs_odd8 >= 5)]:
        dd_ = life.copy(); dd_["y"] = ycol.astype(int).values
        m1 = fit("y ~ " + BASE, dd_); m2 = fit("y ~ " + M2, dd_); mf = firth("y ~ " + M2, dd_)[0]
        cg[nm] = dict(events=int(dd_.y.sum()), model1=tidy(m1, ["psu_z", "edu_scr_3h", "cyb_vic", "sch_vic"]), model2=tidy(m2, ["psu_z", "cyb_vic"] + INTS), model2_firth={k: mf[k] for k in INTS})
    dd_ = life.copy(); dd_["lg"] = np.log1p(dd_.kdbdrs_odd8)
    ols = smf.ols("lg ~ " + M2, data=dd_).fit(cov_type="cluster", cov_kwds={"groups": dd_.cluster.values})
    cg["continuous_log1p_ols"] = {k: dict(beta=float(ols.params[k]), p=float(ols.pvalues[k])) for k in ["psu_z", "cyb_vic"] + INTS}
    res["block5_caregiver_regression"] = cg

    # Block 6 confounders
    cf = {}
    for tag, d in [("lifetime", life), ("current", cur)]:
        f = "y ~ " + M2 + " + cs3_sleep + high_school + extra_in + extra_out"
        cf[f"{tag}_sleep_school_activity"] = tidy(fit(f, d), ["psu_z", "cyb_vic", "cs3_sleep", "high_school", "extra_in", "extra_out"] + INTS)
        cf[f"{tag}_current_mood_anx"] = tidy(fit("y ~ " + M2 + " + MoodD_C + AnxD_C", d), ["psu_z", "MoodD_C", "AnxD_C"] + INTS)
    res["block6_confounders"] = cf
    ov = {}
    for g_, s in [("ODD", o[o.ODD_CP == 1]), ("NoODD", o[o.ODD_CP == 0])]:
        ov[g_] = dict(n=len(s), sch_vic=int(s.sch_vic.sum()), sch_perp=int(s.sch_perp.sum()), cyb_vic=int(s.cyb_vic.sum()), cyb_perp=int(s.cyb_perp.sum()),
                      vic_and_perp_sch=int(((s.sch_vic == 1) & (s.sch_perp == 1)).sum()), cyb_vic_and_sch_vic=int(((s.cyb_vic == 1) & (s.sch_vic == 1)).sum()))
    res["block6_bully_victim_overlap"] = ov

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
