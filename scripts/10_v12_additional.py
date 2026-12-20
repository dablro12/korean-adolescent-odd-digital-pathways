#!/usr/bin/env python3
"""v12 additional analyses (reviewer v11): single-modifier cluster-robust models with stratum ORs, RERI and
absolute risk differences, stability of interactions, 18-test threshold multiplicity family, negative-control
outcomes, informant concordance groups, E-values. Output: results/v12_additional.json
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
import os
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(ROOT / "outputs")))
spec = importlib.util.spec_from_file_location("c23a", str(ROOT / "scripts" / "07_v11_regression_core.py"))
c = importlib.util.module_from_spec(spec); sys.modules["c23a"] = c; spec.loader.exec_module(c)
BASE = c.BASE
MODS = ["parent_edu_college", "acad_decline", "sch_vic"]


def lincom(res, w):
    names = list(res.params.index)
    v = np.zeros(len(names))
    for k, x in w.items():
        v[names.index(k)] = x
    b = float(v @ res.params.values)
    se = float(np.sqrt(v @ res.cov_params().values @ v))
    return b, se


def or_ci(b, se):
    return dict(aor=float(np.exp(b)), ci_low=float(np.exp(b - 1.96 * se)), ci_high=float(np.exp(b + 1.96 * se)),
                p=float(2 * (1 - stats.norm.cdf(abs(b / se)))))


def reri_delta(res, mod_name, coef_e="edu_scr_3h", coef_i=None):
    names = list(res.params.index)
    be, bm, bi = (res.params[coef_e], res.params[mod_name], res.params[coef_i])
    OR10, OR01, OR11 = np.exp(be), np.exp(bm), np.exp(be + bm + bi)
    reri = OR11 - OR10 - OR01 + 1
    g = np.zeros(len(names))
    g[names.index(coef_e)] = OR11 - OR10
    g[names.index(mod_name)] = OR11 - OR01
    g[names.index(coef_i)] = OR11
    se = float(np.sqrt(g @ res.cov_params().values @ g))
    return dict(reri=float(reri), ci_low=float(reri - 1.96 * se), ci_high=float(reri + 1.96 * se), p=float(2 * (1 - stats.norm.cdf(abs(reri / se)))))


def gcomp_rd(d, formula, mod, B=300, seed=42):
    rng = np.random.default_rng(seed)
    grp = {k: v for k, v in d.groupby("cluster").indices.items()}
    cl = np.array(list(grp.keys()))

    def est(dd):
        m = smf.logit(formula, data=dd).fit(disp=False, maxiter=100)
        out = {}
        for mv in (0, 1):
            r = []
            for e in (0, 1):
                x = dd.copy(); x["edu_scr_3h"] = e; x[mod] = mv
                r.append(float(m.predict(x).mean() * 100))
            out[mv] = r
        return out

    pt = est(d)
    bs = {0: [], 1: []}
    for _ in range(B):
        ix = np.concatenate([grp[s] for s in rng.choice(cl, len(cl))])
        try:
            e = est(d.iloc[ix].reset_index(drop=True))
            for mv in (0, 1): bs[mv].append(e[mv][1] - e[mv][0])
        except Exception:
            continue
    out = {}
    for mv in (0, 1):
        rd = pt[mv][1] - pt[mv][0]
        out[f"mod{mv}"] = dict(risk_lt3=pt[mv][0], risk_ge3=pt[mv][1], rd=rd, ci=[float(np.percentile(bs[mv], 2.5)), float(np.percentile(bs[mv], 97.5))])
    return out


def single_modifier(d, mod):
    f = "y ~ " + BASE + " + acad_decline + " + f"edu_scr_3h:{mod}"
    f = f.replace(" + acad_decline + acad_decline", " + acad_decline")
    m = c.fit(f, d)
    key = f"edu_scr_3h:{mod}"
    bi = m.params[key]; sei = m.bse[key]
    out = dict(ror=or_ci(bi, sei), n=len(d), events=int(d.y.sum()), k=len(m.params) - 1)
    b0, s0 = lincom(m, {"edu_scr_3h": 1}); b1, s1 = lincom(m, {"edu_scr_3h": 1, key: 1})
    out["stratum_m0"] = or_ci(b0, s0); out["stratum_m1"] = or_ci(b1, s1)
    if mod == "parent_edu_college":
        dd = d.copy(); dd["pc_low"] = 1 - dd["parent_edu_college"]
        f2 = f.replace("parent_edu_college", "pc_low")
        m2 = c.fit(f2, dd)
        out["reri_kv"] = reri_delta(m2, "pc_low", coef_i="edu_scr_3h:pc_low")
        out["reri_note"] = "Knol-VanderWeele lowest-risk referent (college-educated and under 3 h/day)"
    else:
        out["reri_kv"] = reri_delta(m, mod, coef_i=key)
        out["reri_note"] = "native coding (lowest-risk cell is the reference)"
    out["gcomp"] = gcomp_rd(d, f, mod)
    return out


def stability(d, mod, B=300, H=200, seed=7):
    rng = np.random.default_rng(seed)
    f = "y ~ " + BASE + " + acad_decline + " + f"edu_scr_3h:{mod}"
    f = f.replace(" + acad_decline + acad_decline", " + acad_decline")
    key = f"edu_scr_3h:{mod}"
    grp = {k: v for k, v in d.groupby("cluster").indices.items()}
    cl = np.array(list(grp.keys()))
    bsb = []
    for _ in range(B):
        ix = np.concatenate([grp[s] for s in rng.choice(cl, len(cl))])
        try:
            m = smf.logit(f, data=d.iloc[ix]).fit(disp=False, maxiter=100)
            bsb.append((m.params[key], m.pvalues[key]))
        except Exception:
            pass
    bsb = np.array(bsb)
    both = 0; n = 0
    for _ in range(H):
        perm = rng.permutation(cl); h1 = np.concatenate([grp[s] for s in perm[: len(cl) // 2]]); h2 = np.concatenate([grp[s] for s in perm[len(cl) // 2:]])
        try:
            b1 = smf.logit(f, data=d.iloc[h1]).fit(disp=False, maxiter=100).params[key]
            b2 = smf.logit(f, data=d.iloc[h2]).fit(disp=False, maxiter=100).params[key]
            n += 1; both += int(b1 > 0 and b2 > 0)
        except Exception:
            pass
    return dict(boot_pct_ror_gt1=float((bsb[:, 0] > 0).mean() * 100), boot_pct_p_lt05=float((bsb[:, 1] < 0.05).mean() * 100),
                boot_median_ror=float(np.exp(np.median(bsb[:, 0]))), split_half_both_positive_pct=float(both / max(n, 1) * 100), n_boot=len(bsb), n_split=n)


def main():
    d0 = c.load()
    life = d0.dropna(subset=["parent_edu_college"]).copy(); life["y"] = life.ODD_CP.astype(int)
    cur = life[life.ODD_P == 0].copy(); cur["y"] = cur.ODD_C.astype(int)
    cg4 = life.copy(); cg4["y"] = (cg4.kdbdrs_odd8 >= 4).astype(int)
    res = {"single_modifier": {}, "stability": {}}
    for tag, d in (("current", cur), ("lifetime", life), ("caregiver_ge4", cg4)):
        res["single_modifier"][tag] = {m: single_modifier(d, m) for m in MODS}
        print("single", tag, flush=True)
    for tag, d in (("current", cur), ("lifetime", life)):
        res["stability"][tag] = {m: stability(d, m) for m in MODS}
        print("stab", tag, flush=True)

    # 18-test threshold family Holm/BH
    core = json.loads((OUT_ROOT / "results" / "v11_regression_core.json").read_text())
    ps, labs = [], []
    for k, v in core["block1_cutoff_sensitivity"].items():
        if "ordinal" in k: continue
        for t in ("exp:parent_edu_college", "exp:acad_decline", "exp:sch_vic"):
            ps.append(v["terms"][t]["p"]); labs.append(f"{k}:{t}")
    res["threshold_family_18"] = {l: dict(p=float(p), holm=float(h), bh=float(b)) for l, p, h, b in zip(labs, ps, c.holm(ps), c.bh(ps))}

    # negative-control outcomes (youth-interview specific phobia and anxiety disorder)
    raw = pd.read_excel(c.RAW); raw = raw[raw.UserType == 2].reset_index(drop=True)
    nc = {}
    for nm, cols in (("specific_phobia", ["SpPho_C", "SpPho_P"]), ("anxiety_disorder", ["AnxD_C", "AnxD_P"]), ("mood_disorder", ["MoodD_C", "MoodD_P"])):
        d = life.copy()
        d["y"] = ((raw.loc[d.index, cols[0]] == 1) | (raw.loc[d.index, cols[1]] == 1)).astype(int).values
        m = c.fit("y ~ " + BASE, d)
        nc[nm] = dict(events=int(d.y.sum()), terms=c.tidy(m, ["psu_z", "edu_scr_3h", "cyb_vic"]))
    res["negative_control_outcomes"] = nc

    # informant concordance groups (lifetime ODD x caregiver ODD >= 4)
    g = life.copy()
    g["grp"] = 0
    g.loc[(g.ODD_CP == 1) & (g.kdbdrs_odd8 >= 4), "grp"] = 1
    g.loc[(g.ODD_CP == 1) & (g.kdbdrs_odd8 < 4), "grp"] = 2
    g.loc[(g.ODD_CP == 0) & (g.kdbdrs_odd8 >= 4), "grp"] = 3
    X = smf.logit("y ~ " + BASE, data=g.assign(y=g.ODD_CP)).exog; names = smf.logit("y ~ " + BASE, data=g.assign(y=g.ODD_CP)).exog_names
    mm = sm.MNLogit(g["grp"].values, X).fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": g.cluster.values})
    P = np.asarray(mm.params); V = np.asarray(mm.cov_params()); K = len(names)
    conc = {"counts": {"neither": int((g.grp == 0).sum()), "both": int((g.grp == 1).sum()), "interview_only": int((g.grp == 2).sum()), "caregiver_only": int((g.grp == 3).sum())}, "terms": {}}
    lab = {0: "both", 1: "interview_only", 2: "caregiver_only"}
    for t in ("psu_z", "edu_scr_3h", "cyb_vic", "sch_vic"):
        i = names.index(t)
        conc["terms"][t] = {}
        for e in range(3):
            b = P[i, e]; se = np.sqrt(V[e * K + i, e * K + i])
            conc["terms"][t][lab[e]] = or_ci(b, se)
    res["informant_concordance"] = conc

    # E-values for primary Model 2 PSU
    def ev(rr):
        return float(rr + np.sqrt(rr * (rr - 1))) if rr > 1 else 1.0
    ev_out = {}
    for tag in ("lifetime", "current"):
        t = core["block1_primary"][tag]["model2_cluster"]["psu_z"]
        ev_out[tag] = dict(aor=t["aor"], e_value=ev(t["aor"]), e_value_ci=ev(t["ci_low"]))
    res["e_values_primary_model2_psu"] = ev_out
    (OUT_ROOT / "results" / "v12_additional.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
