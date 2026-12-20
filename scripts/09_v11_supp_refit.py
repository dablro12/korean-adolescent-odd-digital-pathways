#!/usr/bin/env python3
"""v11: Supp Table 9/6 re-estimation under primary specification, Figure 4 / Supp Fig 5-6 G-computation data,
unified robustness matrix. Output: results/v11_supp_refit.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(ROOT / "outputs")))
sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("c23a", str(ROOT / "scripts" / "07_v11_regression_core.py"))
c = importlib.util.module_from_spec(spec); sys.modules["c23a"] = c; spec.loader.exec_module(c)

BASE, M2, INTS = c.BASE, c.M2, c.INTS
COV = "age + sex_female + income_100m + parent_edu_college + psu_z + acad_decline + sch_vic + cyb_vic"


def summarize(res, terms):
    return c.tidy(res, terms)


def wald_p(res, names):
    idx = [list(res.params.index).index(n) for n in names]
    b = res.params.values[idx]; V = res.cov_params().values[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(V, b))
    return dict(chi2=w, df=len(idx), p=float(1 - stats.chi2.cdf(w, len(idx))))


def model_block(d, f, terms=None):
    m = c.fit("y ~ " + f, d)
    ev = int(d.y.sum()); k = len(m.params) - 1
    return dict(n=len(d), events=ev, k=k, epv=ev / k, terms=c.tidy(m, terms or [x for x in m.params.index if x != "Intercept"]),
                c_stat=c.optimism("y ~ " + f, d, "y", B=200))


def gcomp(d, formula, var_levels, mod, B=300, seed=42):
    rng = np.random.default_rng(seed)
    grp = {k: v for k, v in d.groupby("cluster").indices.items()}
    cl = np.array(list(grp.keys()))

    def est(dd):
        m = smf.logit(formula, data=dd).fit(disp=False, maxiter=100)
        out = {}
        for mv in (0, 1):
            for lv in var_levels:
                x = dd.copy(); x["e4"] = lv; x[mod] = mv
                out[(mv, lv)] = float(m.predict(x).mean() * 100)
        return out

    pt = est(d)
    bs = {k: [] for k in pt}
    for _ in range(B):
        sel = rng.choice(cl, len(cl)); ix = np.concatenate([grp[s] for s in sel])
        try:
            e = est(d.iloc[ix].reset_index(drop=True))
            for k in pt: bs[k].append(e[k])
        except Exception:
            continue
    return {f"mod{k[0]}_tier{k[1]}": dict(pct=pt[k], lo=float(np.percentile(bs[k], 2.5)), hi=float(np.percentile(bs[k], 97.5))) for k in pt}


def main():
    d0 = c.load()
    life = d0.dropna(subset=["parent_edu_college"]).copy(); life["y"] = life.ODD_CP.astype(int)
    cur = life[life.ODD_P == 0].copy(); cur["y"] = cur.ODD_C.astype(int)
    past = life[life.ODD_C == 0].copy(); past["y"] = past.ODD_P.astype(int)
    life["phq10"] = (life.parent_phq9_total >= 10).astype(int); life["gad10"] = (life.parent_gad7_total >= 10).astype(int)
    res = {}
    keep = ["psu_z", "edu_scr_3h", "cyb_vic", "sch_vic", "acad_decline", "parent_edu_college"] + INTS
    # Supp Table 9
    s9 = {}
    s9["A_phq_gad10"] = model_block(life, M2 + " + phq10 + gad10", keep + ["phq10", "gad10"])
    s9["B_pure_odd"] = model_block(life[life.CD_CP == 0], M2, keep)
    s9["C1_current"] = model_block(cur, M2, keep)
    s9["C2_past_only"] = model_block(past, M2, keep)
    lf = life.copy(); lf["sv4"] = lf.sch_vic_4item
    s9["D1_4item_school_violence"] = model_block(lf, M2.replace("sch_vic", "sv4"), ["psu_z", "edu_scr_3h", "cyb_vic", "sv4", "acad_decline"] + [i.replace("sch_vic", "sv4") for i in INTS[:1] + INTS[1:]])
    s9["D2_extended"] = model_block(life, M2 + " + game_scr_3h + video_scr_3h + sns_scr_3h + acad_grade", keep + ["game_scr_3h", "video_scr_3h", "sns_scr_3h", "acad_grade"])
    # multinomial
    mn = life.copy(); mn["cat"] = 0; mn.loc[mn.ODD_C == 1, "cat"] = 1; mn.loc[(mn.ODD_P == 1) & (mn.ODD_C == 0), "cat"] = 2
    X = smf.logit("y ~ " + M2, data=life).exog; names = smf.logit("y ~ " + M2, data=life).exog_names
    mm = sm.MNLogit(mn["cat"].values, X).fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": mn.cluster.values})
    P = np.asarray(mm.params); V = np.asarray(mm.cov_params()); kk = len(names)
    het = {}
    for t in keep:
        i = names.index(t)
        a, b2 = i, kk + i  # eq0 = current vs never, eq1 = past vs never
        dlt = P[i, 0] - P[i, 1]
        # cov index in flattened (param-major within equation): params shape (k, 2) -> flatten eq-wise by statsmodels: use column order
        ia, ib = i, kk + i
        var = V[ia, ia] + V[ib, ib] - 2 * V[ia, ib]
        z = dlt / np.sqrt(var)
        het[t] = dict(cur_ror=float(np.exp(P[i, 0])), past_ror=float(np.exp(P[i, 1])), ratio=float(np.exp(dlt)), z=float(z), p_het=float(2 * (1 - stats.norm.cdf(abs(z)))))
    idx3 = [names.index(t) for t in INTS]
    d3 = np.array([P[i, 0] - P[i, 1] for i in idx3]); V3 = np.zeros((3, 3))
    for r, i in enumerate(idx3):
        for q, j in enumerate(idx3):
            V3[r, q] = V[i, j] + V[kk + i, kk + j] - V[i, kk + j] - V[kk + i, j]
    w = float(d3 @ np.linalg.solve(V3, d3)); het["joint_3df"] = dict(chi2=w, p=float(1 - stats.chi2.cdf(w, 3)))
    s9["C3_multinomial_heterogeneity"] = het
    res["supp9"] = s9

    # Supp Table 6 no-PSU
    nopsu = {}
    b1 = "age + sex_female + income_100m + parent_edu_college + edu_scr_3h + sch_vic + cyb_vic"
    nopsu["model1"] = model_block(life, b1)
    for mod in ["parent_edu_college", "acad_decline", "sch_vic"]:
        extra = "" if mod != "acad_decline" else " + acad_decline"
        nopsu[f"single_{mod}"] = model_block(life, b1 + extra + f" + edu_scr_3h:{mod}")
    nopsu["joint"] = model_block(life, b1 + " + acad_decline + " + " + ".join(INTS))
    res["supp6_nopsu"] = nopsu

    # single-modifier primary covariates + binary / 4-tier tests
    single = {}
    for mod in ["parent_edu_college", "acad_decline", "sch_vic"]:
        cov = COV
        f = f"y ~ {cov} + edu_scr_3h + edu_scr_3h:{mod}"
        m = c.fit(f, life)
        f4 = f"y ~ {cov} + C(e4) + C(e4):{mod}"
        l4 = life.copy(); l4["e4"] = l4["edu_scr_4lvl"].astype(int)
        m4 = c.fit(f4, l4)
        ints4 = [n for n in m4.params.index if ":" in n]
        single[mod] = dict(binary_ror=c.tidy(m, [f"edu_scr_3h:{mod}"])[f"edu_scr_3h:{mod}"], tier4_wald=wald_p(m4, ints4),
                           cell_n={f"{lv}_{mv}": int(((l4.e4 == lv) & (l4[mod] == mv)).sum()) for lv in sorted(l4.e4.unique()) for mv in (0, 1)},
                           cell_ev={f"{lv}_{mv}": int(l4[(l4.e4 == lv) & (l4[mod] == mv)].y.sum()) for lv in sorted(l4.e4.unique()) for mv in (0, 1)},
                           gcomp=gcomp(l4, f4, sorted(l4.e4.unique()), mod, B=300))
        print("fig4", mod, flush=True)
    res["fig4_primary_spec"] = single

    # comparator modalities under primary covariates
    comp = {}
    for mn_ in ["game_scr_3h", "video_scr_3h", "sns_scr_3h"]:
        for mod in ["parent_edu_college", "acad_decline", "sch_vic"]:
            m = c.fit(f"y ~ {COV} + {mn_} + {mn_}:{mod}", life)
            comp[f"{mn_}:{mod}"] = c.tidy(m, [f"{mn_}:{mod}"])[f"{mn_}:{mod}"]
    res["comparator_primary_spec"] = comp

    # robustness matrix (lifetime) assembled from core json
    core = json.loads((OUT_ROOT / "results" / "v11_regression_core.json").read_text())
    mat = {}
    for t in INTS:
        mat[t] = dict(
            primary_cluster=core["block1_primary"]["lifetime"]["model2_cluster"][t],
            firth=core["block1_primary"]["lifetime"]["model2_firth"][t],
            current_cluster=core["block1_primary"]["current"]["model2_cluster"][t],
            current_firth=core["block1_primary"]["current"]["model2_firth"][t],
            past_firth=core["firth_past_model2"][t],
            no_psu=nopsu["joint"]["terms"][t],
            pure_odd=s9["B_pure_odd"]["terms"][t],
            phq_gad=s9["A_phq_gad10"]["terms"][t],
        )
    res["robustness_matrix"] = mat
    (OUT_ROOT / "results" / "v11_supp_refit.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
