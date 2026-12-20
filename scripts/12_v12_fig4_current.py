#!/usr/bin/env python3
"""v11: Supp Table 9/6 re-estimation under primary specification, Figure 4 / Supp Fig 5-6 G-computation data,
unified robustness matrix. Output: results/v11_supp_refit.json
"""
from __future__ import annotations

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
    life = cur  # primary outcome for v12 Figure 4: current ODD vs never-ODD
    res = {}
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

    (OUT_ROOT / "results" / "v12_fig4_current.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
