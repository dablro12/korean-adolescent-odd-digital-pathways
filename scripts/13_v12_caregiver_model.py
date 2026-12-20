#!/usr/bin/env python3
"""v12: full caregiver-rated ODD (K-DBDRS ODD-8 >= 4) Model 1 and Model 2, cluster-robust. Output results/v12_caregiver_model.json"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import os
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(ROOT / "outputs")))
spec = importlib.util.spec_from_file_location("c23a", str(ROOT / "scripts" / "07_v11_regression_core.py"))
c = importlib.util.module_from_spec(spec); sys.modules["c23a"] = c; spec.loader.exec_module(c)
d0 = c.load(); d = d0.dropna(subset=["parent_edu_college"]).copy(); d["y"] = (d.kdbdrs_odd8 >= 4).astype(int)
m1 = c.fit("y ~ " + c.BASE, d); m2 = c.fit("y ~ " + c.M2, d)
out = dict(n=len(d), events=int(d.y.sum()), model1=c.tidy(m1), model2=c.tidy(m2), opt1=c.optimism("y ~ " + c.BASE, d, "y", B=200), opt2=c.optimism("y ~ " + c.M2, d, "y", B=200))
(OUT_ROOT / "results" / "v12_caregiver_model.json").write_text(json.dumps(out, indent=1, default=float))
print("saved", out["events"])
