"""Дебаг: сравнить признаки final.build_all_features с frame['X'] и качество регрессии."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import grid_lib as gl  # noqa: E402
import final as fin  # noqa: E402

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
exp = frame["exp"]
tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
te = np.sort(te)[:2000]
b = joblib.load(ROOT / "models" / "weights_final_numpy.joblib")
tn = nodes[nodes["ID_опыта"].isin(set(te))].copy()
tl = lines[lines["ID_опыта"].isin(set(te))].copy()

Xframe = frame["X"].loc[te]
Xall = fin.build_all_features(tn, tl)
Xall = Xall.loc[te]
# сравнение колонок
feats = b["reg_features"]
A = Xframe.reindex(columns=feats, fill_value=0.0).to_numpy(float)
Bm = Xall.reindex(columns=feats, fill_value=0.0).to_numpy(float)
print("feature diff max:", float(np.nanmax(np.abs(A - Bm)) if A.size else 0))
diff_cols = [(c, float(np.nanmax(np.abs(Xframe[c].to_numpy() - Xall[c].to_numpy()))))
             for c in feats if c in Xframe.columns and c in Xall.columns
             and float(np.nanmax(np.abs(Xframe[c].to_numpy() - Xall[c].to_numpy()))) > 1e-6]
print("diff cols (>1e-6):", diff_cols[:10])

Vt = frame["V"].loc[te, b["v_cols"]].to_numpy(float)
for name, X in (("frameX", Xframe), ("finalX", Xall)):
    Vp = fin._reg_pred(b["reg"]["v"], X, b["reg_features"])
    print(name, "V MAE", float(np.mean(np.abs(Vp - Vt))), "max|pred|", float(np.nanmax(np.abs(Vp))))