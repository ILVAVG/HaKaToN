"""Единственный финальный замер на test (seed42) по сохранённому weights_final_numpy."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import grid_lib as gl  # noqa: E402
import final as fin  # noqa: E402

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
exp = frame["exp"]
tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
b = joblib.load(ROOT / "models" / "weights_final_numpy.joblib")
tn = nodes[nodes["ID_опыта"].isin(set(te))].copy()
tl = lines[lines["ID_опыта"].isin(set(te))].copy()
pn, pl, reg = fin.predict(tn, tl, b, zero_invalid=False)

mn = tn[["ID_опыта", "Номер", "V", "Delta", "regime_valid"]].merge(
    pn, on=["ID_опыта", "Номер"], suffixes=("_t", "_p"))
val = mn[mn["regime_valid"] == 1]
vv = val[val["Номер"].isin(b["v_cols"])]
dd = val[val["Номер"].isin(b["d_cols"])]
ml = tl[["ID_опыта", "Номер", "I_max", "I_zarg"]].merge(pl, on=["ID_опыта", "Номер"])
mlv = ml[ml["ID_опыта"].isin(set(val["ID_опыта"]))]
per = [r2_score(g["V_t"], g["V_p"]) for n, g in vv.groupby("Номер") if g["V_t"].std() > 1e-6]
per_no1 = [r2_score(g["V_t"], g["V_p"]) for n, g in vv.groupby("Номер") if g["V_t"].std() > 1e-6 and int(n) != 1]
ytrue = tn.groupby("ID_опыта")["regime_valid"].first()
ypred = reg.reindex(ytrue.index)
cm = [[int(((ytrue == 0) & (ypred == 0)).sum()), int(((ytrue == 0) & (ypred == 1)).sum())],
      [int(((ytrue == 1) & (ypred == 0)).sum()), int(((ytrue == 1) & (ypred == 1)).sum())]]
res = {"F1": float(f1_score(ytrue, ypred, average="macro")),
       "confusion": cm, "threshold": float(b["threshold"]),
       "V_MAE": float(mean_absolute_error(vv["V_t"], vv["V_p"])),
       "V_R2n": float(np.mean(per)), "V_R2n_no_node1": float(np.mean(per_no1)),
       "Delta_MAE": float(mean_absolute_error(dd["Delta_t"], dd["Delta_p"])),
       "Izarg_MAE": float(mean_absolute_error(mlv["I_zarg"], mlv["Izarg, %"])),
       "Imax_MAE": float(mean_absolute_error(mlv["I_max"], mlv["Imax, A"]))}
agg = val.assign(ae=np.abs(val["V_t"] - val["V_p"])).groupby("ID_опыта")["ae"].mean()
sumpn = frame["Pn"].sum(axis=1).loc[te].reindex(agg.index)
j = pd.concat([sumpn.rename("sumPn"), agg.rename("ae")], axis=1).dropna()
q = pd.qcut(j["sumPn"], 5, labels=False, duplicates="drop")
res["V_quintiles"] = [float(j.loc[q == k, "ae"].mean()) for k in sorted(pd.unique(q))]
(ROOT / "reports" / "final_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))