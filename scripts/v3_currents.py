"""Шаг 6: токи — прямое предсказание vs расчёт по предсказанным V/Delta (val)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import grid_lib as gl  # noqa: E402
import tab_v3 as tv  # noqa: E402
import physics as ph  # noqa: E402

CFG = dict(hidden=(256, 128), patience=50, lr=2e-3, wd=1e-4, batch=8192,
           ensemble=1, epochs={"v": 150, "d": 250, "iz": 250})

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
X = tv.build_features(frame, lines, nodes, "noPg")
exp = frame["exp"]
tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
t = time.time()
b = tv.fit_bundle(X, frame, tr, va, CFG, seed=42)
print("fit", round(time.time() - t, 1), "s", flush=True)
pv = tv.predict_from_X(b, X.loc[va], apply_parallel=False)["prob"]
b["threshold"] = gl.best_threshold(frame["regime"].loc[va].to_numpy(), pv, "f1macro")[0]
out = tv.predict_from_X(b, X.loc[va], apply_parallel=True, lines=lines)

vr = frame["regime"].loc[va].to_numpy()
valid = np.asarray(va)[vr == 1]
rng = np.random.default_rng(0)
sample = np.sort(rng.choice(valid, size=min(2000, len(valid)), replace=False))
gN = {e: g for e, g in nodes[nodes["ID_опыта"].isin(set(sample))].groupby("ID_опыта")}
gL = {e: g for e, g in lines[lines["ID_опыта"].isin(set(sample))].groupby("ID_опыта")}

direct_imax_true, direct_imax_pred = [], []
phys_imax_true, phys_imax_pred = [], []
direct_iz_true, direct_iz_pred = [], []
phys_iz_true, phys_iz_pred = [], []
idop_nom = b["idop_nominal"]

for e in sample:
    le = gL.get(e)
    if le is None:
        continue
    # прямые
    izp = out["Iz"].loc[e, b["iz_cols"]].to_numpy(float)
    izt = frame["Izarg"].loc[e, b["iz_cols"]].to_numpy(float)
    direct_iz_true.append(izt); direct_iz_pred.append(izp)
    imp = izp * idop_nom / 100.0
    imt = frame["Imax"].loc[e, b["iz_cols"]].to_numpy(float)
    direct_imax_true.append(imt); direct_imax_pred.append(imp)
    # физические: собрать узлы с предсказанными V/Delta
    Vrow = out["V"].loc[e]; Drow = out["D"].loc[e]
    nd = pd.DataFrame({"Номер": [int(c) for c in Vrow.index],
                       "V": Vrow.to_numpy(float), "Delta": Drow.to_numpy(float)})
    ids, ix = ph.index_nodes(nd)
    Vc = ph.voltages(nd)
    S, bdf = ph.branch_calc(Vc, le, ix)
    bdf = bdf.copy()
    bdf["Imax_pred"] = np.where(bdf["type"] == 0, np.maximum(bdf["I_s"], bdf["I_t"]), bdf["I_s"])
    m = bdf.drop(columns=["I_max"], errors="ignore").merge(
        le[["Номер", "I_max", "I_доп", "I_zarg"]], left_on="line", right_on="Номер")
    phys_imax_true.append(m["I_max"].to_numpy(float)); phys_imax_pred.append(m["Imax_pred"].to_numpy(float))
    phys_iz_true.append(m["I_zarg"].to_numpy(float))
    phys_iz_pred.append(m["Imax_pred"].to_numpy(float) / m["I_доп"].to_numpy(float) * 100.0)

R = {"n_exp": int(len(sample)),
     "MAE_Imax_direct": float(mean_absolute_error(np.concatenate(direct_imax_true), np.concatenate(direct_imax_pred))),
     "MAE_Imax_physics": float(mean_absolute_error(np.concatenate(phys_imax_true), np.concatenate(phys_imax_pred))),
     "MAE_Izarg_direct": float(mean_absolute_error(np.concatenate(direct_iz_true), np.concatenate(direct_iz_pred))),
     "MAE_Izarg_physics": float(mean_absolute_error(np.concatenate(phys_iz_true), np.concatenate(phys_iz_pred)))}
(ROOT / "reports" / "v3_currents.json").write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=2))