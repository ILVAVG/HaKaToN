"""Приоритет 3: диагностика токов по истинным V/Delta (500 валидных опытов с 999)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import grid_lib as gl  # noqa: E402
import physics as ph  # noqa: E402
import final as fin  # noqa: E402

DATA = ROOT / "data"
nodes = pd.read_csv(DATA / "train_nodes_34_100000.csv", dtype={"ID_опыта": "int32", "Номер": "int16"})
valid = nodes.groupby("ID_опыта")["regime_valid"].first()
has999 = set(nodes.loc[nodes["Номер"] == 999, "ID_опыта"].unique())
cands = sorted(e for e in has999 if int(valid.loc[e]) == 1)
rng = np.random.default_rng(42)
sample = sorted(rng.choice(cands, size=min(500, len(cands)), replace=False).tolist())
ns = nodes[nodes["ID_опыта"].isin(sample)].copy()
parts = []
for ch in pd.read_csv(DATA / "train_lines_34_100000.csv", chunksize=1_000_000,
                      dtype={"ID_опыта": "int32", "Номер": "int16", "N_s": "int16", "N_e": "int16"}):
    parts.append(ch[ch["ID_опыта"].isin(sample)])
ls = pd.concat(parts, ignore_index=True)
gN = {e: g for e, g in ns.groupby("ID_опыта")}; gL = {e: g for e, g in ls.groupby("ID_опыта")}

rt0, rt1 = [], []
for e in sample:
    ne, le = gN[e], gL.get(e)
    if le is None:
        continue
    ids, ix = ph.index_nodes(ne)
    if 999 not in ix:
        continue
    V = ph.voltages(ne)
    S, bdf = ph.branch_calc(V, le, ix)
    t0 = bdf[bdf["type"] == 0]; t1 = bdf[bdf["type"] == 1]
    rt0 += (t0["I_max"].to_numpy() / np.maximum(t0["I_s"], t0["I_t"]).to_numpy()).tolist()
    rt1 += (t1["I_max"].to_numpy() / t1["I_s"].to_numpy()).tolist()

# тот же расчёт по ПРЕДСКАЗАННЫМ V/Delta — почему ранее было 1483 А
b = joblib.load(ROOT / "models" / "weights_final_numpy.joblib")
pn, pl, reg = fin.predict(ns, ls, b, zero_invalid=False)
gV = {e: g for e, g in pn.groupby("ID_опыта")}
outl_val, outl_deg = 0, 0
mae_phys = []
for e in sample:
    le = gL.get(e); gv = gV.get(e)
    if le is None or gv is None or e not in gN:
        continue
    truth = gN[e].set_index("Номер")
    pr = gv.set_index("Номер")
    dv = np.abs(pr["V"].reindex(truth.index) - truth["V"])
    dd = np.abs(pr["Delta"].reindex(truth.index) - truth["Delta"])
    if float(dv.max()) > 10: outl_val += 1
    if float(dd.max()) > 5: outl_deg += 1
    nd = pd.DataFrame({"Номер": pr.index.astype(int), "V": pr["V"].to_numpy(float),
                       "Delta": pr["Delta"].to_numpy(float)})
    ids, ix = ph.index_nodes(nd); Vc = ph.voltages(nd)
    S2, bdf2 = ph.branch_calc(Vc, le, ix)
    bdf2 = bdf2.copy()
    bdf2["Imax_pred"] = np.where(bdf2["type"] == 0, np.maximum(bdf2["I_s"], bdf2["I_t"]), bdf2["I_s"])
    m = bdf2.drop(columns=["I_max"], errors="ignore").merge(le[["Номер", "I_max"]], left_on="line", right_on="Номер")
    mae_phys.append(np.abs(m["Imax_pred"].to_numpy(float) - m["I_max"].to_numpy(float)))

res = {"n_exp": len(sample),
       "trueV_ratio_lines_median": float(np.median(rt0)), "trueV_ratio_lines_q05": float(np.quantile(rt0, .05)),
       "trueV_ratio_lines_q95": float(np.quantile(rt0, .95)),
       "trueV_ratio_trafo_median": float(np.median(rt1)), "trueV_ratio_trafo_q05": float(np.quantile(rt1, .05)),
       "trueV_ratio_trafo_q95": float(np.quantile(rt1, .95)),
       "predV_MAE_Imax": float(np.mean(np.concatenate(mae_phys))) if mae_phys else None,
       "n_exp_with_max_dV_gt10kV": int(outl_val), "n_exp_with_max_dDelta_gt5deg": int(outl_deg)}
(ROOT / "reports" / "final_diag_currents.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))