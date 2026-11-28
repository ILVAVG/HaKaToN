"""Прогнать модель через синтетический набор и сравнить с ответами, по зонам нагрузки.
Класть в КОРЕНЬ репозитория (рядом с baseline_solution_final.py).
python score_synthetic.py --set syn_full            (папка с nodes.csv, lines.csv, OTVET_NODES.csv, OTVET_LINES.csv)
python score_synthetic.py --set syn_full --baseline baseline_solution.py   (другая модель, например v2)
Метрики по опытам, где ответ = валидный режим. СТРОГО: если модель назвала такой опыт невалидным, её нули считаются ошибкой."""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True); ap.add_argument("--baseline", default="baseline_solution_final.py")
ap.add_argument("--pred-nodes"); ap.add_argument("--pred-lines")
a = ap.parse_args()
S = Path(a.set); rd = lambda p: pd.read_csv(p, encoding="utf-8-sig")
n, l, tn, tl = rd(S / "nodes.csv"), rd(S / "lines.csv"), rd(S / "OTVET_NODES.csv"), rd(S / "OTVET_LINES.csv")
if a.pred_nodes:
    pn, pl = rd(a.pred_nodes), rd(a.pred_lines)
else:
    out = S / ("pred_" + Path(a.baseline).stem); out.mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, str(ROOT / a.baseline), "--nodes", str(S / "nodes.csv"), "--lines", str(S / "lines.csv"), "--out-dir", str(out)], capture_output=True, text=True)
    if r.returncode: sys.exit("Ошибка запуска модели:\n" + r.stderr[-1500:])
    pn, pl = rd(out / "pred_nodes.csv"), rd(out / "pred_lines.csv")
mn = tn.merge(pn, on=["ID_опыта", "Номер"], suffixes=("_t", "_p")).merge(n[["ID_опыта", "Номер", "U_ном"]], on=["ID_опыта", "Номер"])
ml = tl.merge(pl, on=["ID_опыта", "Номер"], suffixes=("_t", "_p"))
assert len(mn) == len(tn) and len(ml) == len(tl), "число строк предсказаний не совпало с ответами"
sump = n.groupby("ID_опыта").P_н.sum()
f = mn.groupby("ID_опыта").agg(t=("Regime_valid_t", "first"), p=("Regime_valid_p", "first")); f["sumPn"] = sump.reindex(f.index)
bins = [-1, 2000, 3000, 4000, 4500, 1e9]; labs = ["<2000", "2000–3000", "3000–4000", "4000–4500", ">4500"]
f["zone"] = pd.cut(f.sumPn, bins, labels=labs)
neg = (ml[["Imax, A_p"]].lt(0)).groupby(ml.ID_опыта).any()["Imax, A_p"]
rows = []
def row(name, ids):
    g = f.loc[ids]; tv = g.index[g.t == 1]
    a_n = mn[mn.ID_опыта.isin(tv)]; a_l = ml[ml.ID_опыта.isin(tv)]
    d = dict(зона=name, опытов=len(g), валидных_по_ответу=int(g.t.sum()), флаг_верно_pct=100 * float((g.t == g.p).mean()) if len(g) else np.nan,
             опытов_с_отриц_токами=int(neg.reindex(g.index).fillna(False).sum()))
    if len(tv):
        d.update(V_кВ=float((a_n.V_t - a_n.V_p).abs().mean()), V_pct=float(100 * ((a_n.V_t - a_n.V_p).abs() / a_n.U_ном).mean()),
                 Delta_град=float((a_n.Delta_t - a_n.Delta_p).abs().mean()), Imax_А=float((a_l["Imax, A_t"] - a_l["Imax, A_p"]).abs().mean()),
                 Izarg_pct=float((a_l["Izarg, %_t"] - a_l["Izarg, %_p"]).abs().mean()))
    return d
for z in labs:
    ids = f.index[f.zone == z]
    if len(ids): rows.append(row(z, ids))
rows.append(row("ВСЕ", f.index))
df = pd.DataFrame(rows); pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: "%.3f" % x)
print("Модель: %s | набор: %s\n" % (a.baseline, S)); print(df.to_string(index=False))
both = f.index[(f.t == 1) & (f.p == 1)]; a_n = mn[mn.ID_опыта.isin(both)]
print("\nМЯГКО (только опыты, где оба считают режим валидным): V %.3f кВ, Delta %.4f°  | опытов %d" % ((a_n.V_t - a_n.V_p).abs().mean(), (a_n.Delta_t - a_n.Delta_p).abs().mean(), len(both)))
print("Ответы набора посчитал физический решатель (не настоящий солвер организаторов): точность его эталона V ~0.01–0.11 кВ.")
