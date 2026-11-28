"""ОДНА КОМАНДА для проверки: python quick_check.py
Кладётся в КОРЕНЬ репозитория (рядом с baseline_solution.py). Нужна папка data/ с train-файлами.
Берёт опыты, которых модель при обучении НЕ видела (тест seed=42), прогоняет v2 и final
и считает метрики своим кодом (не кодом агента). Ничего в репозитории не меняет (пишет в check/)."""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--nodes", default=str(ROOT / "data" / "train_nodes_34_100000.csv"))
ap.add_argument("--lines", default=str(ROOT / "data" / "train_lines_34_100000.csv"))
ap.add_argument("--n", type=int, default=0, help="ограничить число опытов (0 = все)")
ap.add_argument("--mode", choices=["clean", "te42"], default="clean",
                help="clean = опыты, НЕ входившие в обучение ни v2-классификатора (seed 7), ни final (seed 42). te42 = весь тест final, но v2 на нём 'видел' данные")
a = ap.parse_args()

n = pd.read_csv(a.nodes); l = pd.read_csv(a.lines)
import src.grid_lib as gl
exp = np.sort(n["ID_опыта"].unique())
_, _, te42 = gl.split_experiences(exp, seed=42, scheme="random")
_, _, te7 = gl.split_experiences(exp, seed=7, scheme="random")
te = np.intersect1d(te42, te7) if a.mode == "clean" else te42
if len(te) == 0:
    sys.exit("Нет подходящих опытов для проверки")
if a.n and a.n < len(te):
    te = np.sort(np.random.default_rng(1).choice(te, a.n, replace=False))
out = ROOT / "check"; out.mkdir(exist_ok=True)
tn = n[n["ID_опыта"].isin(te)]; tl = l[l["ID_опыта"].isin(te)]
tn.drop(columns=["V", "Delta", "regime_valid"]).to_csv(out / "in_nodes.csv", index=False)
tl.drop(columns=[c for c in ["I_max", "I_доп", "I_zarg"] if c in tl.columns]).to_csv(out / "in_lines.csv", index=False)
print("Тестовых опытов: %d (из них валидных %.1f%%)" % (len(te), 100 * tn.groupby("ID_опыта")["regime_valid"].first().mean()))

def run(name, script):
    d = out / name; d.mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, str(ROOT / script), "--nodes", str(out / "in_nodes.csv"),
                        "--lines", str(out / "in_lines.csv"), "--out-dir", str(d)], capture_output=True, text=True)
    if r.returncode != 0:
        print("ОШИБКА запуска", script); print(r.stderr[-1500:]); sys.exit(1)
    return pd.read_csv(d / "pred_nodes.csv"), pd.read_csv(d / "pred_lines.csv")

def f1macro(t, p):
    s = []
    for c in (0, 1):
        tp = ((t == c) & (p == c)).sum(); fp = ((t != c) & (p == c)).sum(); fn = ((t == c) & (p != c)).sum()
        s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(s))

def metrics(pn, pl):
    mn = tn.merge(pn, on=["ID_опыта", "Номер"], how="left", suffixes=("_t", "_p"))
    ml = tl.merge(pl, on=["ID_опыта", "Номер"], how="left")
    assert len(mn) == len(tn) and len(ml) == len(tl), "число строк не совпало"
    mn = mn.fillna({"V_p": 0, "Delta_p": 0, "Regime_valid": 0}); ml = ml.fillna({"Imax, A": 0, "Izarg, %": 0})
    f = mn.groupby("ID_опыта").agg(t=("regime_valid", "first"), p=("Regime_valid", "first"))
    res = {"Флаг угадан верно, %": 100.0 * float((f.t == f.p).mean()),
           "F1 флага": f1macro(f.t.values, f.p.values),
           "флаг: пропущено валидных": int(((f.t == 1) & (f.p == 0)).sum()),
           "флаг: ложно валидных": int(((f.t == 0) & (f.p == 1)).sum())}
    for tag, ids in (("СТРОГО", set(f.index[f.t == 1])), ("мягко", set(f.index[(f.t == 1) & (f.p == 1)]))):
        a_n = mn[mn.ID_опыта.isin(ids)]; a_l = ml[ml.ID_опыта.isin(ids)]
        res[f"V, кВ [{tag}]"] = float((a_n.V_t - a_n.V_p).abs().mean())
        res[f"V, % от U_ном [{tag}]"] = float(100.0 * ((a_n.V_t - a_n.V_p).abs() / a_n.U_ном).mean())
        res[f"Delta, ° [{tag}]"] = float((a_n.Delta_t - a_n.Delta_p).abs().mean())
        res[f"I_zarg, % [{tag}]"] = float((a_l.I_zarg - a_l["Izarg, %"]).abs().mean())
        res[f"I_max, А [{tag}]"] = float((a_l.I_max - a_l["Imax, A"]).abs().mean())
    return res

R = {}
for name, script in (("v2", "baseline_solution.py"), ("final", "baseline_solution_final.py")):
    print("считаю", name, "..."); R[name] = metrics(*run(name, script))
df = pd.DataFrame(R)
higher_better = {"F1 флага", "Флаг угадан верно, %"}
def win(k):
    a_, b_ = df.loc[k, "v2"], df.loc[k, "final"]
    if abs(a_ - b_) < 1e-12: return "="
    better_final = (b_ > a_) if k in higher_better else (b_ < a_)
    return "final" if better_final else "v2"
df["лучше"] = [win(k) for k in df.index]
pd.set_option("display.width", 120); pd.set_option("display.float_format", lambda x: "%.4f" % x)
print("\n" + df.to_string())
print("\nКАК ЧИТАТЬ: меньше = лучше (кроме F1). Главные строки: [СТРОГО] — так считаем, если ошибки флага штрафуются нулями.")
if a.mode == "clean":
    print("РЕЖИМ clean: все опыты здесь НЕ использовались в обучении флага ни у v2, ни у final. Для регрессии v2 это не гарантировано (веса v2 обучены на всех данных, так что v2 здесь в выгодном положении).")
else:
    print("РЕЖИМ te42: v2 на этих опытах уже учился, его строки завышены. Сравнение v2 и final нечестное.")
print("Ориентир из отчёта для final (soft): F1 0.996, V 0.13, Delta 0.011, I_zarg 0.067, I_max 0.41.")
print("Если ваши числа в 2+ раза хуже, значит в отчёте приукрашено или модель видела эти данные.")