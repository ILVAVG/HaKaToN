"""Шаг 0: воспроизведение v2 на сплитах random 42/7/2024 и blocks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import grid_lib as gl  # noqa: E402
import grid_mlp  # noqa: E402
import exp_stage1 as e1  # noqa: E402

REPORTS = ROOT / "reports"


def run(frame, nodes, lines, tr, va, te, label, seed):
    t = time.time()
    b = grid_mlp.fit_bundle(frame, tr, config=grid_mlp.MEDIUM, seed=seed,
                            parallel_avg=True, snap=True, verbose=False)
    X = frame["X"]
    clf = b["clf"]
    Xv = X.reindex(columns=b["features"], fill_value=0.0).loc[va]
    pv = clf.predict_proba(Xv)[:, list(clf.classes_).index(1)]
    tb, _ = gl.best_threshold(frame["regime"].loc[va].to_numpy(), pv, "f1macro")
    b["threshold"] = tb
    Xt = X.reindex(columns=b["features"], fill_value=0.0).loc[te]
    pt = clf.predict_proba(Xt)[:, list(clf.classes_).index(1)]
    yt = frame["regime"].loc[te].to_numpy()
    pred = (pt >= tb).astype(int)
    from sklearn.metrics import f1_score, accuracy_score
    flag = {"F1_macro": float(f1_score(yt, pred, average="macro")),
            "accuracy": float(accuracy_score(yt, pred)),
            "threshold": tb}

    tn = nodes[nodes["ID_опыта"].isin(set(te))]
    tl = lines[lines["ID_опыта"].isin(set(te))]
    pn, pl, _, _ = grid_mlp.predict_bundle(tn, tl, b, zero_invalid=False)
    reg = e1.eval_regression(pn, pl, nodes, lines, set(te))
    rec = {"label": label, "seed": seed, "flag": flag,
           "V_MAE": reg["V_varying_nodes"]["MAE"],
           "V_R2_nodes": reg["V_uniform_R2_nodes"],
           "Delta_MAE": reg["Delta"]["MAE"],
           "Izarg_MAE": reg["Izarg"]["MAE"],
           "Imax_MAE": reg["Imax_nominal"]["MAE"],
           "V_MAE_by_quintile": [d["MAE"] for d in reg.get("V_MAE_by_load_quintile", [])],
           "elapsed_sec": round(time.time() - t, 1)}
    return rec


def main():
    nodes, lines = gl.load_data()
    frame = gl.build_frame(nodes, lines)
    exp = frame["exp"]
    rows = []
    for seed in (42, 7, 2024):
        tr, va, te = gl.split_experiences(exp, seed=seed, scheme="random")
        r = run(frame, nodes, lines, tr, va, te, "random", seed)
        rows.append(r)
        print(f"random seed {seed}: F1={r['flag']['F1_macro']:.4f} V={r['V_MAE']:.4f} "
              f"Delta={r['Delta_MAE']:.4f} Iz={r['Izarg_MAE']:.4f} Imax={r['Imax_MAE']:.4f} ({r['elapsed_sec']}s)",
              flush=True)
    tr, va, te = gl.split_experiences(exp, seed=42, scheme="blocks")
    r = run(frame, nodes, lines, tr, va, te, "blocks", 42)
    rows.append(r)
    print(f"blocks: F1={r['flag']['F1_macro']:.4f} V={r['V_MAE']:.4f} Delta={r['Delta_MAE']:.4f} "
          f"Iz={r['Izarg_MAE']:.4f} Imax={r['Imax_MAE']:.4f} ({r['elapsed_sec']}s)", flush=True)

    rnd = [r for r in rows if r["label"] == "random"]
    summ = {}
    for k in ("F1_macro", "V_MAE", "Delta_MAE", "Izarg_MAE", "Imax_MAE"):
        vals = np.array([(r["flag"]["F1_macro"] if k == "F1_macro" else r[k]) for r in rnd])
        summ[k] = {"mean": float(vals.mean()), "std": float(vals.std()), "values": vals.tolist()}
    out = {"runs": rows, "random_summary": summ}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "v3_baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print("summary:", json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
