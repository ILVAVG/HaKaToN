"""Оценка tab_v3: fit на tr, порог на val, метрики на val и test. 3 seed."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import grid_lib as gl  # noqa: E402
import tab_v3 as tv  # noqa: E402

REPORTS = ROOT / "reports"
CFG = dict(hidden=(256, 128), patience=50, lr=2e-3, wd=1e-4, batch=8192,
           ensemble=1, epochs={"v": 150, "d": 250, "iz": 250})


def metrics(bundle, X, frame, lines, ids, thr):
    ids = np.asarray(ids)
    out = tv.predict_from_X(bundle, X.loc[ids], apply_parallel=True, lines=lines)
    vr = frame["regime"].loc[ids].to_numpy()
    pred = (out["prob"] >= thr).astype(int)
    valid = ids[vr == 1]
    Vp = out["V"].loc[valid, bundle["v_cols"]].to_numpy(float)
    Dp = out["D"].loc[valid, bundle["d_cols"]].to_numpy(float)
    Izp = out["Iz"].loc[valid, bundle["iz_cols"]].to_numpy(float)
    Vt = frame["V"].loc[valid, bundle["v_cols"]].to_numpy(float)
    Dt = frame["Delta"].loc[valid, bundle["d_cols"]].to_numpy(float)
    Izt = frame["Izarg"].loc[valid, bundle["iz_cols"]].to_numpy(float)
    idop = bundle["idop_nominal"]
    Imaxp = Izp * idop / 100.0
    Imaxt = frame["Imax"].loc[valid, bundle["iz_cols"]].to_numpy(float)
    r2s = [r2_score(Vt[:, k], Vp[:, k]) for k in range(Vt.shape[1]) if Vt[:, k].std() > 1e-6]
    m = {"F1": float(f1_score(vr, pred, average="macro")),
         "precision_valid": float(precision_score(vr, pred, zero_division=0)),
         "recall_valid": float(recall_score(vr, pred, zero_division=0)),
         "V_MAE": float(mean_absolute_error(Vt, Vp)), "V_R2n": float(np.mean(r2s)),
         "Delta_MAE": float(mean_absolute_error(Dt, Dp)),
         "Iz_MAE": float(mean_absolute_error(Izt, Izp)),
         "Imax_MAE": float(mean_absolute_error(Imaxt, Imaxp))}
    # quintiles V MAE
    if len(valid):
        sumPn = frame["Pn"].sum(axis=1).loc[valid].to_numpy()
        ae = np.abs(Vt - Vp).mean(1)
        import pandas as pd
        q = pd.qcut(sumPn, 5, labels=False, duplicates="drop")
        m["V_quintiles"] = [float(ae[q == k].mean()) for k in sorted(pd.unique(q))]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base")
    ap.add_argument("--split", default="random")
    ap.add_argument("--seeds", default="42,7,2024")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pca", type=int, default=0)
    ap.add_argument("--ensemble", type=int, default=1)
    args = ap.parse_args()
    nodes, lines = gl.load_data()
    frame = gl.build_frame(nodes, lines)
    X = tv.build_features(frame, lines, nodes, args.variant)
    exp = frame["exp"]
    cfg = dict(CFG); cfg["pca"] = args.pca; cfg["ensemble"] = args.ensemble
    runs = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        t = time.time()
        tr, va, te = gl.split_experiences(exp, seed=seed,
                                          scheme="random" if args.split == "random" else "blocks")
        b = tv.fit_bundle(X, frame, tr, va, cfg, seed=seed)
        # порог на val
        Xv = X.loc[va]
        pv = tv.predict_from_X(b, Xv, apply_parallel=False)["prob"]
        thr, _ = gl.best_threshold(frame["regime"].loc[va].to_numpy(), pv, "f1macro")
        b["threshold"] = thr
        mv = metrics(b, X, frame, lines, va, thr)
        mt = metrics(b, X, frame, lines, te, thr)
        rec = {"seed": seed, "variant": args.variant, "split": args.split,
               "threshold": thr, "val": mv, "test": mt, "elapsed": round(time.time() - t, 1)}
        runs.append(rec)
        print(f"{args.split} seed {seed} thr={thr:.2f} | TEST F1={mt['F1']:.4f} "
              f"V={mt['V_MAE']:.4f} D={mt['Delta_MAE']:.4f} Iz={mt['Iz_MAE']:.4f} "
              f"Imax={mt['Imax_MAE']:.4f} | VAL V={mv['V_MAE']:.4f} D={mv['Delta_MAE']:.4f} "
              f"Iz={mv['Iz_MAE']:.4f} ({rec['elapsed']}s)", flush=True)
    summ = {}
    for k in ("F1", "V_MAE", "V_R2n", "Delta_MAE", "Iz_MAE", "Imax_MAE"):
        vals = np.array([r["test"][k] for r in runs])
        summ[k] = {"mean": float(vals.mean()), "std": float(vals.std()), "values": vals.tolist()}
    out = {"runs": runs, "summary": summ}
    (REPORTS / f"v3_{args.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print("TEST summary:", json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
