"""Бенчмарк tab_v3: скорость и корректность на val."""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import grid_lib as gl  # noqa: E402
import tab_v3 as tv  # noqa: E402


def eval_val(bundle, X, frame, lines, va):
    va = np.asarray(va)
    out = tv.predict_from_X(bundle, X.loc[va], apply_parallel=True, lines=lines)
    vr = frame["regime"].loc[va].to_numpy()
    pred = (out["prob"] >= 0.5).astype(int)
    val = va[vr == 1]
    Vp = out["V"].loc[val, bundle["v_cols"]].to_numpy(float)
    Dp = out["D"].loc[val, bundle["d_cols"]].to_numpy(float)
    Izp = out["Iz"].loc[val, bundle["iz_cols"]].to_numpy(float)
    Vt = frame["V"].loc[val, bundle["v_cols"]].to_numpy(float)
    Dt = frame["Delta"].loc[val, bundle["d_cols"]].to_numpy(float)
    Izt = frame["Izarg"].loc[val, bundle["iz_cols"]].to_numpy(float)
    from sklearn.metrics import r2_score
    r2 = np.mean([r2_score(Vt[:, k], Vp[:, k]) for k in range(Vt.shape[1]) if Vt[:, k].std() > 1e-6])
    return {"V_MAE": float(mean_absolute_error(Vt, Vp)), "V_R2n": float(r2),
            "Delta_MAE": float(mean_absolute_error(Dt, Dp)),
            "Iz_MAE": float(mean_absolute_error(Izt, Izp)),
            "F1": float(f1_score(vr, pred, average="macro"))}


def main():
    nodes, lines = gl.load_data()
    frame = gl.build_frame(nodes, lines)
    X = tv.build_features(frame, lines, nodes, "base")
    exp = frame["exp"]
    tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
    cfg = dict(hidden=(256, 128, 64), patience=50, lr=1e-3, wd=1e-4,
               batch=4096, ensemble=1, epochs={"v": 200, "d": 400, "iz": 400})
    t = time.time()
    b = tv.fit_bundle(X, frame, tr, va, cfg, seed=42)
    print("fit_time", round(time.time() - t, 1), "s; n_iter", b["reg"]["v"]["models"][0]["n_iter"],
          "regval", round(b["reg"]["v"]["models"][0]["val"], 5), "clfval", round(b["clf_val"], 4))
    print(eval_val(b, X, frame, lines, va))


if __name__ == "__main__":
    main()
