"""Шаг 3a: PCA по стандартизованным целям, объясненная дисперсия и ошибка реконструкции."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import grid_lib as gl  # noqa: E402

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
exp = frame["exp"]
tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
vr = frame["regime"]
trv = tr[vr.loc[tr].to_numpy() == 1]
val = va[vr.loc[va].to_numpy() == 1]


def analyze(name, Y, unit):
    mu = Y.mean(0); sd = Y.std(0); sd[sd < 1e-9] = 1.0
    Z = (Y - mu) / sd
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    var = S ** 2
    cum = np.cumsum(var) / var.sum()
    k99 = int(np.searchsorted(cum, 0.9999) + 1)
    def recon(k):
        Zk = (Z - Z.mean(0)) @ Vt[:k].T @ Vt[:k] + Z.mean(0)
        Yr = Zk * sd + mu
        return float(np.mean(np.abs(Yr - Y))), float(np.sqrt(np.mean((Yr - Y) ** 2)))
    maе1, rmse1 = recon(1)
    maek, rmsek = recon(k99)
    return {"target": name, "n_cols": int(Y.shape[1]), "k_for_99.99pct": k99,
            "recon_MAE_k1": maе1, "recon_RMSE_k1": rmse1,
            "recon_MAE_k99": maek, "recon_RMSE_k99": rmsek, "unit": unit}


Yv = frame["V"].loc[trv].copy()
v_const = [c for c in Yv.columns if Yv[c].std() < 1e-9]
Yv = Yv.drop(columns=v_const).to_numpy(np.float64)
Yd = frame["Delta"].loc[trv].copy()
d_const = [c for c in Yd.columns if Yd[c].std() < 1e-9]
Yd = Yd.drop(columns=d_const).to_numpy(np.float64)
Yi = frame["Izarg"].loc[trv].to_numpy(np.float64)
res = [analyze("V", Yv, "kV"), analyze("Delta", Yd, "deg"), analyze("Izarg", Yi, "%")]
# combined (all standardized together)
Yall = np.concatenate([Yv, Yd, Yi], axis=1)
res.append(analyze("V+Delta+Izarg", Yall, "mixed"))
(ROOT / "reports" / "v3_pca.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
for r in res:
    print(f"{r['target']:14s} cols={r['n_cols']:3d} k(99.99%)={r['k_for_99.99pct']:3d} "
          f"recon@1 MAE={r['recon_MAE_k1']:.4g} recon@k MAE={r['recon_MAE_k99']:.4g} [{r['unit']}]")