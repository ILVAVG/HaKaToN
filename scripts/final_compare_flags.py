"""Приоритет 1.2: сравнение флага HGB v2 / torch clf / усреднение на val и mid-block."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
import grid_lib as gl  # noqa: E402
import tab_v3 as tv  # noqa: E402


def train_torch_clf(X, frame, tr, va, seed, epochs=120):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    xm = X.loc[tr].to_numpy().mean(0); xs = X.loc[tr].to_numpy().std(0); xs[xs < 1e-8] = 1
    Xtr = ((X.loc[tr].to_numpy() - xm) / xs).astype(np.float32)
    Xva = ((X.loc[va].to_numpy() - xm) / xs).astype(np.float32)
    ytr = frame["regime"].loc[tr].to_numpy(np.float32); yva = frame["regime"].loc[va].to_numpy(np.float32)
    cm = tv.MLP(Xtr.shape[1], 1, hidden=(256, 128))
    opt = torch.optim.Adam(cm.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr); Xv = torch.tensor(Xva); yvt = torch.tensor(yva)
    best = (1e9, None, -1); bad = 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 4096):
            idx = perm[s:s + 4096]
            opt.zero_grad(); loss = bce(cm(Xt[idx]).squeeze(-1), yt[idx]); loss.backward(); opt.step()
        cm.eval()
        with torch.no_grad():
            vl = float(bce(cm(Xv).squeeze(-1), yvt))
        if vl < best[0] - 1e-8:
            best = (vl, {k: v.clone() for k, v in cm.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
        if bad >= 20:
            break
    cm.load_state_dict(best[1]); cm.eval()
    return {"x_mean": xm, "x_scale": xs, "coefs": tv._export(cm)}


def proba_torch(md, X, ids):
    Z = ((X.loc[ids].to_numpy() - md["x_mean"]) / md["x_scale"]).astype(np.float64)
    return 1.0 / (1.0 + np.exp(-tv._np_forward(md["coefs"], Z).ravel()))


def eval_flag(y, p, thr):
    pred = (p >= thr).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {"F1": float(f1_score(y, pred, average="macro")),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "confusion": cm.tolist(), "threshold": float(thr)}


def run_split(Xh, Xt, frame, tr, va, te, tag, seed=42):
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                         early_stopping=True, validation_fraction=0.15,
                                         random_state=seed)
    hgb.fit(Xh.loc[tr], frame["regime"].loc[tr])
    ph_va = hgb.predict_proba(Xh.loc[va])[:, list(hgb.classes_).index(1)]
    md = train_torch_clf(Xt, frame, tr, va, seed)          # torch на phys
    mdb = train_torch_clf(Xh, frame, tr, va, seed)         # torch на base
    pt_va = proba_torch(md, Xt, va)
    pb_va = proba_torch(mdb, Xh, va)
    yv = frame["regime"].loc[va].to_numpy()
    yt = frame["regime"].loc[te].to_numpy()
    ph_te = hgb.predict_proba(Xh.loc[te])[:, list(hgb.classes_).index(1)]
    pt_te = proba_torch(md, Xt, te)
    pb_te = proba_torch(mdb, Xh, te)
    variants = {"hgb": (ph_va, ph_te), "torch": (pt_va, pt_te),
                "avg_hgb_torch": (0.5 * (ph_va + pt_va), 0.5 * (ph_te + pt_te)),
                "avg_torch": (0.5 * (pb_va + pt_va), 0.5 * (pb_te + pt_te))}
    out = {"tag": tag, "seed": seed, "n_val": len(va), "n_test": len(te),
           "valid_rate_test": float(yt.mean())}
    for name, (pv, pt) in variants.items():
        thr, _ = gl.best_threshold(yv, pv, "f1macro")
        out[name] = {"val": eval_flag(yv, pv, thr), "test": eval_flag(yt, pt, thr)}
    return out


def main():
    nodes, lines = gl.load_data()
    frame = gl.build_frame(nodes, lines)
    base = tv.build_features(frame, lines, nodes, "base")     # v2 base (с Pg)
    phys = tv.build_features(frame, lines, nodes, "phys")     # v3
    exp = frame["exp"]
    res = {"random": [], "midblock": None}
    for seed in (42, 7, 2024):
        tr, va, te = gl.split_experiences(exp, seed=seed, scheme="random")
        r = run_split(base, phys, frame, tr, va, te, f"random{seed}", seed)
        res["random"].append(r)
        print(f"random{seed}: HGB={r['hgb']['val']['F1']:.4f} torch={r['torch']['val']['F1']:.4f} "
              f"avg(hgb,torch)={r['avg_hgb_torch']['val']['F1']:.4f} avg(torch,torch)={r['avg_torch']['val']['F1']:.4f}", flush=True)
    mid = np.sort(exp[exp <= 129000]); n = len(mid)
    tr, va, te = mid[:int(.70 * n)], mid[int(.70 * n):int(.85 * n)], mid[int(.85 * n):]
    r = run_split(base, phys, frame, tr, va, te, "midblock", 42)
    res["midblock"] = r
    print(f"midblock: HGB={r['hgb']['val']['F1']:.4f} torch={r['torch']['val']['F1']:.4f} "
          f"avg(hgb,torch)={r['avg_hgb_torch']['val']['F1']:.4f} avg(torch,torch)={r['avg_torch']['val']['F1']:.4f}")
    # сводка по val (3 random seed)
    summ = {}
    for name in ("hgb", "torch", "avg_hgb_torch", "avg_torch"):
        v = np.array([x[name]["val"]["F1"] for x in res["random"]])
        summ[name] = {"val_F1_mean": float(v.mean()), "val_F1_std": float(v.std())}
    res["val_summary"] = summ
    (ROOT / "reports" / "final_flags.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("val summary:", json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()