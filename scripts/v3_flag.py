"""Шаг 5: флаг regime_valid (HGB) на новых признаках; random/blocks/mid-block."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import grid_lib as gl  # noqa: E402
import tab_v3 as tv  # noqa: E402

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
X = tv.build_features(frame, lines, nodes, "noPg")
exp = frame["exp"]
reg = frame["regime"]


def fit_eval(tr, va, te, tag):
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                         early_stopping=True, validation_fraction=0.15,
                                         random_state=42)
    clf.fit(X.loc[tr], reg.loc[tr])
    pv = clf.predict_proba(X.loc[va])[:, list(clf.classes_).index(1)]
    thr, _ = gl.best_threshold(reg.loc[va].to_numpy(), pv, "f1macro")
    pt = clf.predict_proba(X.loc[te])[:, list(clf.classes_).index(1)]
    yt = reg.loc[te].to_numpy(); pred = (pt >= thr).astype(int)
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    out = {"tag": tag, "threshold": thr,
           "F1_macro": float(f1_score(yt, pred, average="macro")),
           "precision_valid": float(precision_score(yt, pred, zero_division=0)),
           "recall_valid": float(recall_score(yt, pred, zero_division=0)),
           "confusion": cm.tolist(), "n_test": int(len(te)), "valid_rate": float(yt.mean())}
    return out


res = {"variant": "noPg"}
for seed in (42, 7, 2024):
    tr, va, te = gl.split_experiences(exp, seed=seed, scheme="random")
    r = fit_eval(tr, va, te, f"random{seed}")
    res[f"random{seed}"] = r
    print(f"random{seed}: F1={r['F1_macro']:.4f} P={r['precision_valid']:.4f} "
          f"R={r['recall_valid']:.4f} valid_rate={r['valid_rate']:.3f} cm={r['confusion']}", flush=True)

tr, va, te = gl.split_experiences(exp, seed=42, scheme="blocks")
r = fit_eval(tr, va, te, "blocks_id")
res["blocks"] = r
print(f"blocks: F1={r['F1_macro']:.4f} valid_rate={r['valid_rate']:.3f} cm={r['confusion']}")

# mid-block: только валидная часть диапазона ID (<=129000), блочный сплит
mid = np.sort(exp[exp <= 129000])
n = len(mid); ntr = int(0.70 * n); nva = int(0.15 * n)
tr, va, te = mid[:ntr], mid[ntr:ntr + nva], mid[ntr + nva:]
r = fit_eval(tr, va, te, "mid_block")
res["mid_block"] = r
print(f"mid_block: F1={r['F1_macro']:.4f} valid_rate={r['valid_rate']:.3f} cm={r['confusion']}")

(ROOT / "reports" / "v3_flag.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")