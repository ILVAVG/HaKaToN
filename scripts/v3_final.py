"""Шаг 7: финальное обучение v3 на train+val, экспорт models/weights_v3_numpy.joblib."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import grid_lib as gl  # noqa: E402
import tab_v3 as tv  # noqa: E402
import v3_eval as ve  # noqa: E402

CFG = dict(hidden=(256, 128), patience=50, lr=2e-3, wd=1e-4, batch=8192,
           ensemble=1, epochs={"v": 150, "d": 250, "iz": 250})
VARIANT = "phys"

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
X = tv.build_features(frame, lines, nodes, VARIANT)
exp = frame["exp"]
tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
fit_ids = np.sort(np.concatenate([tr, va]))
rng = np.random.default_rng(123)
perm = rng.permutation(len(fit_ids))
nsub = int(0.85 * len(fit_ids))
sub_tr = np.sort(fit_ids[perm[:nsub]]); sub_va = np.sort(fit_ids[perm[nsub:]])

t = time.time()
b = tv.fit_bundle(X, frame, sub_tr, sub_va, CFG, seed=42)
pv = tv.predict_from_X(b, X.loc[sub_va], apply_parallel=False)["prob"]
b["threshold"] = gl.best_threshold(frame["regime"].loc[sub_va].to_numpy(), pv, "f1macro")[0]
b["variant"] = VARIANT
Path(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(b, ROOT / "models" / "weights_v3_numpy.joblib")
print("saved weights_v3_numpy.joblib", round((ROOT / "models" / "weights_v3_numpy.joblib").stat().st_size / 1e6, 2), "MB",
      "fit_time", round(time.time() - t, 1), "s", "threshold", b["threshold"], flush=True)

# единственный замер на test
mt = ve.metrics(b, X, frame, lines, te, b["threshold"])
print("TEST:", json.dumps(mt, ensure_ascii=False))
(ROOT / "reports" / "v3_final.json").write_text(json.dumps(
    {"variant": VARIANT, "threshold": b["threshold"], "test": mt,
     "fit_ids": int(len(fit_ids)), "sub_train": int(len(sub_tr)), "sub_val": int(len(sub_va))},
    ensure_ascii=False, indent=2), encoding="utf-8")