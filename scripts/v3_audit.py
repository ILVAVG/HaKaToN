"""Шаг 1a: аудит признаков — Q=k*P и константные входы."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import grid_lib as gl  # noqa: E402

nodes, lines = gl.load_data()
frame = gl.build_frame(nodes, lines)
valid = nodes[nodes["regime_valid"] == 1]
rows = []
for n, g in valid.groupby("Номер"):
    p = g["P_н"].to_numpy(); q = g["Q_н"].to_numpy()
    m = p > 0
    if m.sum() == 0:
        continue
    k = q[m] / p[m]
    rows.append({"node": int(n), "k_mean": float(k.mean()), "k_std": float(k.std()),
                 "k_min": float(k.min()), "k_max": float(k.max()), "n": int(m.sum())})
kdf = pd.DataFrame(rows)
X = frame["X"]
const_cols = [c for c in X.columns if float(X[c].std(ddof=0)) < 1e-9]
out = {"q_over_p": rows,
       "q_over_p_global": {"k_mean": float(kdf.k_mean.mean()), "k_std_across_nodes": float(kdf.k_mean.std()),
                            "n_nodes": int(len(kdf))},
       "q_over_p_max_node_std": float(kdf.k_std.max()),
       "all_rows_constant": bool((kdf.k_std < 1e-4).all()),
       "x_const_cols": const_cols,
       "x_n_cols": int(X.shape[1])}
(ROOT / "reports" / "v3_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("Q=kP: nodes", len(kdf), "max per-node k std", round(kdf.k_std.max(), 6),
      "constant-per-node:", out["all_rows_constant"])
print("k range across nodes:", round(kdf.k_mean.min(), 4), "-", round(kdf.k_mean.max(), 4))
print("X cols", X.shape[1], "constant cols:", const_cols)