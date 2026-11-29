"""Финальный сабмит: чистый numpy/pandas/joblib инференс.

python baseline_solution_final.py --nodes test_nodes.csv --lines test_lines.csv --out-dir predictions_final
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import final as fin  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "models" / "weights_final_numpy.joblib"

NODE_ALIASES = {"idопыта": "ID_опыта", "номер": "Номер", "uном": "U_ном", "уном": "U_ном",
                "pн": "P_н", "qн": "Q_н", "pг": "P_г", "v": "V", "delta": "Delta",
                "regimevalid": "regime_valid"}
LINE_ALIASES = {"idопыта": "ID_опыта", "номер": "Номер", "ns": "N_s", "ne": "N_e",
                "type": "type", "r": "R", "x": "X", "b": "B", "kt": "Kt",
                "imax": "I_max", "iдоп": "I_доп", "izarg": "I_zarg", "izagr": "I_zarg"}


def _key(s):
    return (str(s).replace("_", "").replace(" ", "").replace(",", "")
            .replace("%", "").replace(".", "").lower())


def normalize(df, aliases):
    return df.rename(columns={c: aliases[_key(c)] for c in df.columns if _key(c) in aliases})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    nodes = normalize(pd.read_csv(args.nodes), NODE_ALIASES)
    lines = normalize(pd.read_csv(args.lines), LINE_ALIASES)
    if "P_н" not in nodes.columns:
        raise SystemExit("nodes: нет колонки P_н")
    if "P_г" not in nodes.columns:
        nodes["P_г"] = 0.0
    if "U_ном" not in nodes.columns:
        nodes["U_ном"] = 0.0
    bundle = joblib.load(args.weights)
    pn, pl, _ = fin.predict(nodes, lines, bundle, zero_invalid=True)
    pn.to_csv(args.out_dir / "pred_nodes.csv", index=False)
    pl.to_csv(args.out_dir / "pred_lines.csv", index=False)
    print(f"Готово: {args.out_dir/'pred_nodes.csv'}, {args.out_dir/'pred_lines.csv'}")


if __name__ == "__main__":
    main()