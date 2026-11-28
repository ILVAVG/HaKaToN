"""Приёмочные тесты финального сабмита (контракт baseline_solution_final.py)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "baseline_solution_final.py"
PY = ROOT / ".venv310" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)
PY_CLEAN = ROOT / ".venv_clean" / "Scripts" / "python.exe"
DATA = ROOT / "data"
NODE_COLS = ["ID_опыта", "Номер", "V", "Delta", "Regime_valid"]
LINE_COLS = ["ID_опыта", "Номер", "Imax, A", "Izarg, %"]


def run(nodes_df, lines_df, py=None, timeout=900):
    td = tempfile.mkdtemp(prefix="finaltest_")
    npath = os.path.join(td, "nodes.csv"); lpath = os.path.join(td, "lines.csv")
    nodes_df.to_csv(npath, index=False); lines_df.to_csv(lpath, index=False)
    out = os.path.join(td, "out")
    t0 = time.time()
    r = subprocess.run([str(py or PY), str(SCRIPT), "--nodes", npath, "--lines", lpath,
                        "--out-dir", out], capture_output=True, text=True, cwd=str(ROOT),
                       timeout=timeout)
    dt = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"script failed rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    pn = pd.read_csv(os.path.join(out, "pred_nodes.csv"))
    pl = pd.read_csv(os.path.join(out, "pred_lines.csv"))
    return pn, pl, dt


def my_test():
    return pd.read_csv(ROOT / "my_test" / "nodes.csv"), pd.read_csv(ROOT / "my_test" / "lines.csv")


class TestFinalContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bn, cls.bl = my_test()
        cls.pn, cls.pl, _ = run(cls.bn, cls.bl)

    def test_01_columns_types_rows(self):
        self.assertEqual(list(self.pn.columns), NODE_COLS)
        self.assertEqual(list(self.pl.columns), LINE_COLS)
        self.assertEqual(len(self.pn), len(self.bn))
        self.assertEqual(len(self.pl), len(self.bl))
        self.assertTrue(set(self.pn["Regime_valid"].unique()).issubset({0, 1}))
        self.assertEqual(self.pn.groupby("ID_опыта")["Regime_valid"].nunique().max(), 1)
        self.assertFalse(self.pn[["V", "Delta"]].isna().any().any())
        self.assertFalse(self.pl[["Imax, A", "Izarg, %"]].isna().any().any())
        self.assertTrue(np.isfinite(self.pn[["V", "Delta"]].to_numpy(float)).all())
        self.assertTrue(np.isfinite(self.pl[["Imax, A", "Izarg, %"]].to_numpy(float)).all())

    def test_02_without_target_columns(self):
        bn = self.bn.drop(columns=["V", "Delta", "regime_valid"])
        bl = self.bl.drop(columns=["I_max", "I_доп", "I_zarg"])
        pn2, pl2, _ = run(bn, bl)
        m = self.pn.merge(pn2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        mm = self.pl.merge(pl2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        self.assertLess(float((m["V_a"] - m["V_b"]).abs().max()), 1e-9)
        self.assertLess(float((m["Delta_a"] - m["Delta_b"]).abs().max()), 1e-9)
        self.assertLess(float((mm["Izarg, %_a"] - mm["Izarg, %_b"]).abs().max()), 1e-9)

    def test_03_experience_without_node999(self):
        e = 4
        sub = self.pn[self.pn["ID_опыта"] == e]
        self.assertEqual(len(sub), 34)
        self.assertNotIn(999, set(sub["Номер"]))
        self.assertFalse(sub[["V", "Delta"]].isna().any().any())

    def test_04_without_idop(self):
        bl = self.bl.drop(columns=["I_доп"])
        pn2, pl2, _ = run(self.bn, bl)
        self.assertEqual(len(pl2), len(bl))
        self.assertFalse(pl2[["Imax, A", "Izarg, %"]].isna().any().any())

    def test_05_shuffled_rows(self):
        bn = self.bn.sample(frac=1.0, random_state=1).reset_index(drop=True)
        bl = self.bl.sample(frac=1.0, random_state=2).reset_index(drop=True)
        pn2, pl2, _ = run(bn, bl)
        m = self.pn.merge(pn2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        mm = self.pl.merge(pl2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        self.assertLess(float((m["V_a"] - m["V_b"]).abs().max()), 1e-9)
        self.assertLess(float((mm["Izarg, %_a"] - mm["Izarg, %_b"]).abs().max()), 1e-9)

    def test_06_extra_columns(self):
        bn = self.bn.copy(); bn["foo"] = 1.0; bl = self.bl.copy(); bl["bar"] = "x"
        pn2, pl2, _ = run(bn, bl)
        m = self.pn.merge(pn2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        self.assertLess(float((m["V_a"] - m["V_b"]).abs().max()), 1e-9)

    def test_07_invalid_flag_zeroes(self):
        nodes = pd.read_csv(DATA / "train_nodes_34_100000.csv",
                            dtype={"ID_опыта": "int32", "Номер": "int16"})
        has999 = set(nodes.loc[nodes["Номер"] == 999, "ID_опыта"].unique())
        valid = nodes.groupby("ID_опыта")["regime_valid"].first()
        inv = sorted(e for e in has999 if int(valid.loc[e]) == 0)[:40]
        bn = nodes[nodes["ID_опыта"].isin(inv)]
        parts = []
        for ch in pd.read_csv(DATA / "train_lines_34_100000.csv", chunksize=1_000_000):
            parts.append(ch[ch["ID_опыта"].isin(inv)])
        bl = pd.concat(parts)
        pn, pl, _ = run(bn, bl)
        bad = pn[pn["Regime_valid"] == 0]
        self.assertGreater(len(bad), 0, "нет предсказано-невалидных опытов для проверки")
        self.assertTrue((bad["V"] == 0).all() and (bad["Delta"] == 0).all())
        badexp = set(bad["ID_опыта"])
        bl_bad = pl[pl["ID_опыта"].isin(badexp)]
        self.assertTrue((bl_bad["Imax, A"] == 0).all() and (bl_bad["Izarg, %"] == 0).all())

    def test_08_parallel_lines(self):
        ln = self.bl.drop_duplicates("Номер").copy()
        key = ln[["N_s", "N_e", "type", "R", "X", "B", "Kt"]].round(5).astype(str).agg("|".join, axis=1)
        groups = ln.assign(g=key).groupby("g")["Номер"].apply(list)
        dup = [g for g in groups if len(g) > 1]
        self.assertGreater(len(dup), 0)
        worst = 0.0
        for exp in self.pl["ID_опыта"].unique():
            sub = self.pl[self.pl["ID_опыта"] == exp]
            vals = dict(zip(sub["Номер"], sub["Izarg, %"]))
            for g in dup:
                v = [vals[x] for x in g if x in vals]
                if len(v) > 1:
                    worst = max(worst, max(v) - min(v))
        self.assertLess(worst, 1e-6, f"parallel spread={worst}")

    def test_09_speed_10000(self):
        nodes = pd.read_csv(DATA / "train_nodes_34_100000.csv",
                            dtype={"ID_опыта": "int32", "Номер": "int16"})
        exps = np.sort(nodes["ID_опыта"].unique())[:10000]
        bn = nodes[nodes["ID_опыта"].isin(set(exps))]
        parts = []
        for ch in pd.read_csv(DATA / "train_lines_34_100000.csv", chunksize=1_000_000):
            parts.append(ch[ch["ID_опыта"].isin(set(exps))])
        bl = pd.concat(parts)
        pn, pl, dt = run(bn, bl, timeout=1200)
        print(f"\n[speed] 10000 опытов: {dt:.1f} c")
        if dt > 300:
            print("[speed] WARNING: > 5 минут")
        self.assertEqual(len(pn), len(bn))
        self.assertEqual(len(pl), len(bl))

    def test_10_clean_env(self):
        if not PY_CLEAN.exists():
            self.skipTest("нет .venv_clean")
        r = subprocess.run([str(PY_CLEAN), "-c", "import sklearn"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0, "sklearn должен отсутствовать")
        r = subprocess.run([str(PY_CLEAN), "-c", "import torch"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0, "torch должен отсутствовать")
        pn, pl, _ = run(self.bn, self.bl, py=PY_CLEAN)
        self.assertEqual(list(pn.columns), NODE_COLS)
        self.assertEqual(list(pl.columns), LINE_COLS)
        m = self.pn.merge(pn, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        self.assertLess(float((m["V_a"] - m["V_b"]).abs().max()), 1e-9)

    def test_11_determinism(self):
        pn2, pl2, _ = run(self.bn, self.bl)
        m = self.pn.merge(pn2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        mm = self.pl.merge(pl2, on=["ID_опыта", "Номер"], suffixes=("_a", "_b"))
        self.assertLess(float((m["V_a"] - m["V_b"]).abs().max()), 1e-12)
        self.assertLess(float((mm["Izarg, %_a"] - mm["Izarg, %_b"]).abs().max()), 1e-12)


if __name__ == "__main__":
    unittest.main()