"""Train the numpy submission bundle and report metrics on a held-out split."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib

ROOT = Path(__file__).resolve().parents[1]


def export_reg(model, xs, ys, cols):
    return {"x_mean": np.asarray(xs.mean_, float), "x_scale": np.asarray(xs.scale_, float),
            "y_mean": np.asarray(ys.mean_, float), "y_scale": np.asarray(ys.scale_, float),
            "coefs": [(np.asarray(W, float), np.asarray(b, float))
                      for W, b in zip(model.coefs_, model.intercepts_)], "cols": list(cols)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nodes", type=Path, default=ROOT / "dataset" / "train_nodes.csv")
    ap.add_argument("--lines", type=Path, default=ROOT / "dataset" / "train_lines.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "weights_retrained_numpy.joblib")
    args = ap.parse_args()

    from sklearn.metrics import f1_score, mean_absolute_error

    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import grid_lib as gl  # noqa: E402
    import grid_mlp  # noqa: E402
    import tab_v3 as tv  # noqa: E402
    import final as fin  # noqa: E402
    import final_compare_flags as fcf  # noqa: E402

    nodes, lines = gl.load_data(args.nodes, args.lines)
    frame = gl.build_frame(nodes, lines)
    base = frame["X"]
    phys = tv.build_features(frame, lines, nodes, "phys")
    exp = frame["exp"]
    tr, va, te = gl.split_experiences(exp, seed=42, scheme="random")
    fit_ids = np.sort(np.concatenate([tr, va]))
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(fit_ids))
    nsub = int(0.85 * len(fit_ids))
    sub_tr = np.sort(fit_ids[perm[:nsub]]); sub_va = np.sort(fit_ids[perm[nsub:]])

    t = time.time()
    b2 = grid_mlp.fit_bundle(frame, sub_tr, config=grid_mlp.MEDIUM, seed=42,
                             parallel_avg=True, snap=True, verbose=True)
    print("v2 regression fitted", round(time.time() - t, 1), "s", flush=True)
    reg = {"v": export_reg(b2["v_model"], b2["v_xs"], b2["v_ys"], b2["v_cols"]),
           "d": export_reg(b2["d_model"], b2["d_xs"], b2["d_ys"], b2["d_cols"]),
           "iz": export_reg(b2["iz_model"], b2["iz_xs"], b2["iz_ys"], b2["iz_cols"])}

    t = time.time()
    clf = fcf.train_torch_clf(phys, frame, sub_tr, sub_va, seed=42)
    print("torch clf fitted", round(time.time() - t, 1), "s", flush=True)
    pv = fcf.proba_torch(clf, phys, sub_va)
    thr, _ = gl.best_threshold(frame["regime"].loc[sub_va].to_numpy(), pv, "f1macro")

    bundle = {"kind": "final_numpy",
              "reg_features": list(base.columns), "clf_features": list(phys.columns),
              "reg": reg, "clf": clf, "threshold": float(thr),
              "v_cols": list(b2["v_cols"]), "d_cols": list(b2["d_cols"]),
              "iz_cols": list(b2["iz_cols"]),
              "v_const": b2["v_const_val"], "d_const": b2["d_const_val"],
              "quasi_v": b2.get("quasi_v", {}),
              "idop_nominal": np.asarray(b2["idop_nominal"].reindex(b2["iz_cols"]), float)}
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    print("saved", out.name, round(out.stat().st_size / 1e6, 2), "MB; threshold", round(thr, 3),
          "sub_train", len(sub_tr), "sub_val", len(sub_va), flush=True)

    # ---------- ЕДИНСТВЕННЫЙ замер на test ----------
    tn = nodes[nodes["ID_опыта"].isin(set(te))].copy()
    tl = lines[lines["ID_опыта"].isin(set(te))].copy()
    pn, pl, reg_series = fin.predict(tn, tl, bundle, zero_invalid=False)
    mn = tn[["ID_опыта", "Номер", "U_ном", "V", "Delta", "regime_valid", "P_н"]].merge(
        pn, on=["ID_опыта", "Номер"], suffixes=("_t", "_p"))
    val = mn[mn["regime_valid"] == 1]
    vcols = bundle["v_cols"]; dcols = bundle["d_cols"]
    vv = val[val["Номер"].isin(vcols)]; dd = val[val["Номер"].isin(dcols)]
    ml = tl[["ID_опыта", "Номер", "I_max", "I_zarg"]].merge(pl, on=["ID_опыта", "Номер"])
    mlv = ml[ml["ID_опыта"].isin(set(val["ID_опыта"]))]
    from sklearn.metrics import r2_score as _r2
    per = []
    for n, g in vv.groupby("Номер"):
        if g["V_t"].std() > 1e-6:
            per.append(_r2(g["V_t"], g["V_p"]))
    ytrue = tn.groupby("ID_опыта")["regime_valid"].first()
    ypred = reg_series.reindex(ytrue.index)
    res = {"threshold": float(thr),
           "F1": float(f1_score(ytrue, ypred, average="macro")),
           "V_MAE": float(mean_absolute_error(vv["V_t"], vv["V_p"])),
           "V_R2n": float(np.mean(per)),
           "Delta_MAE": float(mean_absolute_error(dd["Delta_t"], dd["Delta_p"])),
           "Izarg_MAE": float(mean_absolute_error(mlv["I_zarg"], mlv["Izarg, %"])),
           "Imax_MAE": float(mean_absolute_error(mlv["I_max"], mlv["Imax, A"]))}
    # квинтили нагрузки
    agg = val.assign(ae=np.abs(val["V_t"] - val["V_p"])).groupby("ID_опыта")["ae"].mean()
    sumpn = frame["Pn"].sum(axis=1).loc[te].reindex(agg.index)
    j = pd.concat([sumpn.rename("sumPn"), agg.rename("ae")], axis=1).dropna()
    q = pd.qcut(j["sumPn"], 5, labels=False, duplicates="drop")
    res["V_quintiles"] = [float(j.loc[q == k, "ae"].mean()) for k in sorted(pd.unique(q))]
    report_path = ROOT / "reports" / "final_test.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TEST (single):", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
