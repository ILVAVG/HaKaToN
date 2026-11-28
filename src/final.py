"""Финальный инференс (только numpy/pandas/joblib, без sklearn/torch).

Регрессия — v2 (sklearn MLP, экспорт в numpy), флаг — torch-классификатор (numpy-экспорт).
"""
from __future__ import annotations

import collections

import numpy as np
import pandas as pd

NODE_PRED_COLS = ["ID_опыта", "Номер", "V", "Delta", "Regime_valid"]
LINE_PRED_COLS = ["ID_опыта", "Номер", "Imax, A", "Izarg, %"]


def _forward(coefs, Z):
    z = np.asarray(Z, np.float64)
    for i, (W, b) in enumerate(coefs):
        z = z @ W + b
        if i < len(coefs) - 1:
            z = np.maximum(z, 0.0)
    return z


def _far_nodes(lines):
    adj = collections.defaultdict(set)
    for r in lines.drop_duplicates("Номер").itertuples(index=False):
        adj[int(r.N_s)].add(int(r.N_e)); adj[int(r.N_e)].add(int(r.N_s))
    if not adj:
        return set()
    if 999 in adj:
        dist = {999: 0}; dq = collections.deque([999])
    else:
        start = next(iter(adj)); dist = {start: 0}; dq = collections.deque([start])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1; dq.append(v)
    mx = max(dist.values())
    return {n for n, d in dist.items() if d >= mx - 1}


def build_all_features(nodes, lines):
    exp = np.sort(nodes["ID_опыта"].unique())
    pn = nodes.pivot_table(index="ID_опыта", columns="Номер", values="P_н", aggfunc="first")
    pg = nodes.pivot_table(index="ID_опыта", columns="Номер", values="P_г", aggfunc="first")
    pn = pn.reindex(exp).fillna(0.0); pg = pg.reindex(exp).fillna(0.0)
    umap = nodes.drop_duplicates("Номер").set_index("Номер")["U_ном"].astype(float)
    node_nums = [int(c) for c in pn.columns]
    feat_nodes = [n for n in node_nums if n != 999]
    data = {f"Pn_{n}": pn[n].to_numpy(float) for n in feat_nodes}
    for g in (29, 33):
        data[f"Pg_{g}"] = pg[g].to_numpy(float) if g in pg.columns else np.zeros(len(exp))
    sumPn = pn[feat_nodes].sum(axis=1).to_numpy(float) if feat_nodes else np.zeros(len(exp))
    maxPn = pn[feat_nodes].max(axis=1).to_numpy(float) if feat_nodes else np.zeros(len(exp))
    sumPg = data["Pg_29"] + data["Pg_33"]
    data["sumPn"] = sumPn; data["maxPn"] = maxPn; data["sumPg_in"] = sumPg
    data["balance"] = sumPg - sumPn
    c110 = [n for n in feat_nodes if abs(float(umap.get(n, 0.0)) - 110.0) < 1e-6]
    c220 = [n for n in feat_nodes if abs(float(umap.get(n, 0.0)) - 220.0) < 1e-6]
    data["sumPn_110"] = pn[c110].sum(axis=1).to_numpy(float) if c110 else np.zeros(len(exp))
    data["sumPn_220"] = pn[c220].sum(axis=1).to_numpy(float) if c220 else np.zeros(len(exp))
    data["sumPn2"] = sumPn ** 2
    data["slack_est"] = sumPn - 1200.0
    far = _far_nodes(lines)
    farcols = [n for n in feat_nodes if n in far]
    data["sumPn_far"] = pn[farcols].sum(axis=1).to_numpy(float) if farcols else np.zeros(len(exp))
    data["sumPn_far_ratio"] = data["sumPn_far"] / (sumPn + 1e-6)
    return pd.DataFrame(data, index=exp)


def _reg_pred(md, Xall, features):
    X = Xall.reindex(columns=features, fill_value=0.0).to_numpy(np.float64)
    Z = (X - md["x_mean"]) / md["x_scale"]
    return _forward(md["coefs"], Z) * md["y_scale"] + md["y_mean"]


def predict(nodes, lines, bundle, zero_invalid=True):
    exp = np.sort(nodes["ID_опыта"].unique())
    Xall = build_all_features(nodes, lines)
    out = {g: _reg_pred(md, Xall, bundle["reg_features"]) for g, md in bundle["reg"].items()}

    Zc = (Xall.reindex(columns=bundle["clf_features"], fill_value=0.0).to_numpy(np.float64)
          - bundle["clf"]["x_mean"]) / bundle["clf"]["x_scale"]
    prob = 1.0 / (1.0 + np.exp(-_forward(bundle["clf"]["coefs"], Zc).ravel()))
    regime = pd.Series((prob >= bundle["threshold"]).astype(int), index=exp)

    v_cols, d_cols, iz_cols = bundle["v_cols"], bundle["d_cols"], bundle["iz_cols"]
    V, D, Iz = out["v"], out["d"], out["iz"]
    iz_pos = {int(c): i for i, c in enumerate(iz_cols)}
    groups = {}
    for r in lines.drop_duplicates("Номер").itertuples(index=False):
        key = (int(r.N_s), int(r.N_e), int(r.type), round(float(r.R), 5), round(float(r.X), 5),
               round(float(r.B), 5), round(float(r.Kt), 5))
        groups.setdefault(key, []).append(int(r.Номер))
    for _, members in groups.items():
        members = [m for m in members if m in iz_pos]
        if len(members) > 1:
            col = np.mean([Iz[:, iz_pos[m]] for m in members], axis=0)
            for m in members:
                Iz[:, iz_pos[m]] = col

    Vlook = {int(c): V[:, i] for i, c in enumerate(v_cols)}
    Dlook = {int(c): D[:, i] for i, c in enumerate(d_cols)}
    for c, val in bundle["v_const"].items():
        Vlook[int(c)] = np.full(len(exp), float(val))
    for c, val in bundle["d_const"].items():
        Dlook[int(c)] = np.full(len(exp), float(val))
    for c, mode in bundle.get("quasi_v", {}).items():
        if int(c) in Vlook:
            Vlook[int(c)] = np.full(len(exp), float(mode))

    pos = {int(e): i for i, e in enumerate(exp)}
    pn = pd.DataFrame({"ID_опыта": nodes["ID_опыта"].to_numpy(), "Номер": nodes["Номер"].to_numpy()})
    rows = np.array([pos[int(e)] for e in nodes["ID_опыта"]])
    nums = nodes["Номер"].astype(int).to_numpy()
    pn["V"] = [Vlook[n][r] for n, r in zip(nums, rows)]
    pn["Delta"] = [Dlook[n][r] for n, r in zip(nums, rows)]
    pn["Regime_valid"] = nodes["ID_опыта"].map(regime).astype(int).to_numpy()

    pl = pd.DataFrame({"ID_опыта": lines["ID_опыта"].to_numpy(), "Номер": lines["Номер"].to_numpy()})
    lrows = np.array([pos[int(e)] for e in lines["ID_опыта"]])
    lnums = lines["Номер"].astype(int).to_numpy()
    idop = np.asarray(bundle["idop_nominal"], dtype=float)
    izvals = np.array([Iz[r, iz_pos[n]] for n, r in zip(lnums, lrows)])
    pl["Izarg, %"] = izvals
    pl["Imax, A"] = izvals * idop[[iz_pos[n] for n in lnums]] / 100.0
    pl["Izarg, %"] = pl["Izarg, %"].clip(lower=0.0)
    pl["Imax, A"] = pl["Imax, A"].clip(lower=0.0)

    mn = pn["Regime_valid"].to_numpy() == 0
    if zero_invalid:
        pn.loc[mn, ["V", "Delta"]] = 0.0
        ml = lines["ID_опыта"].map(regime).astype(int).to_numpy() == 0
        pl.loc[ml, ["Imax, A", "Izarg, %"]] = 0.0
    return pn[NODE_PRED_COLS], pl[LINE_PRED_COLS], regime