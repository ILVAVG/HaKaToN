"""Табличная модель v3: torch MLP с раздельными головами V/Delta/Iz + numpy-инференс.

Признаки только из входов (P_н,Q_н,P_г без 999, U_ном, геометрия). Утечек нет.
Экспорт — plain-numpy бандл (joblib/npz).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import grid_lib as gl

torch.set_num_threads(4)
DEFAULT_EPOCHS = {"v": 150, "d": 250, "iz": 250}


# ----------------------------- признаки -----------------------------
def _umap(nodes):
    return nodes.drop_duplicates("Номер").set_index("Номер")["U_ном"].astype(float).to_dict()


def _far_nodes(lines):
    import collections
    geo = lines.drop_duplicates("Номер")
    adj = collections.defaultdict(set)
    for r in geo.itertuples(index=False):
        adj[int(r.N_s)].add(int(r.N_e)); adj[int(r.N_e)].add(int(r.N_s))
    dist = {999: 0}; dq = collections.deque([999])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1; dq.append(v)
    if not dist:
        return set()
    mx = max(dist.values())
    return {n for n, d in dist.items() if d >= mx - 1}


def build_features(frame, lines, nodes, variant="base"):
    X = frame["X"].copy()
    if variant == "noPg":
        return X.drop(columns=[c for c in X.columns if c.startswith("Pg_")])
    if variant == "base":
        return X
    U = _umap(nodes)
    Pn = frame["Pn"]
    node_u = {int(c): U[int(c)] for c in Pn.columns}
    cols110 = [c for c in Pn.columns if node_u[int(c)] == 110.0]
    cols220 = [c for c in Pn.columns if node_u[int(c)] == 220.0]
    X = X.copy()
    X["sumPn_110"] = Pn[cols110].sum(axis=1).to_numpy()
    X["sumPn_220"] = Pn[cols220].sum(axis=1).to_numpy()
    X["sumPn2"] = (frame["Pn"].sum(axis=1) ** 2).to_numpy()
    X["slack_est"] = (frame["Pn"].sum(axis=1) - 1200.0).to_numpy()
    far = _far_nodes(lines)
    farcols = [c for c in Pn.columns if int(c) in far]
    X["sumPn_far"] = Pn[farcols].sum(axis=1).to_numpy() if farcols else 0.0
    X["sumPn_far_ratio"] = X["sumPn_far"] / (X["sumPn"] + 1e-6)
    return X


# ----------------------------- модель -----------------------------
class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=(256, 128), dropout=0.0):
        super().__init__()
        layers = []; prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _fit_mlp(Xtr, Ytr, Xva, Yva, cfg, seed, out_dim, epochs):
    torch.manual_seed(seed)
    model = MLP(Xtr.shape[1], out_dim, hidden=cfg["hidden"], dropout=cfg.get("dropout", 0.0))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 1e-4))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=12)
    Xt = torch.tensor(Xtr); Yt = torch.tensor(Ytr)
    Xv = torch.tensor(Xva); Yv = torch.tensor(Yva)
    mse = nn.MSELoss(); bs = cfg.get("batch", 8192)
    best = (1e9, None, -1); patience = cfg.get("patience", 40); bad = 0; n = len(Xt)
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(); loss = mse(model(Xt[idx]), Yt[idx]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(mse(model(Xv), Yv))
        sched.step(vl)
        if vl < best[0] - 1e-8:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep); bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best[1]); model.eval()
    return model, best[2], best[0]


def _export(model):
    coefs = []
    for m in model.net:
        if isinstance(m, nn.Linear):
            coefs.append((m.weight.detach().numpy().T.astype(np.float64),
                          m.bias.detach().numpy().astype(np.float64)))
    return coefs


def _np_forward(coefs, X):
    z = np.asarray(X, np.float64)
    for i, (W, b) in enumerate(coefs):
        z = z @ W + b
        if i < len(coefs) - 1:
            z = np.maximum(z, 0.0)
    return z


# ----------------------------- фит/прогноз -----------------------------
def _targets(frame, trv):
    vt = frame["V"].loc[trv]; dt = frame["Delta"].loc[trv]
    v_const = {int(c): float(vt[c].iloc[0]) for c in vt.columns if vt[c].std(ddof=0) < 1e-6}
    d_const = {int(c): float(dt[c].iloc[0]) for c in dt.columns if dt[c].std(ddof=0) < 1e-6}
    return ({int(c) for c in vt.columns if int(c) not in v_const},
            {int(c) for c in dt.columns if int(c) not in d_const},
            [int(c) for c in frame["Izarg"].columns], v_const, d_const)


def fit_bundle(X, frame, tr, va, cfg, seed=42):
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr = np.asarray(tr); va = np.asarray(va); vr = frame["regime"]
    trv = tr[vr.loc[tr].to_numpy() == 1]; vav = va[vr.loc[va].to_numpy() == 1]
    v_set, d_set, iz_cols, v_const, d_const = _targets(frame, trv)
    v_cols = [int(c) for c in frame["V"].columns if int(c) in v_set]
    d_cols = [int(c) for c in frame["Delta"].columns if int(c) in d_set]

    xm = X.loc[tr].to_numpy().mean(0); xs_ = X.loc[tr].to_numpy().std(0)
    xs_[xs_ < 1e-8] = 1.0
    Xtr = ((X.loc[trv].to_numpy() - xm) / xs_).astype(np.float32)
    Xva = ((X.loc[vav].to_numpy() - xm) / xs_).astype(np.float32)

    groups = {"v": (v_cols, frame["V"]), "d": (d_cols, frame["Delta"]),
              "iz": (iz_cols, frame["Izarg"])}
    epochs = cfg.get("epochs", DEFAULT_EPOCHS)
    reg = {}
    for g, (cols, target) in groups.items():
        Ytr = target.loc[trv, cols].to_numpy(np.float64)
        Yva = target.loc[vav, cols].to_numpy(np.float64)
        ym = Ytr.mean(0); ys = Ytr.std(0); ys[ys < 1e-8] = 1.0
        Ytrz = ((Ytr - ym) / ys).astype(np.float32); Yvaz = ((Yva - ym) / ys).astype(np.float32)
        pca = cfg.get("pca", 0)
        comp = None
        if pca:
            _, _, Vt_ = np.linalg.svd(Ytrz - Ytrz.mean(0), full_matrices=False)
            comp = Vt_[:pca]; Ytr_z = Ytrz @ comp.T; Yva_z = Yvaz @ comp.T
        else:
            Ytr_z = Ytrz; Yva_z = Yvaz
        models = []
        for k in range(cfg.get("ensemble", 1)):
            print(f"  [{g}] model {k+1}/{cfg.get('ensemble',1)} seed={seed+k}", flush=True)
            m, ne, vl = _fit_mlp(Xtr, Ytr_z, Xva, Yva_z, cfg, seed + k,
                                 Ytr_z.shape[1], epochs[g])
            models.append({"coefs": _export(m), "n_iter": ne, "val": vl})
        reg[g] = {"cols": cols, "ymean": ym, "yscale": ys, "pca": pca,
                  "components": comp, "models": models}

    # классификатор флага: HGB (отчёт) + torch MLP (numpy-экспорт)
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                         early_stopping=True, validation_fraction=0.15,
                                         random_state=seed)
    clf.fit(X.loc[tr], vr.loc[tr])
    Xtrc = ((X.loc[tr].to_numpy() - xm) / xs_).astype(np.float32)
    Xvac = ((X.loc[va].to_numpy() - xm) / xs_).astype(np.float32)
    ytr = vr.loc[tr].to_numpy(np.float32); yva = vr.loc[va].to_numpy(np.float32)
    torch.manual_seed(seed)
    cm = MLP(Xtrc.shape[1], 1, hidden=cfg.get("clf_hidden", (256, 128)))
    opt = torch.optim.Adam(cm.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtrc); yt = torch.tensor(ytr); Xv = torch.tensor(Xvac); yvt = torch.tensor(yva)
    best = (1e9, None, -1); bad = 0
    for ep in range(1, 120):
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

    return {"kind": "tab_v3_numpy", "features": list(X.columns),
            "x_mean": xm, "x_scale": xs_, "reg": reg,
            "clf_coefs": _export(cm), "clf_val": best[0],
            "v_cols": v_cols, "d_cols": d_cols, "iz_cols": iz_cols,
            "v_const": v_const, "d_const": d_const,
            "quasi_v": gl.quasi_constant_nodes(frame["V"].loc[trv]),
            "idop_nominal": frame["Idop"].loc[trv].mean(axis=0).reindex(iz_cols).to_numpy(),
            "cfg": cfg, "seed": seed}


def predict_from_X(bundle, Xdf, apply_parallel=True, lines=None):
    Z = ((Xdf.reindex(columns=bundle["features"], fill_value=0.0).to_numpy() - bundle["x_mean"])
         / bundle["x_scale"]).astype(np.float64)
    out = {}
    for g, md in bundle["reg"].items():
        preds = [_np_forward(m["coefs"], Z) for m in md["models"]]
        z = np.mean(preds, axis=0)
        if md["pca"]:
            z = z @ md["components"]
        out[g] = z * md["yscale"] + md["ymean"]
    prob = 1.0 / (1.0 + np.exp(-_np_forward(bundle["clf_coefs"], Z).ravel()))
    Izdf = pd.DataFrame(out["iz"], index=Xdf.index, columns=bundle["iz_cols"])
    if apply_parallel and lines is not None:
        Izdf = gl.average_parallel_izarg(Izdf, gl.parallel_groups(lines))
    Vdf = pd.DataFrame(out["v"], index=Xdf.index, columns=bundle["v_cols"])
    Ddf = pd.DataFrame(out["d"], index=Xdf.index, columns=bundle["d_cols"])
    for c, val in bundle["v_const"].items():
        Vdf[c] = val
    for c, val in bundle["d_const"].items():
        Ddf[c] = val
    for c, mode in bundle.get("quasi_v", {}).items():
        if c in Vdf.columns:
            Vdf[c] = mode
    return {"prob": prob, "V": Vdf, "D": Ddf, "Iz": Izdf}
