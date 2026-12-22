"""Effort correction (Appendix D.2, TEX lines 1893 to 1990) and signal production (Step 1.1, TEX lines 1997 to 2005).

Uses applications with a valid effort measurement: columns worker_id, x, signal, t_min (measured minutes).
"""
import numpy as np
import pandas as pd
from .config import SWITCHES as S


def _within_fit(g):
    """s on log t with worker fixed effects inside one group. Returns K, gamma, V_eps."""
    lt, s = np.log(g["t_min"].values), g["signal"].values
    w = g["worker_id"].values
    dm_lt = lt - pd.Series(lt).groupby(w).transform("mean").values
    dm_s = s - pd.Series(s).groupby(w).transform("mean").values
    sxx = (dm_lt ** 2).sum()
    n, nw = len(g), len(np.unique(w))
    if sxx > 1e-12 and n - nw - 1 > 0:
        gam = (dm_lt * dm_s).sum() / sxx
        resid = dm_s - gam * dm_lt
        v = (resid ** 2).sum() / (n - nw - 1)
    else:  # every worker seen once in this group: pooled OLS (choice recorded)
        X = np.column_stack([np.ones(n), lt])
        beta, *_ = np.linalg.lstsq(X, s, rcond=None)
        gam = beta[1]
        v = ((s - X @ beta) ** 2).sum() / max(n - 2, 1)
    K = np.mean(s - gam * lt)
    return K, gam, v


def effort_correction(d, sw=S):
    """Returns d with columns phi_eb, dlog_e and e_corr (minutes), plus the step 1 table and V_eta."""
    d = d.copy()
    step1 = {x: _within_fit(g) for x, g in d.groupby("x")}
    K = d["x"].map({x: v[0] for x, v in step1.items()})
    gam = d["x"].map({x: v[1] for x, v in step1.items()})
    veps = d["x"].map({x: v[2] for x, v in step1.items()})
    r = d["signal"] - K - gam * np.log(d["t_min"])
    d["_y"] = r / gam
    d["_w"] = gam ** 2 / veps
    agg = d.assign(_wy=d["_w"] * d["_y"]).groupby("worker_id").agg(S_j=("_w", "sum"), wy=("_wy", "sum"), n=("_w", "size"))
    agg["phi_tilde"] = agg["wy"] / agg["S_j"]
    j2 = agg[agg["n"] >= 2]
    if len(j2) > 1:
        m = np.average(j2["phi_tilde"], weights=j2["S_j"])
        var_w = np.average((j2["phi_tilde"] - m) ** 2, weights=j2["S_j"])
        v_eta = max(var_w - len(j2) / j2["S_j"].sum(), 0.0)
    else:
        v_eta = 0.0
    agg["phi_eb"] = v_eta * agg["S_j"] / (1 + v_eta * agg["S_j"]) * agg["phi_tilde"]
    agg["dlog_e"] = agg["phi_eb"].clip(-sw["effort_cap"], sw["effort_cap"])
    d = d.merge(agg[["phi_eb", "dlog_e"]], left_on="worker_id", right_index=True, how="left")
    d["e_corr"] = d["t_min"] * np.exp(d["dlog_e"])
    step1 = pd.DataFrame(step1, index=["K", "gamma", "V_eps"]).T
    return d.drop(columns=["_y", "_w"]), step1, v_eta


def signal_production(d):
    """OLS of signal on log corrected effort, by group: K_s, gamma_s, V_s (residual variance)."""
    rows = {}
    for x, g in d.groupby("x"):
        X = np.column_stack([np.ones(len(g)), np.log(g["e_corr"].values)])
        b, *_ = np.linalg.lstsq(X, g["signal"].values, rcond=None)
        res = g["signal"].values - X @ b
        rows[x] = dict(K_s=b[0], gamma_s=b[1], V_s=(res ** 2).sum() / max(len(g) - 2, 1), n=len(g))
    return pd.DataFrame(rows).T
