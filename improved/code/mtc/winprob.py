"""Simulated win probability and its derivatives (Step 1.5, TEX lines 2120 to 2164) and the inversion of the
workers' first-order conditions (Step 1.6, TEX lines 2166 to 2194).

A hypothetical worker of group x replaces, one at a time, each simulated worker of group x: she takes that slot's
consideration status q and that slot's signal noise eps, while the other considered workers of the post keep their
simulated utilities. P*(b, e; x) = pi * mean over x-slots of q * w / (1 + w + Delta_-j), where
w = exp(K_l(x) + g_l(x) * (K_s(x) + g_s(x) * log e + eps) + alpha * b).
"""
import numpy as np
import pandas as pd


def slot_tables(sim, rf, sp, rng, n_noise=1):
    """For each group x: arrays q, Delta_-j and eps for its slots."""
    d = rf["K_lambda"].reindex(sim["x"]).values + rf["gamma_lambda"].reindex(sim["x"]).values * sim["s"].values \
        + rf["alpha"] * sim["b"].values
    om = np.exp(d) * sim["q"].values
    tot = pd.Series(om).groupby(sim["m"].values).transform("sum").values
    delta_minus = tot - om
    out = {}
    for x, idx in sim.groupby("x").groups.items():
        idx = np.asarray(idx)
        sd = np.sqrt(sp.loc[x, "V_s"])
        q = np.repeat(sim["q"].values[idx], n_noise)
        dm = np.repeat(delta_minus[idx], n_noise)
        eps = rng.normal(0, sd, size=len(q))
        out[x] = dict(q=q.astype(float), dm=dm, eps=eps)
    return out


def win_prob(b, e, x, slots, rf, sp, chunk=2000):
    """P*, dP*/db and dP*/de at arrays (b, e) for workers of group x."""
    b, e = np.atleast_1d(np.asarray(b, float)), np.atleast_1d(np.asarray(e, float))
    st = slots[x]
    Kl, gl, a = rf["K_lambda"][x], rf["gamma_lambda"][x], rf["alpha"]
    Ks, gs = sp.loc[x, "K_s"], sp.loc[x, "gamma_s"]
    P, Pb, Pe = np.empty(len(b)), np.empty(len(b)), np.empty(len(b))
    N = len(st["q"])
    for lo in range(0, len(b), chunk):
        sl = slice(lo, lo + chunk)
        base = Kl + gl * (Ks + gs * np.log(e[sl]))[:, None] + gl * st["eps"][None, :] + a * b[sl][:, None]
        w = np.exp(base)
        den = 1 + w + st["dm"][None, :]
        p = st["q"] * w / den
        dpdw = st["q"] * (1 + st["dm"]) / den ** 2 * w
        P[sl] = p.sum(1) / N
        Pb[sl] = a * dpdw.sum(1) / N
        Pe[sl] = (gl * gs / e[sl]) * dpdw.sum(1) / N
    pi = rf["pi"]
    return pi * P, pi * Pb, pi * Pe


def invert_focs(d, slots, rf, sp):
    """d: workers with valid effort (x, b, e_corr). Adds c_hat and a_hat (Step 1.6)."""
    d = d.copy()
    d["P"], d["Pb"], d["Pe"] = np.nan, np.nan, np.nan
    for x, idx in d.groupby("x").groups.items():
        P, Pb, Pe = win_prob(d.loc[idx, "b"].values, d.loc[idx, "e_corr"].values, x, slots, rf, sp)
        d.loc[idx, "P"], d.loc[idx, "Pb"], d.loc[idx, "Pe"] = P, Pb, Pe
    d["c_hat"] = d["b"] + d["P"] / d["Pb"]
    arg = -d["e_corr"] * d["Pb"] / (d["Pe"] * d["P"])
    d["a_hat"] = np.log(arg.where(arg > 0))
    return d
