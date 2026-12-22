"""Counterfactuals (Section 8, TEX lines 940 to 1043): status quo (SQ), no signaling (NS), full information (FI).

Slots: bootstrapped posts with each applicant's group x and consideration status q. Each slot gets a worker type
(c, a, b, e) drawn from the estimated pool of its group (workers with a valid effort and finite c and a). The same
slots and types serve all three equilibria.
SQ: bids and efforts as drawn, signals from the signal production function, beliefs g(s; x).
NS: beliefs are the group mean E[a | x]; bids solve the workers' problem given the other workers' bids.
FI: employers see a; bids solve the workers' problem with the worker's own a in the index.
The paper prints no solver. Ours: P_x(u) = pi * mean over x-slots of q e^u / (1 + e^u + Delta_-j) on a fine grid of
the index u; best response by grid search over bids, refined by the first-order condition; damped iteration until
the P_x curves stop moving.
"""
import numpy as np
import pandas as pd
from .config import SWITCHES as S


def draw_slots(apps, pool, M, rng):
    posts = apps["post_id"].unique()
    pick = rng.choice(posts, size=M, replace=True)
    by_post = {p: g[["x", "considered"]].values for p, g in apps.groupby("post_id")}
    rows = [(m, xx, q) for m, p in enumerate(pick) for xx, q in by_post[p]]
    sl = pd.DataFrame(rows, columns=["m", "x", "q"])
    sl = sl[sl["x"].isin(pool["x"].unique())].reset_index(drop=True)
    sl["pool_row"] = -1
    for x, idx in sl.groupby("x").groups.items():
        cand = pool.index[pool["x"] == x].values
        sl.loc[idx, "pool_row"] = rng.choice(cand, size=len(idx), replace=True)
    for c in ["c", "a", "b", "e"]:
        sl[c] = pool.loc[sl["pool_row"], c].values
    return sl


def hire_probs(sl, delta, pi):
    om = np.exp(delta) * sl["q"].values
    tot = pd.Series(om).groupby(sl["m"].values).transform("sum").values
    return pi * om / (1 + tot)


class IndexCurve:
    """P_x(u) and dP_x/du on a grid of u, for one group's slots."""
    def __init__(self, q, dm, pi, ugrid):
        e = np.exp(ugrid)[:, None]
        den = 1 + e + dm[None, :]
        self.u = ugrid
        self.P = pi * (q * e / den).mean(1)
        self.dP = pi * (q * e * (1 + dm) / den ** 2).mean(1)

    def __call__(self, u):
        return np.interp(u, self.u, self.P), np.interp(u, self.u, self.dP)


def solve_bids(sl, est, fixed_index, sw=S, b0=None):
    """fixed_index: per-slot part of utility that is not the bid (T(x) + beta * belief). Returns bids and info."""
    alpha, pi = est["alpha"], est["pi"]
    lo, hi = (sw["bid_low"], sw["bid_high"]) if sw["cf_clip_bids"] else (0.0, 1000.0)
    grid_b = np.arange(lo, hi + 1e-9, sw["cf_bid_step"])
    ugrid = np.linspace(fixed_index.min() + alpha * hi - 1, fixed_index.max() + alpha * lo + 1, 4000)
    b = sl["b"].values.astype(float).copy() if b0 is None else np.asarray(b0, float).copy()
    c, q, m, x = sl["c"].values, sl["q"].values.astype(float), sl["m"].values, sl["x"].values
    groups = pd.unique(x)
    prev, it = None, 0
    for it in range(1, sw["cf_max_iter"] + 1):
        om = np.exp(fixed_index + alpha * b) * q
        tot = pd.Series(om).groupby(m).transform("sum").values
        dm = tot - om
        curves = {g: IndexCurve(q[x == g], dm[x == g], pi, ugrid) for g in groups}
        stack = np.concatenate([curves[g].P for g in groups])
        stable = prev is not None and np.max(np.abs(stack - prev)) < sw["cf_tol_curve"]
        prev = stack
        new = np.empty_like(b)
        for g in groups:
            idx = np.where(x == g)[0]
            new[idx] = best_response(curves[g], fixed_index[idx], c[idx], alpha, grid_b, sw["cf_refine"])
        if stable or np.max(np.abs(new - b)) < sw["cf_tol_bid"]:
            b = new  # the curves no longer move: every bid is a best response to them
            break
        b = (1 - sw["cf_damping"]) * b + sw["cf_damping"] * new
    return b, dict(iterations=it, converged=it < sw["cf_max_iter"])


def best_response(curve, f, c, alpha, grid_b, refine=True, chunk=4000):
    """Grid argmax of P(f + alpha b) (b - c), refined by a parabola through the optimum and its neighbours."""
    out = np.empty(len(f))
    h = grid_b[1] - grid_b[0]
    for lo in range(0, len(f), chunk):
        sl_ = slice(lo, lo + chunk)
        U = f[sl_, None] + alpha * grid_b[None, :]
        P = np.interp(U.ravel(), curve.u, curve.P).reshape(U.shape)
        obj = P * (grid_b[None, :] - c[sl_, None])
        k = obj.argmax(1)
        best = grid_b[k].copy()
        if refine:
            inner = (k > 0) & (k < len(grid_b) - 1)
            r = np.arange(len(k))[inner]
            y0, y1, y2 = obj[r, k[inner] - 1], obj[r, k[inner]], obj[r, k[inner] + 1]
            den = y0 - 2 * y1 + y2
            step = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1.0), 0.0)
            best[inner] = best[inner] + h * np.clip(step, -0.5, 0.5)
        out[sl_] = best
    return out


def quintile(v, ref):
    cuts = np.quantile(ref, [0.2, 0.4, 0.6, 0.8])
    return np.searchsorted(cuts, v, side="right") + 1


def summarise(sl, p, a_ref, c_ref, name):
    aq = quintile(sl["a"].values, a_ref)
    cq = quintile(sl["c"].values, c_ref)
    M = sl["m"].nunique()
    hires = p.sum()
    share = pd.Series(p).groupby(aq).sum() / hires
    rate = pd.DataFrame(dict(aq=aq, cq=cq, p=p)).groupby(["aq", "cq"])["p"].mean()
    head = dict(equilibrium=name, hiring_rate=hires / M, mean_winning_bid=(p * sl["b_eq"].values).sum() / hires)
    return head, share.rename(name), rate.rename(name)


def run(apps, pool, est, beliefs, sp, sw=S, rng=None, M=None, which=("SQ", "NS", "FI")):
    """est: structural estimates (alpha, beta, T, pi); beliefs: {x: g}; sp: signal production table."""
    rng = np.random.default_rng(sw["seed"]) if rng is None else rng
    M = sw["n_sim_posts"] if M is None else M
    sl = draw_slots(apps, pool, M, rng)
    T = est["T"].reindex(sl["x"]).values
    a_ref = pool["a"].values if sw["quintile_population"] == "pool" else sl["a"].values
    c_ref = pool["c"].values if sw["quintile_population"] == "pool" else sl["c"].values
    out_head, out_share, out_rate, info = [], [], [], {}
    for name in which:
        if name == "SQ":
            eps = rng.normal(0, np.sqrt(sp["V_s"].reindex(sl["x"]).values))
            s = sp["K_s"].reindex(sl["x"]).values + sp["gamma_s"].reindex(sl["x"]).values * np.log(sl["e"].values) + eps
            belief = np.empty(len(sl))
            for x, idx in sl.groupby("x").groups.items():
                belief[idx] = beliefs[x](s[idx])
            sl["b_eq"] = sl["b"].values
        else:
            if name == "NS":
                mu = pool.groupby("x")["a"].mean()
                belief = mu.reindex(sl["x"]).values
            else:
                belief = sl["a"].values
            fixed = T + est["beta"] * belief
            b, info[name] = solve_bids(sl, est, fixed, sw)
            sl["b_eq"] = b
        delta = T + est["beta"] * belief + est["alpha"] * sl["b_eq"].values
        p = hire_probs(sl, delta, est["pi"])
        h, sh, r = summarise(sl, p, a_ref, c_ref, name)
        out_head.append(h); out_share.append(sh); out_rate.append(r)
        sl["p_" + name], sl["b_" + name] = p, sl["b_eq"].values
    head = pd.DataFrame(out_head).set_index("equilibrium")
    head["conditional_hiring_rate"] = head["hiring_rate"] / est["pi"]
    share = pd.concat(out_share, axis=1)
    rate = pd.concat(out_rate, axis=1)
    if "SQ" in which and "NS" in which:
        share["pct_change_NS_vs_SQ"] = 100 * (share["NS"] / share["SQ"] - 1)
        rate["pct_change_NS_vs_SQ"] = 100 * (rate["NS"] / rate["SQ"] - 1)
    return dict(head=head, share=share, rate=rate, slots=sl, info=info)
