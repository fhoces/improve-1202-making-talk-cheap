"""Simulated job posts (Step 1.3, TEX lines 2092 to 2106) and mean utilities (Step 1.4).

Bids: discrete bid bins (the end points 30 and 250 and every value held by at least max(20, 0.5 percent) of the
group), the share of each bin that deviates from its exact value, a uniform deviation between midpoints.
Joint law of the bid bin and the signal: a Student-t copula fitted by maximum likelihood per group.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln
from .config import SWITCHES as S


def bid_bins(b, sw=S):
    b = np.asarray(b, float)
    vals, counts = np.unique(b, return_counts=True)
    thr = max(sw["bid_bin_min_count"], sw["bid_bin_min_share"] * len(b))
    levels = np.unique(np.concatenate([[sw["bid_low"], sw["bid_high"]], vals[counts >= thr]]))
    idx = np.abs(b[:, None] - levels[None, :]).argmin(axis=1)
    dev = np.array([np.mean(b[idx == k] != levels[k]) if (idx == k).any() else 0.0 for k in range(len(levels))])
    return levels, idx, dev


def _t_copula_nll(par, x1, x2):
    rho, nu = np.tanh(par[0]), 2.0 + np.exp(par[1])
    q = (x1 ** 2 - 2 * rho * x1 * x2 + x2 ** 2) / (1 - rho ** 2)
    log_t2 = gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log(1 - rho ** 2) \
        - (nu + 2) / 2 * np.log1p(q / nu)
    log_t1 = stats.t.logpdf(x1, nu) + stats.t.logpdf(x2, nu)
    return -(log_t2 - log_t1).sum()


def fit_t_copula(u1, u2):
    """MLE of (rho, nu) on pseudo-observations. The quantiles are recomputed at each nu."""
    def nll(par):
        nu = 2.0 + np.exp(par[1])
        return _t_copula_nll(par, stats.t.ppf(u1, nu), stats.t.ppf(u2, nu))
    res = minimize(nll, x0=[0.0, np.log(8.0)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000))
    return float(np.tanh(res.x[0])), float(2.0 + np.exp(res.x[1]))


class GroupBidSignalModel:
    def __init__(self, b, s, sw=S):
        self.levels, idx, self.dev = bid_bins(b, sw)
        self.idx_values = idx
        self.s_sorted = np.sort(np.asarray(s, float))
        n = len(idx)
        u1 = stats.rankdata(idx) / (n + 1)
        u2 = stats.rankdata(s) / (n + 1)
        self.rho, self.nu = fit_t_copula(u1, u2) if n >= 10 else (0.0, 30.0)
        self.idx_cdf = np.cumsum(np.bincount(idx, minlength=len(self.levels))) / n
        self.sw = sw

    def draw(self, n, rng):
        cov = np.array([[1, self.rho], [self.rho, 1]])
        z = rng.multivariate_normal([0, 0], cov, size=n)
        w = rng.chisquare(self.nu, size=n) / self.nu
        t = z / np.sqrt(w)[:, None]
        u = stats.t.cdf(t, self.nu)
        k = np.searchsorted(self.idx_cdf, u[:, 0], side="left").clip(0, len(self.levels) - 1)
        s = np.quantile(self.s_sorted, u[:, 1], method="inverted_cdf")
        b = self.levels[k].copy()
        devs = rng.random(n) < self.dev[k]
        lo = np.where(k > 0, (self.levels[k] + self.levels[np.maximum(k - 1, 0)]) / 2, self.sw["bid_low"])
        hi = np.where(k < len(self.levels) - 1, (self.levels[k] + self.levels[np.minimum(k + 1, len(self.levels) - 1)]) / 2,
                      self.sw["bid_high"])
        b[devs] = rng.uniform(lo[devs], hi[devs])
        return b, s


def bootstrap_posts(apps, M, rng):
    """apps: estimation applications with post_id, x, considered. Returns the simulated slots (m, x, q)."""
    posts = apps["post_id"].unique()
    pick = rng.choice(posts, size=M, replace=True)
    by_post = {p: g[["x", "considered"]].values for p, g in apps.groupby("post_id")}
    rows = [(m, xx, q) for m, p in enumerate(pick) for xx, q in by_post[p]]
    return pd.DataFrame(rows, columns=["m", "x", "q"])


def simulate_market(apps, models, M, rng):
    """Simulated slots with bids and signals drawn from each group's model."""
    sim = bootstrap_posts(apps, M, rng)
    sim["b"], sim["s"] = np.nan, np.nan
    for x, idx in sim.groupby("x").groups.items():
        b, s = models[x].draw(len(idx), rng)
        sim.loc[idx, "b"], sim.loc[idx, "s"] = b, s
    return sim
