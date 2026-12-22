"""Logit demand with an outside option and an abandon rate 1 - pi.

Reduced form (Step 1.2, TEX lines 2007 to 2090): delta = K_lambda(x) + gamma_lambda(x) * s + alpha * b.
Structural (Step 3, TEX lines 2209 to 2265): delta = T(x) + beta * abar + alpha * b, abar = g(s; x).
The likelihood is summed over considered applications; a post that hires nobody adds log(1 - pi (1 - 1/D)),
with D = 1 + sum over the considered of exp(delta). Data: considered applications only, columns post_id, x, b,
z (s or abar), hired. Posts with no considered application still count when they hired nobody; pass them in
`empty_posts` (their count).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


class LogitData:
    def __init__(self, df, groups):
        self.post = pd.factorize(df["post_id"])[0]
        self.P = self.post.max() + 1
        self.g = pd.Categorical(df["x"], categories=groups).codes
        if (self.g < 0).any():
            raise ValueError("application with a group outside the list")
        self.G = len(groups)
        self.b = df["b"].values.astype(float)
        self.z = df["z"].values.astype(float)
        self.y = df["hired"].values.astype(float)
        self.post_hired = np.bincount(self.post, weights=self.y, minlength=self.P)
        if (self.post_hired > 1).any():
            raise ValueError("a post with more than one hire")


def _unpack(theta, G, slope_by_group):
    alpha = theta[0]
    inter = theta[1:1 + G]
    slope = theta[1 + G:1 + 2 * G] if slope_by_group else theta[1 + G:2 + G]
    pi = expit(theta[-1])
    return alpha, inter, slope, pi


def negloglik(theta, D, slope_by_group, empty_posts=0):
    G = D.G
    alpha, inter, slope, pi = _unpack(theta, G, slope_by_group)
    sl = slope[D.g] if slope_by_group else slope[0]
    delta = inter[D.g] + sl * D.z + alpha * D.b
    m = np.max(delta)
    ex = np.exp(delta - m)
    Dsum = np.bincount(D.post, weights=ex, minlength=D.P)  # scaled by exp(-m)
    Dtot = np.exp(-m) + Dsum                                  # = (1 + sum exp delta) * exp(-m)
    logD = np.log(Dtot) + m
    hired_post = D.post_hired > 0
    ll_hire = (D.y * delta).sum() - logD[hired_post].sum() + hired_post.sum() * np.log(pi)
    invD = np.exp(-logD[~hired_post])
    ll_none = np.log(1 - pi * (1 - invD)).sum() + empty_posts * np.log(1.0)  # empty posts: D = 1, term is log 1
    # gradient
    p = ex / Dtot[D.post]                                     # exp(delta)/D per application
    dl = D.y.copy()
    hp = hired_post[D.post]
    dl[hp] -= p[hp]
    nh = ~hp
    inv_app = np.exp(-logD[D.post[nh]])
    denom = 1 - pi * (1 - inv_app)
    dl[nh] += pi * (-inv_app * p[nh]) / denom
    grad_alpha = (dl * D.b).sum()
    grad_inter = np.bincount(D.g, weights=dl, minlength=G)
    grad_slope = np.bincount(D.g, weights=dl * D.z, minlength=G) if slope_by_group else np.array([(dl * D.z).sum()])
    dpi = hired_post.sum() / pi + (-(1 - invD) / (1 - pi * (1 - invD))).sum()
    grad_pi = dpi * pi * (1 - pi)
    grad = np.concatenate([[grad_alpha], grad_inter, grad_slope, [grad_pi]])
    return -(ll_hire + ll_none), -grad


def fit(df, groups, slope_by_group, start=None, empty_posts=0):
    D = LogitData(df, groups)
    G = len(groups)
    k = 1 + G + (G if slope_by_group else 1) + 1
    x0 = np.zeros(k) if start is None else np.asarray(start, float)
    if start is None:
        x0[0] = -0.01
    res = minimize(negloglik, x0, args=(D, slope_by_group, empty_posts), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=5000, gtol=1e-7))
    alpha, inter, slope, pi = _unpack(res.x, G, slope_by_group)
    out = dict(alpha=alpha, pi=pi, converged=bool(res.success), nll=float(res.fun),
               intercept=pd.Series(inter, index=groups))
    out["slope"] = pd.Series(slope, index=groups) if slope_by_group else float(slope[0])
    return out


def reduced_form(df_s, groups, **kw):
    """df_s: considered applications with post_id, x, b, z=signal, hired. Returns alpha, K_lambda, gamma_lambda, pi."""
    r = fit(df_s, groups, slope_by_group=True, **kw)
    return dict(alpha=r["alpha"], pi=r["pi"], K_lambda=r["intercept"], gamma_lambda=r["slope"], converged=r["converged"])


def structural(df_a, groups, **kw):
    """df_a: considered applications with z = abar (employer belief). Returns alpha, beta, T(x), pi."""
    r = fit(df_a, groups, slope_by_group=False, **kw)
    return dict(alpha=r["alpha"], pi=r["pi"], T=r["intercept"], beta=r["slope"], converged=r["converged"])
