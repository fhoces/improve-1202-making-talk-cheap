"""Employer beliefs g(s; x) = E[a | s; x] (Step 2, TEX lines 2196 to 2207): 50 equally populated signal bins, an
isotonic regression of mean ability on mean signal, a PCHIP through it, flat beyond the end bins."""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression
from .config import SWITCHES as S


class Belief:
    def __init__(self, s, a, nbins=S["belief_bins"]):
        o = np.argsort(s, kind="stable")
        s, a = np.asarray(s, float)[o], np.asarray(a, float)[o]
        chunks = np.array_split(np.arange(len(s)), min(nbins, len(s)))
        b = pd.DataFrame(dict(s=np.round([s[c].mean() for c in chunks], 9), a=[a[c].mean() for c in chunks],
                              n=[len(c) for c in chunks]))
        # signals sit on a lattice: bins with the same mean signal are merged, weighted by their counts
        b["an"] = b["a"] * b["n"]
        b = b.groupby("s", as_index=False).agg(an=("an", "sum"), n=("n", "sum"))
        b["a"] = b["an"] / b["n"]
        iso = IsotonicRegression(increasing=True).fit_transform(b["s"], b["a"], sample_weight=b["n"])
        df = pd.DataFrame(dict(s=b["s"], a=iso))
        self.lo, self.hi = df["s"].iloc[0], df["s"].iloc[-1]
        self.const = df["a"].iloc[0] if len(df) == 1 else None
        self.f = None if len(df) == 1 else PchipInterpolator(df["s"].values, df["a"].values, extrapolate=False)

    def __call__(self, s):
        s = np.clip(np.asarray(s, float), self.lo, self.hi)
        return np.full_like(s, self.const) if self.f is None else self.f(s)


def fit_beliefs(d, sw=S):
    """d: x, signal, a_hat. Returns {x: Belief}."""
    return {x: Belief(g["signal"].values, g["a_hat"].values, sw["belief_bins"]) for x, g in d.dropna(subset=["a_hat"]).groupby("x")}


def apply_beliefs(beliefs, x, s):
    out = np.full(len(s), np.nan)
    x = np.asarray(x)
    for k, f in beliefs.items():
        m = x == k
        if m.any():
            out[m] = f(np.asarray(s)[m])
    return out
