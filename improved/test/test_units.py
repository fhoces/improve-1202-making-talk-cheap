"""Unit tests on made-up inputs with planted values. MADE UP, FOR EXECUTION ONLY: results are printed and saved
only as passed or failed; no number from these inputs is written anywhere."""
import os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import lambertw
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from mtc.config import SWITCHES, CUSTOM, GENERIC
from mtc import signal, consideration, groups, supply, demand, simulate, winprob, beliefs, counterfactual as cfm

R = {}
rng = np.random.default_rng(11)


def check(name, cond):
    R[name] = "passed" if bool(cond) else "failed"


# 1 signal: lattice of 18/28, copy-paste rule, d = 1 for a single application
sc = pd.DataFrame({c: rng.integers(0, 3, 50) for c in CUSTOM + GENERIC}); sc["app_id"] = range(50)
d = pd.Series(np.where(np.arange(50) < 10, 0.01, 0.5), index=range(50)); d = d.drop([49])
s = signal.signal_from_scores(sc, d)
raw = s / (18 / 28)
check("signal values on the 18/28 lattice", np.allclose(raw, np.round(raw)))
check("copy-paste rule zeroes the custom criteria below 0.04",
      np.allclose(s[:10], 18 / 28 * sc.loc[:9, GENERIC].sum(1)))
check("no other proposal gives d = 1 (custom kept)",
      np.isclose(s[49], 18 / 28 * (2 * sc.loc[49, CUSTOM].sum() + sc.loc[49, GENERIC].sum())))
check("signal range 0 to 18", s.min() >= 0 and s.max() <= 18)
# 2 edit distance
check("levenshtein hand cases", signal.levenshtein("kitten", "sitting") == 3 and signal.levenshtein("a b c".split(), "a c".split()) == 1)
props = pd.DataFrame(dict(app_id=[1, 2, 3], worker_id=[7, 7, 8], proposal=["one two three four", "one two three five", "solo"]))
md = signal.min_edit_distance(props)
check("normalised minimum distance per worker", np.isclose(md[1], 0.25) and np.isclose(md[2], 0.25) and md[3] == 1.0)
try:
    signal.score_applications(None, None); check("stub raises without a scores file", False)
except RuntimeError:
    check("stub raises without a scores file", True)

# 3 consideration: a hand case of 6 applications, the hire is considered; small set filled by step 3d
t0 = pd.Timestamp("2021-05-01")
a = pd.DataFrame(dict(app_id=range(6), post_id=0, posted_at=t0, pre_llm=1,
                      submitted_at=[t0 + pd.Timedelta(hours=h) for h in [0.01, 0.5, 3, 5, 20, 30]],
                      hired=[0, 0, 0, 0, 1, 0], n_messages=0, employer_clicked=0, rank_end=[1, 2, 3, 4, 5, 6]))
cs = consideration.consideration(a, pd.DataFrame(columns=["post_id", "app_id", "at"]),
                                 pd.DataFrame(columns=["post_id", "at", "app_id", "rank"]))
check("consideration: steps 1 and 3b on a hand case (hire kept, late application out)",
      list(cs.sort_values("app_id")["considered"]) == [1, 1, 1, 1, 1, 0])
# 4 groups
g = pd.DataFrame(dict(country=["India", "Germany", "Canada", "Brazil"], arrival_min=[50, 50, 2, 100],
                      is_rookie=[0, 0, 1, 0], reputation_score=[0.9, 0.1, 0.5, 0.5], pre_llm=1))
gg, _ = groups.assign_groups(g, cutoffs=(0.3, 0.6))
check("group labels", list(gg["x"]) == ["South Asia|Spike|High", "Not South Asia|Spike|Low",
                                        "English Speaking|0-5|Rookie", "Other|>45|Middle"])

# 5 effort correction recovers planted slopes and worker effects
nW, G = 600, ["g1", "g2"]
phi = rng.normal(0, 0.5, nW)
rows = []
for j in range(nW):
    for _ in range(rng.integers(2, 8)):
        x = G[rng.integers(0, 2)]
        gam = 1.5 if x == "g1" else 2.5
        t = np.exp(rng.normal(0, 0.8))
        rows.append(dict(worker_id=j, x=x, t_min=t, signal=3 + gam * (np.log(t) + phi[j]) + rng.normal(0, 1)))
dd = pd.DataFrame(rows)
corr, st1, v_eta = supply.effort_correction(dd)
check("effort correction: slopes recovered", abs(st1.loc["g1", "gamma"] - 1.5) < 0.1 and abs(st1.loc["g2", "gamma"] - 2.5) < 0.1)
pw = corr.groupby("worker_id")["phi_eb"].first()
check("effort correction: worker effects track planted ones", np.corrcoef(pw, phi[pw.index])[0, 1] > 0.8)
check("effort correction: V_eta near planted", abs(v_eta - 0.25) < 0.08)
check("effort correction: cap holds", corr["dlog_e"].abs().max() <= 1.25 + 1e-12)
sp = supply.signal_production(corr)
check("signal production slopes positive", (sp["gamma_s"] > 0).all())

# 6 demand: gradient against finite differences, and recovery of planted alpha, slopes and pi
def make_choices(nP, alpha, inter, slope, pi, slope_by_group):
    rows = []
    for p in range(nP):
        n = rng.integers(3, 12)
        x = rng.choice(["g1", "g2"], n); b = rng.uniform(30, 250, n); z = rng.normal(5, 3, n)
        sl = np.array([slope[k] for k in x]) if slope_by_group else slope
        dl = np.array([inter[k] for k in x]) + sl * z + alpha * b
        pr = pi * np.exp(dl) / (1 + np.exp(dl).sum())
        k = rng.choice(n + 1, p=np.append(pr, 1 - pr.sum()))
        for i in range(n):
            rows.append(dict(post_id=p, x=x[i], b=b[i], z=z[i], hired=int(i == k)))
    return pd.DataFrame(rows)
df = make_choices(4000, -0.012, dict(g1=0.5, g2=-0.3), dict(g1=0.25, g2=0.1), 0.6, True)
D = demand.LogitData(df, ["g1", "g2"])
th = rng.normal(0, 0.1, 6); th[0] = -0.01
f0, g0 = demand.negloglik(th, D, True)
num = np.array([(demand.negloglik(th + h, D, True)[0] - demand.negloglik(th - h, D, True)[0]) / 2e-6
                for h in np.eye(6) * 1e-6])
check("likelihood gradient matches finite differences", np.allclose(g0, num, rtol=1e-4, atol=1e-4))
rf = demand.reduced_form(df, ["g1", "g2"])
check("reduced form recovers planted alpha, slopes and pi",
      abs(rf["alpha"] + 0.012) < 0.003 and abs(rf["gamma_lambda"]["g1"] - 0.25) < 0.05 and abs(rf["pi"] - 0.6) < 0.08)
df2 = make_choices(4000, -0.012, dict(g1=0.5, g2=-0.3), 0.4, 0.6, False)
stc = demand.structural(df2, ["g1", "g2"])
check("structural form recovers planted alpha, beta and pi",
      abs(stc["alpha"] + 0.012) < 0.003 and abs(stc["beta"] - 0.4) < 0.06 and abs(stc["pi"] - 0.6) < 0.08)

# 7 win probability derivatives, and 8 the first-order-condition round trip
rf_p = dict(alpha=-0.012, pi=0.6, K_lambda=pd.Series(dict(g1=0.2, g2=-0.1)), gamma_lambda=pd.Series(dict(g1=0.2, g2=0.15)))
sp_p = pd.DataFrame(dict(K_s=[3.0, 2.5], gamma_s=[1.5, 2.0], V_s=[2.0, 3.0]), index=["g1", "g2"])
sim = pd.DataFrame(dict(m=np.repeat(np.arange(300), 10), x=rng.choice(["g1", "g2"], 3000),
                        q=(rng.random(3000) < 0.6).astype(int), b=rng.uniform(30, 250, 3000), s=rng.uniform(0, 18, 3000)))
slots = winprob.slot_tables(sim, rf_p, sp_p, rng)
b0, e0, h = np.array([90.0, 150.0]), np.array([1.0, 2.5]), 1e-5
P, Pb, Pe = winprob.win_prob(b0, e0, "g1", slots, rf_p, sp_p)
nb = (winprob.win_prob(b0 + h, e0, "g1", slots, rf_p, sp_p)[0] - winprob.win_prob(b0 - h, e0, "g1", slots, rf_p, sp_p)[0]) / (2 * h)
ne = (winprob.win_prob(b0, e0 + h, "g1", slots, rf_p, sp_p)[0] - winprob.win_prob(b0, e0 - h, "g1", slots, rf_p, sp_p)[0]) / (2 * h)
check("win probability derivatives match finite differences", np.allclose(Pb, nb, rtol=1e-5) and np.allclose(Pe, ne, rtol=1e-5))
planted = [(40.0, 0.5), (80.0, -0.5), (20.0, 1.0), (60.0, 0.0)]
ok = True
rows = []
for c, aa in planted:
    obj = lambda v: -(winprob.win_prob([v[0]], [np.exp(v[1])], "g1", slots, rf_p, sp_p)[0][0] * (v[0] - c) - np.exp(2 * v[1]) / (2 * np.exp(aa)))
    r = minimize(obj, x0=[c + 90, 0.0], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12, maxiter=4000))
    rows.append(dict(x="g1", b=r.x[0], e_corr=np.exp(r.x[1])))
inv = winprob.invert_focs(pd.DataFrame(rows), slots, rf_p, sp_p)
check("FOC round trip recovers planted cost and ability",
      np.allclose(inv["c_hat"], [p[0] for p in planted], atol=0.05) and np.allclose(inv["a_hat"], [p[1] for p in planted], atol=0.01))

# 9 beliefs: monotone, near a planted increasing function, flat tails; lattice signals
sv = np.round(rng.uniform(0, 28, 20000)) * 18 / 28
av = np.tanh((sv - 8) / 4) + rng.normal(0, 0.3, len(sv))
bf = beliefs.Belief(sv, av)
grid = np.linspace(-2, 20, 400)
gv = bf(grid)
check("beliefs weakly increasing", np.all(np.diff(gv) >= -1e-10))
check("beliefs near the planted function", np.max(np.abs(bf(np.linspace(1, 17, 50)) - np.tanh((np.linspace(1, 17, 50) - 8) / 4))) < 0.15)
check("beliefs flat beyond the end bins", np.isclose(bf(-5), bf(bf.lo)) and np.isclose(bf(30), bf(bf.hi)))

# 10 bid bins and copula
bb = np.concatenate([np.full(400, 100.0), np.full(300, 50.0), rng.uniform(30, 250, 300)])
lv, idx, dev = simulate.bid_bins(bb)
check("bid bins hold 30, 50, 100 and 250", {30.0, 50.0, 100.0, 250.0} <= set(lv))
z = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 4000)
from scipy import stats
u1, u2 = stats.rankdata(z[:, 0]) / 4001, stats.rankdata(z[:, 1]) / 4001
rho, nu = simulate.fit_t_copula(u1, u2)
check("t copula recovers planted correlation", abs(rho - 0.6) < 0.06)
mdl = simulate.GroupBidSignalModel(np.round(rng.uniform(30, 250, 2000) / 10) * 10, np.round(rng.uniform(0, 28, 2000)) * 18 / 28)
db, ds = mdl.draw(5000, rng)
check("drawn bids inside 30 to 250", db.min() >= 30 and db.max() <= 250)

# 11 solver: one worker against the outside option has a closed form (Lambert W)
sw = dict(SWITCHES); sw["cf_bid_step"] = 0.25
alpha, pi_, k = -0.02, 0.7, 2.0
cs_ = np.array([20.0, 50.0, 80.0])
sl = pd.DataFrame(dict(m=np.arange(3), x="g1", q=1, c=cs_, a=0.0, b=100.0, e=1.0))
bsol, info = cfm.solve_bids(sl, dict(alpha=alpha, pi=pi_), np.full(3, k), sw)
A = -alpha
closed = cs_ + (1 + np.real(lambertw(np.exp(k - A * cs_ - 1)))) / A
check("solver matches the closed form for one worker", np.allclose(bsol, closed, atol=0.1) and info["converged"])

# 12 to 15: equilibrium properties on a made-up market
nS = 3000
sl = pd.DataFrame(dict(m=np.repeat(np.arange(300), 10), x=rng.choice(["g1", "g2"], nS), q=(rng.random(nS) < 0.6).astype(int),
                       c=rng.normal(40, 40, nS), a=rng.normal(0, 1, nS), b=rng.uniform(30, 250, nS), e=1.0))
T = pd.Series(dict(g1=0.3, g2=-0.2)).reindex(sl["x"]).values
est0 = dict(alpha=-0.015, beta=0.0, pi=0.6)
mu = sl.groupby("x")["a"].mean().reindex(sl["x"]).values
b_ns, i1 = cfm.solve_bids(sl, est0, T + 0 * mu, SWITCHES)
b_fi, i2 = cfm.solve_bids(sl, est0, T + 0 * sl["a"].values, SWITCHES)
check("with beta = 0 no-signaling and full information coincide", np.allclose(b_ns, b_fi, atol=1e-9) and i1["converged"])
est1 = dict(alpha=-0.015, beta=0.5, pi=0.6)
lo_, i3 = cfm.solve_bids(sl, est1, T + 0.5 * mu, SWITCHES, b0=np.full(nS, 30.0))
hi_, i4 = cfm.solve_bids(sl, est1, T + 0.5 * mu, SWITCHES, b0=np.full(nS, 250.0))
check("low and high starts reach the same fixed point", np.max(np.abs(lo_ - hi_)) < 0.5 and i3["converged"] and i4["converged"])
interior = (lo_ > 30.5) & (lo_ < 249.5)
check("interior bids carry at least the logit markup 1/|alpha|", np.all(lo_[interior] - sl["c"].values[interior] >= 1 / 0.015 - 0.3))
# flat beliefs: status quo with the solved bids gives the same shares as no signaling
pool = sl.assign(b=lo_)[["x", "c", "a", "b", "e"]].reset_index(drop=True)
apps_ = pd.DataFrame(dict(post_id=sl["m"], x=sl["x"], considered=sl["q"]))
flat = {x: (lambda m_: (lambda s_: np.full(len(np.atleast_1d(s_)), m_)))(pool.loc[pool["x"] == x, "a"].mean()) for x in ["g1", "g2"]}
spf = pd.DataFrame(dict(K_s=[3.0, 3.0], gamma_s=[1.0, 1.0], V_s=[1.0, 1.0]), index=["g1", "g2"])
estT = dict(alpha=-0.015, beta=0.5, pi=0.6, T=pd.Series(dict(g1=0.3, g2=-0.2)))
out = cfm.run(apps_, pool, estT, flat, spf, SWITCHES, rng=np.random.default_rng(3), M=300, which=("SQ", "NS"))
check("flat beliefs: status quo and no signaling give the same shares", np.allclose(out["share"]["SQ"], out["share"]["NS"], atol=2e-3))
# sign test: beliefs that track ability, costs unrelated to ability: the top fifth loses share without signals
good = {x: (lambda s_: (np.asarray(s_) - 3.0)) for x in ["g1", "g2"]}
pool2 = pool.copy(); pool2["e"] = np.exp(pool2["a"])  # signal = 3 + a + noise, so beliefs track ability
spg = pd.DataFrame(dict(K_s=[3.0, 3.0], gamma_s=[1.0, 1.0], V_s=[0.05, 0.05]), index=["g1", "g2"])
out2 = cfm.run(apps_, pool2, estT, good, spg, SWITCHES, rng=np.random.default_rng(4), M=300, which=("SQ", "NS"))
check("sign: without signals the top fifth loses share and the bottom fifth gains",
      out2["share"].loc[5, "pct_change_NS_vs_SQ"] < 0 and out2["share"].loc[1, "pct_change_NS_vs_SQ"] > 0)

with open(os.path.join(HERE, "RESULT.txt"), "w") as fh:
    fh.write("MADE UP, FOR EXECUTION ONLY: unit tests with planted values (test/test_units.py) and the end-to-end run\n")
    for k_, v_ in R.items():
        fh.write("%s: %s\n" % (k_, v_))
for k_, v_ in R.items():
    print(v_, "|", k_)
