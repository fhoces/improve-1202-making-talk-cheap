"""Run the chain from raw platform files to the counterfactual shares of hires by ability fifth.

usage: python3 run_all.py DATA_DIR OUT_DIR [--posts N]
DATA_DIR holds posts.csv, applications.csv, interactions.csv, rank_snapshots.csv, scores.csv and, optionally,
other_proposals.csv (proposals of the same workers that applications.csv lacks, for the copy-paste distance).
Layouts are in mtc/sample.py, mtc/consideration.py and mtc/signal.py. No data of the authors is public.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtc.config import SWITCHES
from mtc import sample, signal, consideration, groups, supply, demand, simulate, winprob, beliefs, counterfactual


def main(data, out, n_posts=None, sw=SWITCHES, log=print):
    os.makedirs(out, exist_ok=True)
    def rd(f):
        path = os.path.join(data, f)
        with open(path) as fh:
            made_up = fh.readline().startswith("MADE UP")
        return pd.read_csv(path, skiprows=1 if made_up else 0)
    posts = sample.filter_posts(rd("posts.csv"), sw)
    raw_apps = rd("applications.csv")
    apps = sample.add_effort_and_arrival(raw_apps, posts, sw)
    apps = apps[apps["pre_llm"] == 1].copy()  # the model is estimated on the pre-LLM market
    log("posts kept: %d, pre-LLM applications: %d" % (posts["pre_llm"].sum(), len(apps)))
    # signal
    # the distance uses every proposal of the same workers that is observed, beyond the sample too (TEX line 344)
    has_other = os.path.exists(os.path.join(data, "other_proposals.csv"))
    props = signal.proposals_seen(raw_apps, rd("other_proposals.csv") if has_other else None)
    props = props[props["worker_id"].isin(apps["worker_id"])]
    d_edit = signal.min_edit_distance(props, sw)
    scores = signal.score_applications(os.path.join(data, "scores.csv"), sw=sw)
    s = signal.signal_from_scores(scores[scores["app_id"].isin(apps["app_id"])], d_edit, sw)
    unscored = ~apps["app_id"].isin(s.index)
    if unscored.any():
        log("applications without criterion scores: %d, hires among them: %d (dropped)"
            % (unscored.sum(), apps.loc[unscored, "hired"].sum()))
    apps = apps.merge(s, left_on="app_id", right_index=True, how="inner")
    # consideration sets
    inter = rd("interactions.csv"); inter["at"] = pd.to_datetime(inter["at"])
    snaps = rd("rank_snapshots.csv"); snaps["at"] = pd.to_datetime(snaps["at"])
    n_before = apps["post_id"].nunique()
    apps = consideration.consideration(apps, inter, snaps)
    if apps["post_id"].nunique() < n_before:
        log("posts dropped by step 5 of the consideration algorithm: %d" % (n_before - apps["post_id"].nunique()))
    bad = int(((apps["hired"] == 1) & (apps["considered"] == 0)).sum())
    if bad:
        log("hired but not considered after the trims: %d (set to considered)" % bad)
        apps.loc[apps["hired"] == 1, "considered"] = 1
    # groups
    apps, cuts = groups.assign_groups(apps, sw["reputation_cutoffs"])
    G = sorted(apps["x"].unique())
    # supply: effort correction and signal production
    val = apps[apps["valid_effort"]].copy()
    val, step1, v_eta = supply.effort_correction(val, sw)
    sp = supply.signal_production(val)
    # reduced-form demand
    con = apps[apps["considered"] == 1].rename(columns={"bid": "b"})
    rf = demand.reduced_form(con.assign(z=con["signal"])[["post_id", "x", "b", "z", "hired"]], G)
    # simulated win probabilities and the inversion
    rng = np.random.default_rng(sw["seed"])
    models = {x: simulate.GroupBidSignalModel(g["bid"].values, g["signal"].values, sw) for x, g in apps.groupby("x")}
    M = sw["n_sim_posts"] if n_posts is None else n_posts
    sim = simulate.simulate_market(apps, models, M, rng)
    slots = winprob.slot_tables(sim, rf, sp, rng)
    val = val.rename(columns={"bid": "b"})
    val = winprob.invert_focs(val, slots, rf, sp)
    n_bad = int((~np.isfinite(val["c_hat"]) | ~np.isfinite(val["a_hat"])).sum())
    log("workers with no finite cost or ability after the inversion: %d (dropped)" % n_bad)
    val = val[np.isfinite(val["c_hat"]) & np.isfinite(val["a_hat"])]
    # employer beliefs and structural demand
    bel = beliefs.fit_beliefs(val, sw)
    lost = ~apps["x"].isin(bel.keys())
    if lost.any():
        log("groups with no estimated ability: %d, applications in them: %d, hires: %d (left out of demand and counterfactuals)"
            % (apps.loc[lost, "x"].nunique(), lost.sum(), apps.loc[lost, "hired"].sum()))
    con = con[con["x"].isin(bel.keys())]
    abar = beliefs.apply_beliefs(bel, con["x"].values, con["signal"].values)
    st = demand.structural(con.assign(z=abar)[["post_id", "x", "b", "z", "hired"]], sorted(bel.keys()))
    # counterfactuals
    pool = val.rename(columns={"c_hat": "c", "a_hat": "a", "e_corr": "e"})[["x", "c", "a", "b", "e"]].reset_index(drop=True)
    cf = counterfactual.run(apps[apps["x"].isin(bel.keys())], pool, st, bel, sp, sw, rng=rng, M=M)
    # outputs
    step1.to_csv(os.path.join(out, "effort_correction_step1.csv"))
    sp.to_csv(os.path.join(out, "signal_production.csv"))
    pd.DataFrame(dict(K_lambda=rf["K_lambda"], gamma_lambda=rf["gamma_lambda"])).to_csv(os.path.join(out, "reduced_form_groups.csv"))
    st["T"].rename("T").to_csv(os.path.join(out, "structural_T.csv"))
    pool.to_csv(os.path.join(out, "worker_types.csv"), index=False)
    cf["head"].to_csv(os.path.join(out, "cf_headline.csv"))
    cf["share"].to_csv(os.path.join(out, "cf_share_of_hires_by_ability_quintile.csv"))
    cf["rate"].to_csv(os.path.join(out, "cf_hiring_rate_by_ability_cost_quintile.csv"))
    summary = dict(reputation_cutoffs=list(map(float, cuts)), V_eta=float(v_eta),
                   reduced_form=dict(alpha=float(rf["alpha"]), pi=float(rf["pi"]), converged=rf["converged"]),
                   structural=dict(alpha=float(st["alpha"]), beta=float(st["beta"]), pi=float(st["pi"]),
                                   wtp_per_ability_sd=float(st["beta"] / abs(st["alpha"]) * pool["a"].std()),
                                   converged=st["converged"]),
                   solver={k: v for k, v in cf["info"].items()},
                   main_output=dict(bottom_quintile_pct_change=float(cf["share"].loc[1, "pct_change_NS_vs_SQ"]),
                                    top_quintile_pct_change=float(cf["share"].loc[5, "pct_change_NS_vs_SQ"])))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--posts", type=int, default=None)
    a = ap.parse_args()
    main(a.data, a.out, a.posts)
