"""Write tiny made-up raw files in the input layout, with a planted logit hiring rule. MADE UP, FOR EXECUTION ONLY.
No number computed from these files may appear in any log, table or message."""
import os, sys
import numpy as np
import pandas as pd

HEAD = "MADE UP, FOR EXECUTION ONLY\n"
COUNTRIES = ["India", "Pakistan", "United States", "United Kingdom", "Ukraine", "Germany", "Egypt", "Philippines"]
WORDS = "python scraper website build fix api data login page payment laravel react design test deliver plan".split()


def write(df, path):
    with open(path, "w") as fh:
        fh.write(HEAD)
        df.to_csv(fh, index=False)


def make(out, n_posts=240, n_workers=900, seed=7):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    t0 = pd.Timestamp("2021-03-01")
    posts = pd.DataFrame(dict(
        post_id=np.arange(n_posts), posted_at=[t0 + pd.Timedelta(days=int(d)) for d in rng.integers(0, 600, n_posts)],
        fixed_price=1, currency="USD", budget_min=30, budget_max=250, language="en", employer_verified=1,
        employer_ever_hired_paid=1, n_awarded=1, is_coding=1,
        description=[" ".join(rng.choice(WORDS, 40)) for _ in range(n_posts)]))
    posts.loc[posts.index[-10:], "fixed_price"] = 0  # a few posts fail a sample rule
    wk = pd.DataFrame(dict(worker_id=np.arange(n_workers), country=rng.choice(COUNTRIES, n_workers),
                           rep=rng.random(n_workers), rookie=(rng.random(n_workers) < 0.15).astype(int),
                           ability=rng.normal(0, 1, n_workers), eff=rng.normal(0, 0.3, n_workers)))
    rows, sc = [], []
    app_id = 0
    for _, p in posts.iterrows():
        n = int(rng.integers(8, 30))
        ws = rng.choice(n_workers, n, replace=False)
        arr = np.sort(rng.exponential(60, n))
        for k, w in enumerate(ws):
            W = wk.loc[w]
            t_min = float(np.exp(rng.normal(0.2 + 0.4 * W["ability"], 0.6)))
            click = p["posted_at"] + pd.Timedelta(minutes=float(arr[k]))
            sub = click + pd.Timedelta(minutes=t_min)
            first = None if rng.random() < 0.15 else click
            logt = np.log(t_min) + W["eff"]
            crit = np.clip(np.round(1 + 0.5 * logt + rng.normal(0, 0.7, 9)), 0, 2).astype(int)
            bid = float(np.clip(np.round(rng.normal(120 + 15 * W["ability"], 40) / 5) * 5, 30, 250))
            text = " ".join(rng.choice(WORDS, 30)) if rng.random() > 0.2 else "generic hello i can do this job"
            rows.append(dict(app_id=app_id, post_id=p["post_id"], worker_id=int(w), submitted_at=sub, first_click_at=first,
                             bid=bid, proposal=text, country=W["country"], reputation_score=float(W["rep"]),
                             is_rookie=int(W["rookie"]), rank_end=0, n_messages=int(rng.poisson(0.5)),
                             employer_clicked=int(rng.random() < 0.3), _s=crit.sum(), _a=W["ability"]))
            sc.append(dict(app_id=app_id, read_through=crit[0], customization=crit[1], understood_goal=crit[2],
                           understood_complexity=crit[3], initiative=crit[4], relevant_skills=crit[5],
                           relevant_experience=crit[6], english_proficiency=crit[7], professional_tone=crit[8]))
            app_id += 1
    apps = pd.DataFrame(rows)
    apps["rank_end"] = apps.groupby("post_id")["reputation_score"].rank(ascending=False, method="first").astype(int)
    # planted hiring rule: logit on bid and signal content, an outside option and abandonment
    apps["hired"] = 0
    for pid, g in apps.groupby("post_id"):
        if rng.random() < 0.4:
            continue
        u = -0.02 * g["bid"].values + 0.3 * g["_s"].values - 1.0
        pr = np.exp(u) / (1 + np.exp(u).sum())
        k = rng.choice(len(g) + 1, p=np.append(pr, 1 - pr.sum()))
        if k < len(g):
            apps.loc[g.index[k], "hired"] = 1
    apps.loc[apps["hired"] == 1, "employer_clicked"] = 1
    inter = apps.loc[apps["employer_clicked"] == 1, ["post_id", "app_id", "submitted_at"]].copy()
    inter["at"] = inter["submitted_at"] + pd.Timedelta(minutes=30)
    snaps = []
    for _, r in inter.iterrows():
        g = apps[(apps["post_id"] == r["post_id"]) & (apps["submitted_at"] <= r["at"])]
        rk = g["reputation_score"].rank(ascending=False, method="first").astype(int)
        snaps += [dict(post_id=r["post_id"], at=r["at"], app_id=a, rank=int(v)) for a, v in zip(g["app_id"], rk)]
    write(posts, os.path.join(out, "posts.csv"))
    write(apps.drop(columns=["_s", "_a"]), os.path.join(out, "applications.csv"))
    write(inter[["post_id", "app_id", "at"]], os.path.join(out, "interactions.csv"))
    write(pd.DataFrame(snaps), os.path.join(out, "rank_snapshots.csv"))
    write(pd.DataFrame(sc), os.path.join(out, "scores.csv"))


if __name__ == "__main__":
    make(sys.argv[1])
