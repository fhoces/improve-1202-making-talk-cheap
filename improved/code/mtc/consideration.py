"""Consideration sets, Appendix C.2 (TEX lines 1757 to 1830), steps 1 to 5 as printed.

Extra inputs: interactions.csv (post_id, app_id, at): every action that gives condition 1 (a click on the
application, a message exchange, the hire), with its time; rank_snapshots.csv (post_id, at, app_id, rank): the bid
list at the time of each interaction (rank 1 is the top). Applications need submitted_at, posted_at, hired,
n_messages, employer_clicked, rank_end, pre_llm.
"""
import numpy as np
import pandas as pd

PAGE = 8


def consideration(apps, interactions, snapshots):
    a = apps.copy()
    hours = (a["submitted_at"] - a["posted_at"]).dt.total_seconds() / 3600.0
    a["_hours"] = hours
    a["_order"] = a.groupby("post_id")["submitted_at"].rank(method="first")
    n_5min = a[hours <= 5 / 60].groupby("post_id").size()
    a["_n5"] = a["post_id"].map(n_5min).fillna(0)
    c1 = ((a["hired"] == 1) | (a["n_messages"] >= 2) | (a["employer_clicked"] == 1)).astype(int)
    c2 = ((a["_order"] <= PAGE) & (hours <= 2)).astype(int)
    c3 = ((a["rank_end"] <= PAGE) & (hours <= 2)).astype(int)
    c4 = ((hours <= 5 / 60) & (a["_n5"] < 30)).astype(int)
    # condition 5: ranked above the latest-submitted interacted application, at the time of that interaction
    c5 = pd.Series(0, index=a.index)
    inter = interactions.merge(a[["app_id", "submitted_at"]], on="app_id")
    if len(inter):
        inter = inter.sort_values(["post_id", "submitted_at", "at"])
        last = inter.groupby("post_id").tail(1)  # latest-submitted interacted application, its last interaction
        for _, r in last.iterrows():
            snap = snapshots[(snapshots["post_id"] == r["post_id"]) & (snapshots["at"] == r["at"])]
            if snap.empty:
                continue
            ref = snap.loc[snap["app_id"] == r["app_id"], "rank"]
            if ref.empty:
                continue
            above = set(snap.loc[snap["rank"] < ref.iloc[0], "app_id"])
            c5[a["app_id"].isin(above) & (a["post_id"] == r["post_id"])] = 1
    a["c1"] = c1
    a["score"] = c1 + c2 + c3 + c4 + c5
    q = (a["score"] >= 1).astype(int)

    def size():
        return q.groupby(a["post_id"]).transform("sum")
    n_total = a.groupby("post_id")["app_id"].transform("size")
    # step 2: trim sets above the 75th percentile of each sample
    sizes = q.groupby(a["post_id"]).sum()
    pre = a.groupby("post_id")["pre_llm"].first()
    p75 = sizes.groupby(pre).quantile(0.75)
    lim = a["pre_llm"].map(p75)
    q[(size() > lim) & (a["score"] == 1) & (a["c1"] == 0)] = 0
    # steps 3a to 3e: add to small sets
    q[(size() < 5) & (n_total > 15) & (a["rank_end"] <= 2 * PAGE)] = 1
    q[(size() < 5) & (n_total < 9) & (a["_hours"] <= 12)] = 1
    q[(size() < 3) & (a["rank_end"] <= PAGE) & (a["_hours"] <= 12)] = 1
    q[(size() < 3) & (n_total < 8)] = 1
    q[(size() < 3) & (a["_order"] <= 5)] = 1
    # steps 4a to 4e: trim sets above 32
    for k in (1, 2, 3, 4):
        q[(size() > 32) & (a["score"] == k) & (a["c1"] == 0)] = 0
    q[(size() > 32) & (a["score"] == 4) & (a["n_messages"] < 5)] = 0
    a["considered"] = q
    # step 5: drop posts still above 32 that hired (as printed)
    hired_post = a.groupby("post_id")["hired"].transform("max")
    drop = (size() > 32) & (hired_post == 1)
    return a.loc[~drop].drop(columns=["_hours", "_order", "_n5"])
