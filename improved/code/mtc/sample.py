"""Sample rules (TEX lines 244 to 268), effort as bid time (TEX lines 283 to 291), arrival time (TEX line 813).

Input layout (CSV, one file each; times as ISO strings):
  posts.csv: post_id, posted_at, fixed_price (0/1), currency, budget_min, budget_max, language,
             employer_verified (0/1), employer_ever_hired_paid (0/1), n_awarded, is_coding (0/1), description
  applications.csv: app_id, post_id, worker_id, submitted_at, first_click_at (may be empty), bid, proposal,
             country, reputation_score, is_rookie (0/1), hired (0/1), rank_end, n_messages, employer_clicked (0/1)
"""
import pandas as pd
import numpy as np
from .config import SWITCHES as S


def filter_posts(posts, sw=S):
    p = posts.copy()
    p["posted_at"] = pd.to_datetime(p["posted_at"])
    words = p["description"].fillna("").str.split().str.len()
    chars = p["description"].fillna("").str.len()
    keep = (
        (p["posted_at"] >= pd.Timestamp(sw["sample_start"]))
        & (p["posted_at"] < pd.Timestamp(sw["sample_end"]) + pd.Timedelta(days=1))  # the last day counts in full
        & (p["fixed_price"] == 1) & (p["currency"] == "USD")
        & (p["budget_min"] >= sw["budget_min"]) & (p["budget_max"] <= sw["budget_max"])
        & (p["language"] == "en") & (p["employer_verified"] == 1) & (p["employer_ever_hired_paid"] == 1)
        & (p["n_awarded"] <= 1) & (p["is_coding"] == 1)
        & (words >= sw["min_words"]) & (chars >= sw["min_chars"])
    )
    p = p[keep].copy()
    p["pre_llm"] = (p["posted_at"] < sw["llm_cutoff"]).astype(int)
    return p


def add_effort_and_arrival(apps, posts, sw=S):
    a = apps.merge(posts[["post_id", "posted_at", "pre_llm"]], on="post_id", how="inner")
    for c in ["submitted_at", "first_click_at"]:
        a[c] = pd.to_datetime(a[c])
    bid_time = (a["submitted_at"] - a["first_click_at"]).dt.total_seconds()
    a["bid_time_sec"] = bid_time
    a["valid_effort"] = (bid_time >= sw["effort_min_sec"]) & (bid_time <= sw["effort_max_sec"])
    a["valid_effort"] = a["valid_effort"].fillna(False).astype(bool)
    a["t_min"] = np.where(a["valid_effort"], bid_time / 60.0, np.nan)  # measured effort in minutes
    first = a["first_click_at"]
    bad_click = first.isna() | (first > a["submitted_at"])
    arrival = np.where(bad_click, (a["submitted_at"] - a["posted_at"]).dt.total_seconds(),
                       (first - a["posted_at"]).dt.total_seconds())
    a["arrival_min"] = arrival / 60.0
    return a
