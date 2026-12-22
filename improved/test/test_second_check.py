"""Tests added at the second check (2026-12-21), one per error found; each fails on the code of 2026-12-18.
MADE UP, FOR EXECUTION ONLY: results are passed or failed; no number from these inputs is written anywhere."""
import os, re, shutil, sys, tempfile
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "code")
sys.path.insert(0, CODE)
import run_all
from mtc import sample, signal, beliefs, groups
from mtc.config import SWITCHES
RAW = os.path.join(HERE, "madeup_raw")
R = {}


def rd(f):
    return pd.read_csv(os.path.join(RAW, f), skiprows=1)


def wr(df, folder, f):
    with open(os.path.join(folder, f), "w") as fh:
        fh.write("MADE UP, FOR EXECUTION ONLY\n")
        df.to_csv(fh, index=False)


# 1 a post of the last sample day, during the day, stays in the sample; one of the next day does not
p = rd("posts.csv").head(3).copy()
p["posted_at"] = ["2024-07-26 15:00:00", "2024-07-27 00:00:00", "2020-12-31 23:59:00"]
R["the last sample day counts in full"] = list(sample.filter_posts(p)["post_id"]) == [p["post_id"].iloc[0]]

# 2 every switch is read by the code
src = "".join(open(os.path.join(d, f)).read() for d, _, fs in os.walk(CODE) for f in fs if f.endswith(".py") and f != "config.py")
R["every switch is read by the code"] = all(re.search(r'\["%s"\]' % k, src) for k in SWITCHES)

g = pd.DataFrame(dict(country="India", arrival_min=2.0, is_rookie=[0, 0, 0, 1], reputation_score=[0.1, 0.9, None, None], pre_llm=1))
try:
    groups.assign_groups(g); R["a missing reputation score stops the run"] = False
except ValueError:
    R["a missing reputation score stops the run"] = True

# 3 run the chain with changed inputs; look at what reaches the distance step, the belief step and the log
seen = {}
real_dist, real_init = signal.min_edit_distance, beliefs.Belief.__init__


def spy_dist(props, sw=SWITCHES):
    seen["ids"], seen["unique"] = set(props["app_id"]), props["app_id"].is_unique
    return real_dist(props, sw)


def spy_init(self, s, a, nbins=SWITCHES["belief_bins"]):
    seen["nbins"] = nbins
    real_init(self, s, a, nbins)


signal.min_edit_distance, beliefs.Belief.__init__ = spy_dist, spy_init
tmp, out, logs = tempfile.mkdtemp(), tempfile.mkdtemp(), []
try:
    for f in os.listdir(RAW):
        shutil.copy(os.path.join(RAW, f), tmp)
    apps, posts = rd("applications.csv"), rd("posts.csv")
    off = posts.loc[posts["fixed_price"] == 0, "post_id"]  # posts that fail a sample rule
    off_apps = apps[apps["post_id"].isin(off)]
    inside = apps[~apps["post_id"].isin(off)]
    off_same_worker = off_apps[off_apps["worker_id"].isin(inside["worker_id"])]
    wr(inside.head(5), tmp, "other_proposals.csv")  # repeats rows of applications.csv
    wr(rd("scores.csv").iloc[1:], tmp, "scores.csv")  # one application of the sample has no score
    run_all.main(tmp, out, n_posts=150, sw=dict(SWITCHES, belief_bins=7), log=logs.append)
finally:
    shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(out, ignore_errors=True)
R["proposals on posts outside the sample enter the copy-paste distance"] = \
    len(off_same_worker) > 0 and set(off_same_worker["app_id"]) <= seen["ids"]
R["no proposal is compared with a second copy of itself"] = seen["unique"]
R["the switch belief_bins reaches the belief step"] = seen["nbins"] == 7
R["applications without scores are counted in the log"] = any("without criterion scores: 1," in str(x) for x in logs)

for k, v in R.items():
    print("passed" if v else "failed", "|", k)
if CODE == os.path.join(HERE, "..", "code"):
    with open(os.path.join(HERE, "RESULT.txt"), "a") as fh:
        for k, v in R.items():
            fh.write("%s: %s\n" % (k, "passed" if v else "failed"))
