"""End-to-end run on the made-up files; prints only passed or failed (and an error trace on failure)."""
import os, sys, traceback, json, tempfile, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import run_all
OUT = tempfile.mkdtemp(prefix="mtc_madeup_out_")  # outputs from made-up files are deleted after the check
try:
    s = run_all.main(os.path.join(HERE, "madeup_raw"), OUT, n_posts=150, log=lambda *a: None)
    files = ["summary.json", "cf_headline.csv", "cf_share_of_hires_by_ability_quintile.csv",
             "cf_hiring_rate_by_ability_cost_quintile.csv", "worker_types.csv"]
    ok = all(os.path.exists(os.path.join(OUT, f)) for f in files)
    mo = s["main_output"]
    import math
    ok = ok and all(math.isfinite(v) for v in mo.values())
    res = "passed" if ok else "failed"
    print("end-to-end:", res)
    with open(os.path.join(HERE, "RESULT.txt"), "a") as fh:
        fh.write("end-to-end run of code/run_all.py on test/madeup_raw (made-up raw files, all chain steps): %s\n" % res)
except Exception:
    print("end-to-end: failed"); traceback.print_exc()
finally:
    shutil.rmtree(OUT, ignore_errors=True)
