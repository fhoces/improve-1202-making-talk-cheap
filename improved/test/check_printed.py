"""Recompute the checks of out/checks.txt from numbers printed in the paper. No made-up file is used.
usage: python3 test/check_printed.py [folder of the unpacked arXiv source, for Table D1]
Pages are PDF pages of arXiv 2511.08785 v1."""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "inputs", "arxiv-src")


def show(name, ours, printed, ok):
    print("%s | %s | ours %s | printed %s" % ("passed" if ok else "DIFFERS", name, ours, printed))


# signals: the printed formula (p. 18) gives multiples of 18/28 only
for printed, where in [(3.86, "median before LLMs, p. 19"), (6.43, "median after LLMs, p. 19"), (6.00, "example, p. 94"),
                       (14.79, "examples, pp. 94-95"), (10.93, "example, p. 95")]:
    near = round(printed * 28 / 18) * 18 / 28
    show("signal, %s" % where, "%.2f" % near, "%.2f" % printed, round(near, 2) == printed)
# hiring rates (pp. 55-56) and the abandon rate (Table 6, p. 53)
sq, ns = 40.86 / (1 - 0.4251), 40.23 / (1 - 0.4251)
show("hiring rate given no abandonment, status quo", "%.2f" % sq, "71.08", abs(sq - 71.08) <= 0.02)
show("hiring rate given no abandonment, no signaling", "%.2f" % ns, "69.98", abs(ns - 69.98) <= 0.02)
bid = 100 * (102.68 / 108.02 - 1)
show("winning bid, percent change (p. 55)", "%.2f" % bid, "-4.94", round(bid, 2) == -4.94)
# Table D1 (pp. 101-102)
table = os.path.join(SRC, "tables", "x_groups_sum_stats.tex")
if os.path.exists(table):
    rows = [[c.strip() for c in l.split("&")] for l in open(table) if l.count("&") == 7 and re.search(r"&\s*\d+\s*&\s*\d+\s*&", l)]
    n, v = sum(int(r[3]) for r in rows), sum(int(r[4]) for r in rows)
    show("Table D1, groups", len(rows), 56, len(rows) == 56)
    show("Table D1, applications", n, "about 960,000 (p. 13)", abs(n / 960000 - 1) < 0.005)
    show("Table D1, percent with a valid effort", "%.2f" % (100 * v / n), "59.76 (p. 15)", round(100 * v / n, 2) == 59.76)
else:
    print("Table D1 not checked: unpack the arXiv source and give its folder")
# Figure 14 (p. 59): 20 bars per series in the vector drawing; the lowest and highest four against the printed changes
fig = os.path.join(SRC, "graphs", "hired_ability_cost_quantile_hist_no_vs_sq_combined.pdf")
try:
    import fitz  # PyMuPDF, needed for this check only
except ImportError:
    fitz = None
if fitz and os.path.exists(fig):
    bars = {0.44: [], 0.52: []}  # red channel of the fill: no signaling, status quo
    for d in fitz.open(fig)[0].get_drawings():
        r, c = d["rect"], round(d["fill"][0], 2) if d["fill"] else None
        if c in bars and 70 < r.x0 and r.x1 < 425 and r.y1 > 330:  # left panel (ability), bars standing on the axis
            bars[c].append((r.x0, r.y1 - r.y0))
    ns_, sq_ = ([h for _, h in sorted(bars[c])] for c in (0.44, 0.52))
    if len(ns_) == len(sq_) == 20:
        chg = lambda k: 100 * (sum(ns_[k]) / sum(ns_) / (sum(sq_[k]) / sum(sq_)) - 1)
        low, high = chg(slice(0, 4)), chg(slice(16, 20))
        show("Figure 14, share of hires from the bottom fifth", "%.1f" % low, "14.06", abs(low - 14.06) < 0.1)
        show("Figure 14, share of hires from the top fifth", "%.1f" % high, "-18.74", abs(high + 18.74) < 0.1)
    else:
        print("Figure 14 not checked: bars found %d and %d" % (len(ns_), len(sq_)))
else:
    print("Figure 14 not checked: it needs the arXiv source and PyMuPDF")
