"""The signal (TEX lines 303 to 366; Appendix C.1, TEX lines 1282 to 1636).

The nine criterion scores come from an LLM (Llama 4 Maverick in the paper) with the prompt printed in Appendix C.1
(PDF pp. 91-94). The prompt is the authors' text and is not copied here: load_prompt() reads it from code/prompt.txt,
a placeholder that says what to paste, and stops with that message until it is filled.
The JSON lines and the scored examples of the prompt are not printed, so score_applications() is a stub: it reads
a scores file (app_id plus the nine criteria) and refuses to call a model unless allow_model_calls is set and a
caller supplies a client.
"""
import os
import numpy as np
import pandas as pd
from .config import SWITCHES as S, CUSTOM, GENERIC

PROMPT_FILE = os.path.join(os.path.dirname(__file__), "..", "prompt.txt")


def load_prompt():
    text = open(PROMPT_FILE, encoding="utf-8").read()
    if text.startswith("PASTE HERE"):
        raise SystemExit("code/prompt.txt: paste the scoring prompt of the paper's Appendix C.1 first (PDF pp. 91 to 94)")
    return text.rstrip("\n")


def score_applications(scores_path=None, client=None, sw=S):
    if scores_path is not None:
        with open(scores_path) as fh:
            made_up = fh.readline().startswith("MADE UP")
        sc = pd.read_csv(scores_path, skiprows=1 if made_up else 0)
        missing = [c for c in CUSTOM + GENERIC if c not in sc.columns]
        if missing:
            raise ValueError("scores file lacks criteria: %s" % missing)
        bad = ~sc[CUSTOM + GENERIC].isin([0, 1, 2]).all(axis=1)
        if bad.any():
            raise ValueError("criterion scores must be 0, 1 or 2")
        return sc
    if not sw["allow_model_calls"] or client is None:
        raise RuntimeError("LLM scoring is a stub: supply a scores file (model calls are paid and off by default)")
    raise NotImplementedError("a model client must implement the evidence-then-score prompt of the paper, Appendix C.1")


def levenshtein(a, b):
    """Edit distance between two token sequences (lists or strings)."""
    if len(a) < len(b):
        a, b = b, a
    prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return int(prev[-1])


def _tokens(text, sw):
    text = "" if pd.isna(text) else str(text)
    return text.split() if sw["edit_unit"] == "word" else list(text)


def proposals_seen(raw_apps, other=None):
    """Every proposal that can be compared: all rows of applications.csv, on posts outside the sample too, and the
    optional extra file. One row per application, so no proposal is compared with itself."""
    cols = ["app_id", "worker_id", "proposal"]
    parts = [raw_apps[cols]] + ([other[cols]] if other is not None else [])
    return pd.concat(parts, ignore_index=True).drop_duplicates("app_id")


def min_edit_distance(props, sw=S):
    """props: DataFrame with app_id, worker_id, proposal (all proposals that can be seen, beyond the sample too).
    Returns Series app_id -> normalised minimum distance to another proposal of the same worker (1 if none)."""
    out = {}
    for _, g in props.groupby("worker_id"):
        toks = [_tokens(t, sw) for t in g["proposal"]]
        ids = list(g["app_id"])
        for i, ti in enumerate(toks):
            best = 1.0
            for j, tj in enumerate(toks):
                if i == j:
                    continue
                denom = max(len(ti), len(tj)) if sw["edit_norm"] == "max_len" else max(len(ti), 1)
                d = levenshtein(ti, tj) / denom if denom > 0 else 0.0
                best = min(best, d)
            out[ids[i]] = best
    return pd.Series(out, name="d_edit")


def signal_from_scores(scores, d_edit, sw=S):
    """s = 18/28 * (2 * sum(custom) * 1{d >= 0.04} + sum(generic)); d = 1 when no other proposal is seen."""
    sc = scores.set_index("app_id")
    d = d_edit.reindex(sc.index).fillna(1.0)
    keep_custom = (d >= sw["copy_threshold"]).astype(float)
    raw = sw["custom_weight"] * sc[CUSTOM].sum(axis=1) * keep_custom + sc[GENERIC].sum(axis=1)
    return (sw["signal_scale"] * raw).rename("signal")
