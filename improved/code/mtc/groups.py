"""The 56 observable groups, Appendix D.1 (TEX lines 1839 to 1891, Table D1)."""
import numpy as np
import pandas as pd

ENGLISH = {"Australia", "Canada", "Ireland", "New Zealand", "United Kingdom", "United States"}
SOUTH_ASIA = {"Bangladesh", "Bhutan", "India", "Maldives", "Nepal", "Pakistan", "Sri Lanka"}
EUROPE = {  # "all countries in the European continent, including Russia, Turkey, and Ukraine"
    "Albania", "Andorra", "Armenia", "Austria", "Azerbaijan", "Belarus", "Belgium", "Bosnia and Herzegovina",
    "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Czechia", "Denmark", "Estonia", "Finland", "France",
    "Georgia", "Germany", "Greece", "Hungary", "Iceland", "Italy", "Kosovo", "Latvia", "Liechtenstein",
    "Lithuania", "Luxembourg", "Malta", "Moldova", "Monaco", "Montenegro", "Netherlands", "North Macedonia",
    "Norway", "Poland", "Portugal", "Romania", "Russia", "San Marino", "Serbia", "Slovakia", "Slovenia", "Spain",
    "Sweden", "Switzerland", "Turkey", "Ukraine", "Vatican City"}
SPIKES = [(45, 55), (360, 370), (720, 735)]


def country_group(c):
    if c in ENGLISH:
        return "English Speaking"
    if c in SOUTH_ASIA:
        return "South Asia"
    if c in EUROPE:
        return "Europe"
    return "Other"


def arrival_group(m):
    if any(lo <= m <= hi for lo, hi in SPIKES):
        return "Spike"
    if m < 5:
        return "0-5"
    if m < 45:
        return "5-45"
    return ">45"


def reputation_cutoffs(apps):
    nr = apps.loc[(apps["is_rookie"] == 0) & (apps["pre_llm"] == 1), "reputation_score"]
    return tuple(np.quantile(nr, [1 / 3, 2 / 3]))


def assign_groups(apps, cutoffs=None):
    a = apps.copy()
    missing = int((a["reputation_score"].isna() & (a["is_rookie"] != 1)).sum())
    if missing:  # a missing score would turn the terciles into missing values and put every worker in "High"
        raise ValueError("non-rookie applications without a reputation score: %d" % missing)
    cg = a["country"].map(country_group)
    ag = a["arrival_min"].map(arrival_group)
    cg = np.where((ag == "Spike") & (cg != "South Asia"), "Not South Asia", cg)
    if cutoffs is None:
        cutoffs = reputation_cutoffs(a)
    rep = np.where(a["is_rookie"] == 1, "Rookie",
                   np.where(a["reputation_score"] < cutoffs[0], "Low",
                            np.where(a["reputation_score"] < cutoffs[1], "Middle", "High")))
    a["country_group"], a["arrival_group"], a["rep_group"] = cg, ag, rep
    a["x"] = a["country_group"] + "|" + a["arrival_group"] + "|" + a["rep_group"]
    return a, cutoffs
