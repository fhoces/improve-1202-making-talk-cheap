"""Switches for every choice the paper does not settle. Defaults are listed in out/choices.tsv."""
SWITCHES = dict(
    # sample (TEX lines 252 to 268)
    sample_start="2021-01-01", sample_end="2024-07-26", llm_cutoff="2022-11-30",
    budget_min=30.0, budget_max=250.0, min_words=25, min_chars=182,
    # effort (TEX lines 287 to 291): valid bid time from 4 seconds to 12 minutes
    effort_min_sec=4.0, effort_max_sec=720.0,
    # signal (TEX lines 338 to 353)
    edit_unit="word",            # "word" (the paper speaks of a percentage of words) or "char"
    edit_norm="max_len",         # normalise the edit distance by the longer text ("max_len") or the scored one ("own_len")
    copy_threshold=0.04, custom_weight=2.0, signal_scale=18.0 / 28.0,
    allow_model_calls=False,     # the LLM scorer is a stub; a real call is paid and needs the texts
    # groups (Appendix D.1, TEX lines 1839 to 1891)
    reputation_cutoffs=None,     # None: terciles of the reputation score among non-rookies of the pre-LLM sample
    # effort correction (Appendix D.2)
    effort_cap=1.25,
    # beliefs (Step 2)
    belief_bins=50,
    # simulation (Steps 1.3 to 1.5): counts the paper does not print
    n_sim_posts=2000, seed=20261218,
    bid_bin_min_count=20, bid_bin_min_share=0.005, bid_low=30.0, bid_high=250.0,
    # counterfactual solver (not printed): best response on a bid grid, damped iteration
    cf_bid_step=0.5, cf_damping=0.5, cf_tol_curve=1e-6, cf_tol_bid=0.01, cf_max_iter=200, cf_refine=True,
    cf_clip_bids=True,                   # bids kept in [30, 250], the range of the sample (TEX line 681, footnote)
    quintile_population="pool",          # ability quintiles cut over the estimated distribution ("pool") or the slots ("slots")
)
CUSTOM = ["read_through", "customization", "understood_goal", "understood_complexity", "initiative"]
GENERIC = ["relevant_skills", "relevant_experience", "english_proficiency", "professional_tone"]
