# Making Talk Cheap: code written from the paper

Code for the chain behind the headline of Galdin and Silbert, "Making Talk Cheap: Generative AI and Labor Market
Signaling" (arXiv 2511.08785 v1, 2025): if writing became free, the share of hires from the bottom fifth of ability
rises by 14.06 percent and the share from the top fifth falls by 18.74 percent (no-signaling equilibrium against the
status quo). Written by the census project of AI and the US economy (2026-12-18; second check 2026-12-21) from the
paper's TeX source. It is not the authors' code. The authors posted no code and no data under their own names. The full report is [IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

The data are Freelancer.com's internal database, used by the authors under a research agreement. They are not
public, and we know of no public dataset that can stand in for them. The code has therefore only been run on small made-up files.

## Layout

- `code/run_all.py`: the whole chain, `python3 code/run_all.py DATA_DIR OUT_DIR [--posts N]`.
- `code/mtc/config.py`: every switch (choices the paper does not settle), listed in `out/choices.tsv`.
- `code/mtc/sample.py`: the nine sample rules, the pre-LLM split at 30 November 2022, bid time as effort (valid from
  4 seconds to 12 minutes), arrival time.
- `code/prompt.txt`: a placeholder for the authors' scoring prompt (Appendix C.1 of the paper, PDF pp. 91-94). Paste the prompt
  there. The text is the authors' and is not copied here. `load_prompt()` stops with that message until it is filled.
- `code/mtc/signal.py`: the nine criteria (a stub that reads a scores file), the normalised minimum edit distance to the same
  worker's other proposals, and the signal
  s = 18/28 x (2 x custom x 1{d >= 0.04} + generic).
- `code/mtc/consideration.py`: the consideration algorithm, steps 1 to 5 of Appendix C.2.
- `code/mtc/groups.py`: the 56 groups (country, arrival time, reputation).
- `code/mtc/supply.py`: the effort correction (empirical Bayes, cap 1.25) and the signal production functions.
- `code/mtc/demand.py`: the reduced-form and structural logit likelihoods with an outside option and an abandon rate,
  analytic gradients.
- `code/mtc/simulate.py`: bootstrapped posts and consideration sets, bid bins, a Student-t copula of bid and signal per group.
- `code/mtc/winprob.py`: the simulated win probability and its derivatives, and the inversion of the workers'
  first-order conditions into costs and abilities.
- `code/mtc/beliefs.py`: employer beliefs (50 signal bins, isotonic regression, PCHIP, flat tails).
- `code/mtc/counterfactual.py`: status quo, no signaling and full information, with our equilibrium solver; shares of
  hires by ability fifth, hiring rates by ability and cost fifth, hiring rate, mean winning bid.
- `test/`: `make_madeup.py` writes made-up raw files (`test/madeup_raw/`, first line "MADE UP, FOR EXECUTION ONLY"; not kept in the repository);
  `test_units.py` runs 31 checks with planted values; `run_e2e.py` runs the whole chain on the made-up files and
  deletes its outputs; `test_second_check.py` holds 7 tests for the errors found at the second check;
  `check_printed.py` recomputes the checks of `out/checks.txt` from printed numbers. Results, passed or failed only: `test/RESULT.txt`.
- `out/checks.txt`: checks of the code against numbers printed in the paper. `out/choices.tsv`: the choices.
- "TEX line N" in the code and in `out/` is a line of `making_talk_cheap.tex` in the arXiv source of version 1
  (https://arxiv.org/e-print/2511.08785v1, not copied here). The address and checksum are in `inputs/SOURCES.tsv`.

## Inputs (CSV; a first line starting "MADE UP" is skipped)

- `posts.csv`: post_id, posted_at, fixed_price, currency, budget_min, budget_max, language, employer_verified,
  employer_ever_hired_paid, n_awarded, is_coding, description
- `applications.csv`: app_id, post_id, worker_id, submitted_at, first_click_at, bid, proposal, country,
  reputation_score, is_rookie, hired, rank_end, n_messages, employer_clicked
- `interactions.csv`: post_id, app_id, at (each click, message exchange or hire, with its time)
- `rank_snapshots.csv`: post_id, at, app_id, rank (the bid list at each interaction)
- `scores.csv`: app_id and the nine criteria (read_through, customization, understood_goal, understood_complexity,
  initiative, relevant_skills, relevant_experience, english_proficiency, professional_tone), each 0, 1 or 2
- `other_proposals.csv` (optional): app_id, worker_id, proposal, for proposals that applications.csv lacks

How to get them: only from Freelancer.com, under an agreement like the authors'. The criterion scores need a model run
with the printed prompt (to paste into `code/prompt.txt`) plus the scored examples and JSON lines the paper does not print (the authors would have them).

## How to run

From `improved/`:

    python3 test/make_madeup.py test/madeup_raw   # made-up inputs
    python3 test/test_units.py                     # 31 checks, passed or failed
    python3 test/run_e2e.py                        # whole chain on the made-up files
    python3 test/test_second_check.py              # 7 tests added at the second check
    python3 test/check_printed.py SOURCE_DIR       # printed numbers; SOURCE_DIR is the unpacked arXiv source
    python3 code/run_all.py DATA_DIR OUT_DIR       # on real data

Python 3 with numpy, pandas, scipy and scikit-learn. On the paper's sample (about 960,000 applications) three
steps are slow: the pairwise edit distances (plain Python, about 2 milliseconds per pair of 89-word proposals), the
fifth condition of the consideration score (a loop over posts) and the simulated win probabilities (in chunks).
The full size was never tried.

## Switches (code/mtc/config.py)

edit_unit, edit_norm, copy_threshold, reputation_cutoffs, effort_cap, belief_bins, n_sim_posts, seed, bid bin
thresholds, the solver's bid step, damping, tolerances and iteration cap, cf_clip_bids, quintile_population,
allow_model_calls. The choices the paper does not settle are explained in `out/choices.tsv`, each with the line it
rests on.

## What this is not

No number from this code reproduces the paper: it has never run on the data. The counterfactual solver is our
design (the paper states only the equilibrium conditions). The printed example signal 6.00 cannot come from the
printed formula (out/checks.txt).
