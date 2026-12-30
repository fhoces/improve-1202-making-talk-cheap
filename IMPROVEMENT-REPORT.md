# Improvement report: Making Talk Cheap: Generative AI and Labor Market Signaling

| | |
|---|---|
| Study | Making Talk Cheap: Generative AI and Labor Market Signaling |
| Authors | Anaïs Galdin and Jesse Silbert, 2025 (job market paper) |
| Version used | arXiv 2511.08785 v1, 11 November 2025, https://arxiv.org/abs/2511.08785 |
| Census score before | 2 of 6: method described in detail; no code or data published |
| Census score after | 3 of 6: code written by the census project, not run on the authors' data; mark "our code" |
| Date | 18 December 2026 (searches, code, checks); 21 December 2026 (second check, corrections, this report) |
| Done by | Claude Opus 5.5 (searches, plan, code and checks) and Claude Opus 5.6 (second check, corrections, report), under the census project's improvement protocol |
| Cost | 15.86 dollars at API list prices: 13.27 for the plan, code and checks of 18 December and 2.59 for the second check |

## 1. Summary
The paper asks who gets hired on Freelancer.com when AI makes written applications free. In its model the share of hires
from the bottom fifth of ability rises by 14.06 percent and the share from the top fifth falls by 18.74 percent (PDF
p. 59). The authors posted no code or data under their own names. This work adds Python code for every step from the
platform's records to those two numbers. This moves the study from 2 to 3 of 6: code now exists, though it cannot be
run without the platform's records.

## 2. What the authors published
The paper only, and one repository of another group (below). The data are the platform's internal database (PDF p. 11), under a research agreement (PDF p. 14).
Places searched on 18 December 2026:

- GitHub: both authors' accounts hold web pages, CVs and the paper. No code, no data.
- The authors' web pages: links to the paper and to press. The copy there, dated November 14, 2025, prints the same two
  numbers.
- arXiv: version 1 is the latest. Its source files hold no code and no data.
- OSF, Harvard Dataverse and Zenodo: no deposit of the authors for this paper.
- openICPSR: not searched. The site answered with an error on 18 and again on 21 December 2026.

**The repository of Dartmouth's research computing group.** github.com/dartmouth/rc-resumai (last change 12 September 2025)
was written by the research computing group of Dartmouth, the university of one of the authors. It is not by the authors:
its package file names a staff member of that group, and its description names this paper. The paper thanks the group (PDF
p. 1) and does not name or link the repository. The repository holds code for one step only, the scoring of proposals by a
language model. It holds no data file, no license, no data and no code for the signal's formula, the estimates or the
counterfactual. The project does not count it as published by the authors, so the score before stays 2 of 6. Nothing from it
was used here.

## 3. What was improved
All in `code/`. `run_all.py` runs the chain. The modules are in `code/mtc/`:

- `sample.py`: the nine sample rules, the split at the release of ChatGPT, time spent on each application (PDF pp. 13-15).
- `signal.py`: the application's signal from nine scores, with the 4 percent copy-paste rule (PDF p. 18). It reads a file
  of scores and calls no model.
- `consideration.py`: which applications an employer looked at, steps 1 to 5 (PDF pp. 95-97).
- `groups.py`: the 56 groups by country, arrival time and reputation (PDF pp. 98-102).
- `supply.py`: the effort correction and the link from effort to signal (PDF pp. 102-104).
- `demand.py`: the two hiring models, estimated by maximum likelihood (PDF pp. 104-107 and 112).
- `simulate.py` and `winprob.py`: simulated posts, each worker's chance of being hired, and the step that recovers cost
  and ability from bids and effort (PDF pp. 107-111).
- `beliefs.py`: what employers infer about ability from the signal (PDF p. 111).
- `counterfactual.py`: the market with and without signals, and the shares of hires by ability fifth (PDF pp. 54-59).

## 4. How it was checked
The census project's agents ran the checks on 18 December and again on 21 December 2026. The first 32 results were identical.

- **Tests on made-up files: passed, 39 of 39.** 31 tests use planted values: the code recovers planted demand parameters,
  costs and abilities, and the solver matches a known formula for one worker. One runs the whole chain. Seven were added
  on 21 December for the errors below. No number from the made-up files is kept.
- **Printed numbers: 10 agree, 3 do not.** This tests the paper's numbers against each other, not the chain.

| Check | Ours | Printed |
|---|---|---|
| Median signal before and after AI (PDF p. 19) | 3.86 and 6.43 | 3.86 and 6.43 |
| Example signals (PDF pp. 94-95) | 14.79 and 10.93 | 14.79 and 10.93 |
| Example signal (PDF p. 94) | 5.79, the nearest value the formula allows | **6.00** |
| Groups in Table D1 | 56 | 56 |
| Applications in Table D1 | 957,041 | about 960,000 (PDF p. 13) |
| Applications with a valid time, Table D1 | 59.76% | 59.76% (PDF p. 15) |
| Hiring rate when the post is not abandoned, with signals | 71.07% | 71.08% (PDF p. 56) |
| The same without signals | 69.98% | 69.98% (PDF p. 56) |
| Change in the average winning bid | -4.94% | -4.94% (PDF p. 55) |
| Bottom fifth, from the bars of Figure 14 | +15.9% | **+14.06%** (PDF p. 59) |
| Top fifth, from the bars of Figure 14 | -17.4% | **-18.74%** (PDF p. 59) |

- **The three differences are inside the paper.** The formula on PDF p. 18 cannot give 6.00. The bars of Figure 14 do not
  add up to the two changes the text prints next to it. We do not know why. The paper does not say how it cuts the fifths.
- **Reading against the paper: the steps match the passages listed in section 3.** Errors found on 21 December and fixed:
  1. Proposals on posts outside the sample were left out of the copy-paste comparison. The paper uses them (PDF p. 18).
  2. An application listed in both input files was compared with itself and counted as a copy.
  3. Posts made during the last day of the sample window were dropped. The headline does not use that period.
  4. One switch did nothing and was removed. Another was ignored when passed to the chain.
  5. Applications without scores, and groups without an estimated ability, were dropped with no message. They are now
     counted in the log. A missing reputation score put every rated worker in the top group. It now stops the run.
  6. A check cited Table 4 for the abandon rate. It is Table 6.

  The first, second and fifth could change a result on real data. No main number moved, since none has been computed.

## 5. What it does not do
- It does not reproduce 14.06 or 18.74. The chain has only run on made-up files.
- It does not produce the nine scores. That needs a paid model and the texts of the applications.
- It does not cover the event study, the reduced-form tables or the welfare changes.
- It was never run at full size, about 960,000 applications. Comparing proposals pair by pair would be slow, at about 2
  milliseconds a pair.

## 6. Choices the paper does not state
All 29 are in `out/choices.tsv`, with the reason and the place in the paper (for most, a line of the paper's source file in the arXiv version). The ones that matter most:

- **The solver for the market without signals.** The paper states the equilibrium conditions and prints no method (PDF
  p. 55). Ours tries bids in steps of 50 cents and repeats until they settle. Results on the data could differ for this alone.
- **The ability fifths.** Cut over the estimated distribution of all workers, with the same cut points in both markets.
  Switch: `quintile_population`.
- **Bids without signals.** Kept between 30 and 250 dollars. Switch: `cf_clip_bids`.
- **Low, middle and high reputation.** Three equal groups. Switch: `reputation_cutoffs`.
- **Copy-paste distance.** Counted in words, divided by the longer text. Switches: `edit_unit`, `edit_norm`.
- **Simulated posts.** 2,000. Switch: `n_sim_posts`.
- **Budget rule.** Any range inside 30 to 250 dollars. The paper could also mean only the preset range of 30 to 250.

## 7. How to get the data
Freelancer.com holds the records: posts, applications with their texts, bids, clicks, messages and hires. The authors had
them under a research agreement. Access would need an agreement with the platform. We know of no public data that could
replace them. Nothing was obtained, and no real records are included here.

The scoring prompt is printed in Appendix C.1 (PDF pp. 91-94), without its formatting lines and scored examples. It is
the authors' text and is not copied here: `code/prompt.txt` is a placeholder that says what to paste, and the code stops with
that message until it is filled.

Whoever runs the code on the records can compare with the two changes above, the hiring rates of 40.86 and 40.23 percent
and the winning bids of 108.02 and 102.68 dollars (PDF p. 55).

## 8. How to run it
Run with Python 3.11.11, numpy 1.26.4, pandas 2.2.3, scipy 1.13.1 and scikit-learn 1.6.1. PyMuPDF is needed for the
check of Figure 14 only. From the folder `improved/`:

```
python3 code/run_all.py DATA_DIR OUT_DIR
python3 test/make_madeup.py test/madeup_raw
python3 test/test_units.py
python3 test/run_e2e.py
python3 test/test_second_check.py
python3 test/check_printed.py SOURCE_DIR
```

The first needs the platform's records. The next four run without them, in that order. The second writes the made-up input files, which are not kept in the repository. The last needs the unpacked
arXiv source, https://arxiv.org/e-print/2511.08785v1. The input files are described in `README.md`.

## 9. Files
- The authors posted no code or data under their own names, so there are no original materials to point to but the paper.
- improved/ (the files of this work): `README.md`; `code/`, the chain and `prompt.txt`, the placeholder for the authors' scoring
  prompt; `test/`, the code that makes the made-up files, the tests and their
  result; `out/`, the choices and the checks on printed numbers; `inputs/SOURCES.tsv`, the address of the paper's source.

## Note of 29 December 2026: the 10 percent match rule

On 29 December 2026 the project lead changed the census project's match rule: a re-run number matches when it is within 10 percent of the printed number and in the same direction. The condition that it also round to the printed digits was dropped, and a printed bound is compared as the printed number. The rules for a match stated in this file are those in force when it was written (within 4 percent, and in some cases rounding to the printed digits). Under the new rule the level of this study, 3 of 6, does not change.
