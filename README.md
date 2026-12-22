# Improvement of "Making Talk Cheap: Generative AI and Labor Market Signaling" (Galdin and Silbert)

arXiv 2511.08785, version 1, 11 November 2025 (job market paper).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from
the paper by the census project, for every step from the platform's records to the two headline numbers of the counterfactual, with
tests on made-up files. Everything is in `improved/`. It holds none of the authors' materials, no input data and not the authors'
scoring prompt: `improved/code/prompt.txt` is a placeholder that says what to paste.

## Where to get the original materials

- **The paper**: https://arxiv.org/abs/2511.08785 (source files: https://arxiv.org/e-print/2511.08785v1). The authors published no code
  and no data under their own names. Section 2 of the report lists the places searched.
- **The scoring prompt**: printed in Appendix C.1 of the paper (PDF pages 91 to 94). Paste it into `improved/code/prompt.txt`.
- **The data**: the internal database of Freelancer.com (posts, applications with their texts, bids, clicks, messages and hires), used
  by the authors under a research agreement. Access needs an agreement with the platform. No public data can replace it.
- **A related repository that is not the authors'**: https://github.com/dartmouth/rc-resumai, by the research computing group of
  Dartmouth. It holds code for the language-model rating step only. Section 2 of the report describes it. Nothing from it is used here.

## Running

Python 3 with numpy, pandas, scipy and scikit-learn. From `improved/`:

    python3 test/make_madeup.py test/madeup_raw   # made-up input files, not kept in the repository
    python3 test/test_units.py                     # 31 checks on planted values
    python3 test/run_e2e.py                        # the whole chain on the made-up files
    python3 test/test_second_check.py              # 7 more tests

`python3 test/check_printed.py SOURCE_DIR` needs the unpacked arXiv source. The chain on real data and the other options are in
`improved/README.md`.
