# spec-gate-pilot

A small pilot: can a trained classifier flag GitHub issues that are too underspecified for a coding agent to attempt, and which parts of the text drive its decision?

This is a pilot, not a finished study. Several results are weak or null and are reported as they are. Prior work already evaluates prompted LLMs on the same labels (BouncerBench, arXiv 2506.17812), so no novelty is claimed.

Author: Soroush Azari

## Data
- Labels: OpenAI's human annotations of SWE-bench Verified (1,699 instances, 3 annotators each). The highest severity is kept; severity 2 or 3 = "bounce" (650 issues, 38.3%).
- Texts: `princeton-nlp/SWE-bench`, test split (Hugging Face).
- Neither is included in this repository. `data/` is git-ignored, and so are the per-instance result files that carry the human label (see `.gitignore`); the scripts regenerate them.

## Setup
- 4 folds grouped by repository (django; sympy plus three small repos; scikit-learn, pytest, xarray; sphinx, matplotlib, astropy, pylint). Each fold is held out in turn, so every model is tested on repositories it has not seen.
- Models: majority class; log word count; TF-IDF + logistic regression; distilroberta-base fine-tuned in plain PyTorch (3 seeds); Claude Haiku 5.5 zero-shot (one-digit rating from 0 to 3, using the wording of the annotation rubric).
- Metrics: macro-F1, AUROC, Cohen's kappa, recall on "bounce". Human agreement is the ceiling (Fleiss kappa 0.241 on the binary label).
- Folds, hyper-parameters, the LLM prompt and the rule "bounce = rating 2 or 3" were fixed before looking at results. Anything chosen afterwards is labelled post-hoc.

## Results (pooled over the 4 held-out folds)
| model | macro-F1 | AUROC | kappa | recall (bounce) |
|---|---|---|---|---|
| majority class | 0.382 | 0.500 | 0.000 | 0.000 |
| word count only | 0.529 | 0.547 | 0.069 | 0.535 |
| TF-IDF + logistic regression | 0.598 | 0.626 | 0.200 | 0.583 |
| distilroberta fine-tuned (3-seed ensemble) | 0.474 | 0.561 | 0.050 | 0.745 |
| Claude Haiku 5.5 zero-shot, rule fixed in advance (rating 2 or 3) | 0.445 | 0.617 | 0.064 | 0.066 |
| same ratings, rule chosen after seeing them (rating 1, 2 or 3), post-hoc | 0.531 | 0.617 | 0.171 | 0.868 |

- The simple TF-IDF baseline is not beaten by the fine-tuned encoder or by the zero-shot LLM. All model kappas are at most about 0.2, against 0.241 between the human annotators.
- Bootstrap intervals are in `results/*.csv`. They resample issues, not repositories, so they are optimistic.
- Added after seeing the literature (not pre-specified): four-level agreement between the human label and the Haiku rating, kappa 0.103 (95% interval 0.074 to 0.132), `scripts/14_llm_fourlevel_agreement.py`.
- A 20-issue content check with six categories (error information, expected behaviour, implementation details, external references, reproduction steps, version/environment) was labelled by the author and, independently, by an LLM (Claude) as a second rater: 104 of 120 decisions agree (kappa 0.73). The author had seen Claude's labels earlier in the work, so the two sets are not fully independent. It is descriptive only: `scripts/12_*`, `scripts/13_*`, `scripts/16_*`, `results/handlabel_summary_author.csv` (author's labels), `results/handlabel_summary.csv` (Claude's labels), `results/handlabel_agreement.csv`.
- Agent outcomes (exploratory, post-hoc): for each annotated issue, the share of 24 public SWE-bench submissions that resolved it. Issues with a higher human rating are resolved by fewer systems (Spearman rho -0.273 [-0.314, -0.229] over 1,699 issues; 24 of 24 systems; negative in every repository with at least 50 issues). This is a correlation, not a cause: difficulty and test validity are not controlled. `scripts/15_*`, `results/agent_outcomes_*.csv`.
- The whole LLM run (1,699 issues) cost about 0.18 US dollars.

## Limitations
- SWE-bench issues are public and may be in the training data of the LLM and of the encoder.
- One LLM, one prompt, one reply per issue. Between about 1,000 and 1,400 training issues per fold. 37% of the issues are longer than 512 tokens and are cut at the end for the encoder. No validation set, so the fine-tune was not tuned and may be under-trained (its training loss stayed near chance level in the first epoch).
- The label is a human rating of how well an issue is specified, not a measurement of whether an agent would fail.
- The human labels are noisy, which limits every model.
- Confidence intervals ignore repository clustering.

## Scripts (run from the repository root)
| script | what it does |
|---|---|
| `01_build_dataset.py` | joins the annotation labels with the issue texts into `data/dataset.csv` |
| `02_baselines.py` | majority, word-count and TF-IDF baselines on the 4 repo-grouped folds |
| `03_token_lengths.py` | token lengths of the issues (decides the encoder's maximum length) |
| `04_finetune.py`, `run_finetune_all.sh` | fine-tune distilroberta, one fold and one seed per run; the shell script runs all 12 |
| `05_evaluate_ft.py` | aggregates the 12 runs and compares them with TF-IDF |
| `06_score_shift_check.py` | post-hoc check: does a shift in score level between repositories explain the low pooled AUROC? |
| `07_label_stats.py` | agreement between the human annotators |
| `08_tfidf_features.py`, `09_feature_stability.py` | descriptive: which words push the TF-IDF model, and how stable they are across training splits |
| `10_llm_zero_shot.py`, `11_eval_llm.py` | Haiku zero-shot ratings (needs `ANTHROPIC_API_KEY` in the environment) and their evaluation |
| `12_make_handlabel_sample.py`, `13_handlabel_summary.py` | the 20-issue content check |
| `14_llm_fourlevel_agreement.py` | four-level agreement between human label and LLM rating |
| `15_agent_outcomes.py` | exploratory, post-hoc: share of 24 public SWE-bench submissions that resolve each annotated issue, by human label (downloads the result files from a pinned commit) |
| `16_handlabel_agreement.py` | agreement between the author's and Claude's category labels on the 20-issue sample |
| `17_review_checks.py` | post-hoc checks added after review: precision and flagged share, stricter label rules (no retraining), split by token length, coverage of the agent-outcome denominator |

## Reproduce
Python 3.12 was used.

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements-lock.txt
    python scripts/01_build_dataset.py <annotations.zip> data/dataset.csv
    python scripts/02_baselines.py
    sh scripts/run_finetune_all.sh
    python scripts/05_evaluate_ft.py

The fine-tuning took about an hour on an Apple-silicon laptop (12 runs).
