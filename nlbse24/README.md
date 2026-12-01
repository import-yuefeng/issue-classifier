# NLBSE'24 experiments (main study)

All experiments on the NLBSE'24 benchmark. See the [top-level README](../README.md) for the research questions.

## Folder structure

```
nlbse24/
├── README.md
├── reproduce.sh              runs every experiment in order
├── data/                     NLBSE'24 dataset (do not edit; see data/README.md)
├── src/
│   └── common.py             shared code: loading, cleaning, test setups, metrics
├── models/                   one script per model (run these)
│   ├── tfidf_logreg.py       TF-IDF + Logistic Regression
│   ├── tfidf_svm.py          TF-IDF + Linear SVM
│   ├── tfidf_random_forest.py  TF-IDF + Random Forest
│   ├── transformer.py        fine-tuned DistilBERT
│   ├── llm.py                LLM baseline (local Llama 3.1 8B via Ollama, zero-/few-shot): F1, tokens and latency per issue
│   └── tfidf_adapt.py        few labelled issues from a new project (random / active learning)
├── analysis/
│   ├── compare_results.py    one summary table of all models
│   ├── stats.py              bootstrap 95% CIs and paired significance tests
│   ├── routing.py            RQ3: calibration (ECE), selective labelling, LR→DistilBERT cascade
│   ├── routing_cv.py         RQ3 without test-set tuning: leave-one-repo-out calibration + thresholds
│   ├── cascade_llm.py        LR → DistilBERT → LLM cascade under an LLM-call budget
│   ├── errors.py             confusion matrices, per-class and per-repo F1
│   ├── error_examples.py     real issues that both SVM and DistilBERT get wrong
│   └── figures.py            report figures → results/figures/
└── results/
    ├── scores/               one row per experiment (model × setup × repo [× seed])
    ├── predictions/          one row per test issue: true label, prediction, probabilities
    ├── stats/                confidence intervals, paired tests, routing (RQ3) and error-analysis tables
    ├── adaptation/           few-label adaptation results
    ├── figures/              PNG figures for the report and slides
    └── ablations/strip_tags/ same experiments with "[...]" title tags removed
```

## Data

[NLBSE'24 Issue Report Classification](https://github.com/nlbse2024/issue-report-classification):
3,000 issues from 5 repos (react, vscode, tensorflow, bitcoin, opencv), perfectly balanced
(100 issues per label per repo in both train and test). We keep the **official 50/50 split** so our
results are comparable with published work. 3 test issues that also appear in the training set are
removed, leaving 1,497 test issues.

**Cleaning** (`src/common.py`, identical for every trained model; the LLM reads the original title and body,
see *LLM baseline*): title + body joined; code blocks → `codetoken`;
links → `urltoken`; template comments and markdown symbols removed; whitespace normalised; lowercased.
Stop words and numbers are kept.

## Test setups

Every model is evaluated once per repo, and scores are averaged over the 5 repos.

| Setup | Train on | Training issues | Question it answers |
|---|---|---|---|
| **within** | the test repo only | 300 | How good is a project-specific model? |
| **mixed** | all 5 repos | 1,500 | How good is a model that has seen the project? |
| **unseen** | the other 4 repos | 1,200 | How good is it on a brand-new project? |

**mixed vs unseen** uses a similar amount of data, so the difference isolates the effect of a project being unseen.

## How to run

All commands are run from inside this `nlbse24/` folder.

```bash
python3 -m venv .venv && source .venv/bin/activate   # once, from the repo root
pip install -r requirements.txt
cd nlbse24

python -m models.tfidf_logreg            # add --char for word+char n-grams, --strip-tags for the ablation
python -m models.tfidf_svm
python -m models.tfidf_random_forest
python -m models.transformer --quick     # 1-minute setup check
python -m models.transformer             # DistilBERT: 45 runs (3 setups × 5 repos × 3 seeds)

python -m analysis.compare_results       # summary table
python -m analysis.stats                 # confidence intervals + significance tests
python -m analysis.routing               # RQ3: calibration, selective labelling, cascade
python -m analysis.routing_cv            # RQ3 with thresholds/calibration chosen on other repos only
python -m analysis.errors                # confusion matrices, per-class and per-repo F1
python -m analysis.error_examples        # real examples of shared errors
python -m models.tfidf_adapt             # few-label adaptation (~10 min)

# LLM baseline
python -m models.llm --backend ollama    # free local LLM (needs `ollama serve` + `ollama pull llama3.1:8b`; ~45 min)
python -m models.llm --dry-run           # shows the prompt, no model calls
python -m models.llm --limit 10          # pilot on 10 issues per repo
python -m models.llm --shots 3           # few-shot: 3 examples per label (not run)
python -m analysis.cascade_llm           # LR → DistilBERT → LLM cascade

python -m analysis.figures               # results/figures/*.png
```

Or run everything with `./reproduce.sh` (`--fast` skips DistilBERT and takes about 15 minutes; DistilBERT adds about 1.5 hours on an Apple M3 Max GPU). The LLM is not re-run: its predictions are stored in `results/predictions/`.

## Results so far (macro-F1, averaged over 5 repos)

| Model | Within | Mixed | Unseen | Drop (mixed − unseen) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.740 | 0.761 | 0.573 | 0.188 |
| TF-IDF + Linear SVM | 0.755 | 0.774 | 0.590 | 0.184 |
| TF-IDF + Linear SVM (word+char) | **0.781** | 0.775 | 0.567 | 0.208 |
| TF-IDF + Random Forest | 0.698 | 0.711 | 0.517 | 0.194 |
| DistilBERT (3 seeds) | 0.644 | **0.780** | **0.656** | 0.124 |

- Bootstrap 95% confidence intervals are ±0.019 to ±0.025 (`results/stats/confidence_intervals.csv`).
- DistilBERT is significantly better than the best TF-IDF model on unseen projects (+6.6 points, p = 0.001),
  significantly worse within-project (p = 0.001), and statistically tied in the mixed setup (p = 0.58).
- Cost (within-project): TF-IDF trains in 0.05–0.4 s, predicts in 0.07–0.68 ms per issue and is 0.23–1.36 MB;
  DistilBERT trains in 27 s, predicts in 8.9 ms per issue and is 268 MB.

### RQ3: confidence routing (`results/stats/`)

- **Selective labelling** (`selective_accuracy.csv`): auto-labelling only the 50% most confident issues
  raises accuracy on unseen projects from 0.668 to 0.775 for DistilBERT (0.595 to 0.696 for LR); with the
  project seen (mixed), 50% coverage gives 0.898 (DistilBERT) and 0.892 (LR).
- **Cascade** (`cascade.csv`), LR first and DistilBERT for issues where LR's confidence is below a threshold:
  on unseen projects, threshold 0.5 matches DistilBERT (0.657 vs 0.656) while sending 68% of issues to it
  (6.2 vs 9.1 ms per issue). In the mixed setup, threshold 0.6 gives 0.785 vs 0.780 for DistilBERT alone; these thresholds are picked on
  the test set, so see *RQ3 without test-set tuning* below for the leave-one-repo-out result (0.793, p = 0.008).
  Within-project the cascade does not help: LR alone is best.
- **Calibration** (`calibration.csv`): LR is under-confident (mean confidence 0.57 vs accuracy 0.74
  within-project, ECE 0.18), so its raw probabilities should not be read as accuracy estimates.

### Error analysis (`results/stats/`)

- Features are the easiest class in every setup. On unseen projects, bugs are most often mislabelled as
  questions (29% of bugs for both SVM and DistilBERT).
- The largest unseen-project drops for the SVM are tensorflow (0.841 → 0.565), vscode (0.707 → 0.482) and
  react (0.816 → 0.635).
- **Shared errors** (`error_examples.py` → `error_examples.csv`, `shared_errors.csv`): 285 of the 1,497
  unseen-project test issues are wrong *in the same way* for both the SVM and DistilBERT, most often
  bug → question (71). Many of them are clear bug reports: two tensorflow examples even start with the
  template line "Issue type: Bug". The models never saw that project's template vocabulary, which is a
  concrete reason why a few labelled issues from the new project help so much (see few-label adaptation below).

### RQ3 without test-set tuning (`analysis/routing_cv.py`)

`cascade.csv` reports every threshold, so picking its best row tunes the threshold on the test set.
`routing_cv.py` repeats the analysis with every choice made **leave-one-repo-out**: for each test repo,
the temperature (calibration) and the escalation threshold are chosen on the other 4 repos only.

**Calibration** (`calibration_cv.csv`): temperature scaling fixes LR's under-confidence.

| Setup | LR ECE before → after | DistilBERT ECE before → after |
|---|---|---|
| within | 0.171 → 0.025 | 0.142 → 0.054 |
| mixed | 0.173 → 0.042 | 0.038 → 0.029 |
| unseen | 0.116 → 0.032 | 0.089 → 0.029 |

**Cascade LR → DistilBERT, honest thresholds** (`cascade_cv.csv`, `cascade_cv_tests.csv`; calibrated LR confidence):

| Setup | LR alone | DistilBERT alone | Cascade | Sent to DistilBERT | Cost (ms / issue) | Cascade vs best single model |
|---|---|---|---|---|---|---|
| within | 0.740 | 0.644 | 0.739 | 14% | 1.3 | tie with LR (p = 0.88) |
| mixed | 0.761 | 0.780 | **0.793** | 44% | 4.1 (vs 9.1) | **+1.3 points over DistilBERT, p = 0.008** |
| unseen | 0.573 | 0.656 | 0.653 | 74% | 6.8 (vs 9.0) | tie with DistilBERT (p = 0.32) |

- With the project seen, the cascade is **significantly better than either model alone at less than half
  of DistilBERT's cost**. This holds with thresholds chosen on other repos, so it is not a test-set artefact.
- Choosing the threshold on the test set (`cascade_oracle_threshold`) overstates the cascade by only
  0.2–1.0 points (0.2 mixed, 0.7 unseen, 1.0 within), so the earlier `cascade.csv` conclusions stand.
- The honest cascade predictions are saved as `predictions/cascade_lr_distilbert.csv`, so `stats.py` gives them CIs.

### LLM baseline (`models/llm.py`, `analysis/cascade_llm.py`)

An LLM labels each test issue with **no training** (zero-shot): the prompt gives the three label
definitions and the issue (title + body, template comments removed, body cut at 4,000 characters).
We ran **Llama 3.1 8B locally and for free through [Ollama](https://ollama.com)** (`--backend ollama`,
temperature 0, fixed seed, output constrained to the JSON label schema) on an Apple M5 laptop (16 GB).
The model file (`llama3.1:8b` in Ollama) is 4.9 GB, which is the LLM size used in the report.
A 3-shot run was not done.
Its predictions do not depend on the setup, so the same 0.677 appears under within / mixed / unseen.

| | Within | Mixed (seen) | Unseen | Cost per issue |
|---|---|---|---|---|
| Linear SVM (TF-IDF) | 0.755 | 0.774 | 0.590 | 0.07 ms |
| DistilBERT | 0.644 | 0.780 | 0.656 | 9 ms |
| **Llama 3.1 8B, zero-shot** | 0.677 | 0.677 | 0.677 | **1,853 ms** (throughput, 4 in parallel) |

Paired bootstrap (`cascade_llm_tests.csv`):
- **Project seen (mixed): the trained models win clearly.** The LLM is 9.7 points below the SVM and 10.4 below
  DistilBERT (both p = 0.001) while being ~25,000× slower than the SVM. Within one project the SVM still leads
  by 7.8 points (p = 0.001), but DistilBERT (300 training issues) is 3.2 points below the LLM (p = 0.02).
- **Unseen project: the LLM is the best single model**, +8.6 points over the SVM (p = 0.001), but only
  +2.1 over DistilBERT, which is not significant (p = 0.12), at 206× DistilBERT's cost (1,853 vs 9.0 ms per issue).
- The LLM needs no labelled data, so it is the obvious *fallback* for hard issues, not a replacement.

**Three-level cascade LR → DistilBERT → LLM** (`cascade_llm.csv`): each model answers when it is confident,
otherwise passes the issue on; thresholds chosen leave-one-repo-out under a cap on the share of issues
sent to the LLM.

| Setup | LLM budget | Sent to LLM | Macro-F1 | vs DistilBERT alone | vs LLM alone | ms per issue |
|---|---|---|---|---|---|---|
| mixed | 10% | 7% | **0.801** (best of all models) | +2.1, p = 0.001 | +12.5, p = 0.001 | 131 |
| unseen | 30% | 28% | 0.688 | +3.2, p = 0.001 | +1.1, p = 0.29 (tie) | 525 |
| unseen | 50% | 44% | **0.700** | +4.4, p = 0.001 | +2.3, p = 0.012 | 829 |
| within | 30% | 22% | 0.761 | +11.7, p = 0.001 | +8.5, p = 0.001 | 416 |

- **Routing beats the LLM using it on fewer than half of the issues**: on unseen projects the cascade
  matches the LLM with 28% of the LLM calls (3.6× less LLM compute) and beats it with 44%.
- With the project seen, sending just 7% of issues to the LLM gives the best score in the whole study (0.801).
- Within-project, the best single TF-IDF model (SVM word+char, 0.781) is still better than any cascade
  built on plain LR, so there a well-tuned cheap model alone is enough.

### Few labelled issues from a new project (`models/tfidf_adapt.py`, `results/adaptation/`)

Unseen projects lose 12.4–20.8 points, and even 214,875 issues from other projects (`nlbse23/`) only reach
0.649. So how many labelled issues **from the new project itself** close the gap? Start from the unseen
setup (other 4 repos, 1,200 issues) and add k issues from the new project's own training split
(its 300 training issues are the pool; test issues are never used). k = 0 reproduces the unseen
setup exactly and k = 300 (weight 1) reproduces the mixed setup exactly.

Three ways to pick the k issues: **random** (10 seeds), **uncertainty** (active learning: retrain, then
label the 10 issues the model is least sure about, repeat), and **target only** (the k issues and nothing
from other projects). Weight 5 = the new project's issues count 5× in training.

Macro-F1, mean of 5 repos (`summary.csv`):

| k labelled issues from the new project | 0 | 10 | 20 | 50 | 100 | 200 | 300 |
|---|---|---|---|---|---|---|---|
| LR + k random (weight 5) | 0.573 | 0.593 | 0.627 | 0.694 | 0.735 | 0.765 | 0.781 |
| LR + k most uncertain (weight 5) | 0.573 | 0.598 | **0.659** | **0.722** | **0.756** | **0.790** | 0.781 |
| LR, only the k issues | – | 0.346 | 0.421 | 0.585 | 0.657 | 0.721 | 0.740 |
| SVM + k random (weight 5) | 0.590 | 0.621 | 0.648 | 0.706 | 0.740 | 0.764 | 0.772 |
| SVM + k most uncertain (weight 5) | 0.590 | 0.643 | 0.649 | **0.719** | **0.771** | 0.776 | 0.772 |

- **A few labels beat a huge amount of other-project data.** LR with 20 actively chosen labels from the
  new project (0.659) already beats LR trained on 214,875 issues from other projects (0.649), and with 50 (0.722)
  it beats DistilBERT trained on 50,000 (0.705).
- **Active learning roughly halves the labelling effort.** Share of the unseen → mixed gap recovered by LR:
  50 uncertain labels recover 80% (random: 65%), 100 recover 98% (random: 86%).
- **Other-project data still matters when labels are few**: with only the k new-project issues, LR needs
  50 labels just to get back to the unseen level (0.585 vs 0.573).
- Practical recipe for a new project: start with the cross-project model, have a maintainer label the
  ~50–100 issues it is least sure about, retrain (seconds with TF-IDF). That reaches the "project seen" level.
- Caveat: k, the weight and the strategy are compared on the test set; the curves are reported in full
  rather than one tuned point, and all strategies were fixed before running.


### Figures (`analysis/figures.py` → `results/figures/`)

`cost_vs_quality.png` (F1 vs cost, log scale, per setup), `learning_curve.png` (NLBSE'23 1.2k → 214k),
`adaptation.png` (few-label adaptation), `per_repo_drop.png` (seen vs unseen per repo).

## Data augmentation

`src/augment.py` creates labelled copies of training issues; `python -m src.build_augmented` applies it to the
NLBSE'24 training split (the test set is never augmented) and writes `data/augmented/issues_train_aug.csv`
(2 copies per issue, 3,000 rows) and `results/stats/augmentation_summary.csv`. The same method is used for the
NLBSE'23 subset (see `nlbse23/README.md`).

| Step | What it does | Why |
|---|---|---|
| Template dropout | drops template headings ("### Repro steps") and, at random, whole "(automated)" sections | models lean on each project's issue template |
| Project masking | react, vscode, tensorflow, opencv, bitcoin (and short forms) -> `projecttoken` | project names do not transfer to an unseen project |
| Random deletion | deletes each word with probability 0.1 (EDA) | wording variety |
| Random swap | swaps one word pair per 20 words (EDA) | wording variety |

Code, link and project placeholders are never deleted or moved. 98.7% of the copies differ from the original
cleaned text, 68.5% contain a masked project name, and the copies are about 13% shorter (122 vs 141 words).
Labels stay balanced (1,000 per class). Rebuilding gives a byte-identical file.

## Reproducibility

- Seeds: 42 for all models; DistilBERT is also run with seeds 43 and 44; RQ4 random sampling uses 10 seeds.
- DistilBERT hyperparameters are fixed in `models/transformer.py` (3 epochs, lr 2e-5, batch 16,
  max 512 tokens) and were not tuned on the test set.
- Tested with Python 3.14.7, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3, torch 2.14.1,
  transformers 5.19.0 on macOS (Apple M3 Max, MPS). Small numeric differences are possible on other
  hardware for DistilBERT; TF-IDF results are deterministic. Versions are pinned in `requirements.txt`.
- The routing-CV, adaptation, LLM, error-example and figure results (added 10 Nov 2026) were produced with
  Python 3.9.6, pandas 2.3.3, scikit-learn 1.6.1, numpy 2.0.2, matplotlib 3.9.4, and Ollama 0.40.15 with
  `llama3.1:8b` on an Apple M5 (16 GB). As a check, `analysis.stats` re-run in that
  environment reproduced the committed confidence intervals and paired tests exactly, and the adaptation
  run reproduces the committed unseen (k = 0) and mixed (k = 300) scores.
- A fresh clone running `./reproduce.sh --fast` in both folders reproduced the committed TF-IDF and
  DistilBERT result files exactly (timing columns aside), and `python -m src.build_subset` rebuilt the
  NLBSE'23 subset byte-for-byte (SHA-256 `ec142389…`).
