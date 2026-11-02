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
│   └── transformer.py        fine-tuned DistilBERT
├── analysis/
│   ├── compare_results.py    one summary table of all models
│   ├── stats.py              bootstrap 95% CIs and paired significance tests
│   ├── routing.py            RQ3: calibration (ECE), selective labelling, LR→DistilBERT cascade
│   └── errors.py             confusion matrices, per-class and per-repo F1
└── results/
    ├── scores/               one row per experiment (model × setup × repo [× seed])
    ├── predictions/          one row per test issue: true label, prediction, probabilities
    ├── stats/                confidence intervals, paired tests, routing (RQ3) and error-analysis tables
    └── ablations/strip_tags/ same experiments with "[...]" title tags removed
```

## Data

[NLBSE'24 Issue Report Classification](https://github.com/nlbse2024/issue-report-classification):
3,000 issues from 5 repos (react, vscode, tensorflow, bitcoin, opencv), perfectly balanced
(100 issues per label per repo in both train and test). We keep the **official 50/50 split** so our
results are comparable with published work. 3 test issues that also appear in the training set are
removed, leaving 1,497 test issues.

**Cleaning** (`src/common.py`, identical for every model): title + body joined; code blocks → `codetoken`;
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
python -m analysis.errors                # confusion matrices, per-class and per-repo F1
```

Or run everything with `./reproduce.sh` (`--fast` TF-IDF + analysis takes about 5 minutes; DistilBERT about 1.5 hours on an Apple M3 Max GPU).

## Results so far (macro-F1, averaged over 5 repos)

| Model | Within | Mixed | Unseen | Drop (mixed − unseen) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.740 | 0.761 | 0.573 | 0.188 |
| TF-IDF + Linear SVM | 0.755 | 0.774 | 0.590 | 0.184 |
| TF-IDF + Linear SVM (word+char) | **0.781** | 0.775 | 0.567 | 0.208 |
| TF-IDF + Random Forest | 0.698 | 0.711 | 0.517 | 0.194 |
| DistilBERT (3 seeds) | 0.644 | **0.780** | **0.656** | 0.124 |

- Bootstrap 95% confidence intervals are about ±0.02 (`results/stats/confidence_intervals.csv`).
- DistilBERT is significantly better than the best TF-IDF model on unseen projects (+6.6 points, p < 0.001),
  significantly worse within-project (p < 0.001), and statistically tied in the mixed setup (p = 0.58).
- Cost (within-project): TF-IDF trains in < 0.5 s, predicts in < 1 ms per issue and is < 1.5 MB;
  DistilBERT trains in ~27 s, predicts in 8.9 ms per issue and is 268 MB.

### RQ3: confidence routing (`results/stats/`)

- **Selective labelling** (`selective_accuracy.csv`): auto-labelling only the 50% most confident issues
  raises accuracy on unseen projects from 0.668 to 0.775 for DistilBERT (0.595 to 0.696 for LR); with the
  project seen (mixed), 50% coverage gives 0.898 (DistilBERT) and 0.892 (LR).
- **Cascade** (`cascade.csv`), LR first and DistilBERT for issues where LR's confidence is below a threshold:
  on unseen projects, threshold 0.5 matches DistilBERT (0.657 vs 0.656) while sending 68% of issues to it
  (6.2 vs 9.1 ms per issue). In the mixed setup, threshold 0.6 beats both models alone (0.785 vs 0.780 and 0.761).
  Within-project the cascade does not help: LR alone is best.
- **Calibration** (`calibration.csv`): LR is under-confident (mean confidence 0.57 vs accuracy 0.74
  within-project, ECE 0.18), so its raw probabilities should not be read as accuracy estimates.

### Error analysis (`results/stats/`)

- Features are the easiest class in every setup. On unseen projects, bugs are most often mislabelled as
  questions (29% of bugs for both SVM and DistilBERT).
- The largest unseen-project drops for the SVM are tensorflow (0.841 → 0.565), vscode (0.707 → 0.482) and
  react (0.816 → 0.635).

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

The models have **not** been retrained on the augmented data yet, so all results above are without augmentation.

## Reproducibility

- Seeds: 42 for all models; DistilBERT is also run with seeds 43 and 44.
- DistilBERT hyperparameters are fixed in `models/transformer.py` (3 epochs, lr 2e-5, batch 16,
  max 512 tokens) and were not tuned on the test set.
- Tested with Python 3.14.7, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3, torch 2.14.1,
  transformers 5.19.0 on macOS (Apple M3 Max, MPS). Small numeric differences are possible on other
  hardware for DistilBERT; TF-IDF results are deterministic. Versions are pinned in `requirements.txt`.
- Checked on 25 Oct 2026: a fresh clone running `./reproduce.sh --fast` in both folders reproduced every
  committed result file exactly (timing columns aside), and `python -m src.build_subset` rebuilt the
  NLBSE'23 subset byte-for-byte (SHA-256 `ec142389…`).
