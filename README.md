# GitHub Issue Classification: Lightweight Models vs LLMs Across Unseen Projects

CS6501 Machine Learning research project (University of Limerick) by Dhruv, Tom and Snehal.

**Research question:** can lightweight NLP models classify GitHub issues (bug / feature / question)
as well as LLMs at a fraction of the cost, and does that hold on projects they have never seen?

- **RQ1 – Quality vs cost:** how do TF-IDF models, DistilBERT and LLMs compare on F1, speed and size?
- **RQ2 – Unseen projects:** how much worse is each model on a project it was not trained on?
- **RQ3 – Confidence routing:** can confident predictions be auto-labelled and uncertain ones sent to a human or LLM? *(in progress)*

## Folder structure

```
issue-classifier/
├── README.md
├── requirements.txt
├── reproduce.sh              runs every experiment in order
├── data/                     NLBSE'24 dataset (do not edit; see data/README.md)
├── src/
│   └── common.py             shared code: loading, cleaning, test setups, metrics
├── models/                   one script per model (run these)
│   ├── tfidf_logreg.py       TF-IDF + Logistic Regression
│   ├── tfidf_svm.py          TF-IDF + Linear SVM
│   ├── tfidf_random_forest.py  TF-IDF + Random Forest
│   └── transformer.py        fine-tuned DistilBERT (or RoBERTa)
├── analysis/
│   ├── compare_results.py    one summary table of all models
│   └── stats.py              bootstrap 95% CIs and paired significance tests
└── results/
    ├── scores/               one row per experiment (model × setup × repo [× seed])
    ├── predictions/          one row per test issue: true label, prediction, probabilities
    ├── stats/                confidence_intervals.csv, paired_tests.csv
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

All commands are run from the repo root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m models.tfidf_logreg            # add --char for word+char n-grams, --strip-tags for the ablation
python -m models.tfidf_svm
python -m models.tfidf_random_forest
python -m models.transformer --quick     # 1-minute setup check
python -m models.transformer             # DistilBERT: 45 runs (3 setups × 5 repos × 3 seeds)
python -m models.transformer --model roberta-base

python -m analysis.compare_results       # summary table
python -m analysis.stats                 # confidence intervals + significance tests
```

Or run everything with `./reproduce.sh` (TF-IDF takes seconds; DistilBERT about 1.5 hours on an Apple M3 Max GPU).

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

## Reproducibility

- Seeds: 42 for all models; DistilBERT is also run with seeds 43 and 44.
- DistilBERT hyperparameters are fixed in `models/transformer.py` (3 epochs, lr 2e-5, batch 16,
  max 512 tokens) and were not tuned on the test set.
- Tested with Python 3.14.7, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3, torch 2.14.1,
  transformers 5.19.0 on macOS (Apple M3 Max, MPS). Small numeric differences are possible on other
  hardware for DistilBERT; TF-IDF results are deterministic.
