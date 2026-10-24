# NLBSE'23 extension (in progress)

**Question:** does training on issues from many more projects improve accuracy on a project the
model has never seen (RQ2)?

The NLBSE'24 unseen setup trains on only 4 projects. Here we train on a balanced subset of up to
50,000 issues from the NLBSE'23 dataset (1.3 million issues from many repositories) and test on the same NLBSE'24 test set
as the main study, so scores are directly comparable.

## Data

`data/nlbse23_subset_50k.csv.gz`: 50,000 balanced issues with every NLBSE'24 project filtered out.
See [data/README.md](data/README.md) for how it was built and how to rebuild it.

## Plan

1. ~~Build the subset~~ (done: `python -m src.build_subset`)
2. ~~Preprocessing~~ (done: same cleaning as `nlbse24/`; no extra filtering needed, see `data/README.md`)
3. Learning curve (TF-IDF done, DistilBERT running): train each model on 1.2k, 5k, 20k and 50k issues and test on the NLBSE'24 test set.
   The 1.2k run has the same size as the NLBSE'24 unseen setup, so it separates the effect of
   *more projects* from the effect of *more data*.
4. Models: TF-IDF (LR, SVM, RF) and DistilBERT, using the same cleaning as `nlbse24/`.

## Folder structure

```
nlbse23/
├── data/
│   ├── README.md                 how the subset was built + download instructions
│   ├── nlbse23_subset_50k.csv.gz the training subset (committed)
│   └── raw/                      original NLBSE'23 files (git-ignored, ~1.8 GB)
├── src/
│   ├── build_subset.py           builds the subset from the raw data
│   ├── common.py                 loads training sizes + NLBSE'24 test set, reusing nlbse24 cleaning
│   └── check_quality.py          data-quality comparison with NLBSE'24
├── reproduce.sh                  runs everything in order (--fast skips DistilBERT)
├── models/                       tfidf_logreg.py, tfidf_svm.py, tfidf_random_forest.py, transformer.py
├── analysis/
│   └── compare_with_nlbse24.py   paired bootstrap vs the NLBSE'24 unseen setup
└── results/
    ├── scores/                   one row per model × training size × test repo
    ├── predictions/              one row per test issue (with train_size column)
    └── stats/vs_nlbse24_unseen.csv
```

All commands are run from inside this `nlbse23/` folder:

```bash
python -m models.tfidf_svm               # also tfidf_logreg, tfidf_random_forest (RF takes ~2.5 min)
python -m models.transformer             # DistilBERT, 4 sizes × 3 seeds (~5 h); resumes if stopped
python -m analysis.compare_with_nlbse24
```

## Results so far: TF-IDF (macro-F1 on the NLBSE'24 test set, averaged over the 5 repos)

| Model | NLBSE'24 unseen (1.2k, 4 repos) | NLBSE'23 1.2k | 5k | 20k | 50k | NLBSE'24 mixed (project seen) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.573 | 0.595 | 0.587 | 0.622 | 0.622 | 0.761 |
| Linear SVM | 0.590 | 0.597 | 0.586 | 0.620 | 0.625 | 0.774 |
| Random Forest | 0.517 | 0.519 | 0.534 | 0.567 | 0.585 | 0.711 |

- **Same size, more projects: no significant gain.** At 1,200 issues, NLBSE'23 is +0.2 to +2.2 points
  over NLBSE'24 unseen, but none of the differences is significant (p = 0.16 to 0.82).
- **More data helps significantly**: at 20k–50k issues every model gains 3.5–6.8 points over the NLBSE'24
  unseen setup (p ≤ 0.04). Linear models flatten out after 20k; Random Forest is still improving at 50k.
- **Still far from having seen the project**: even 50k issues from other projects stay 14–15 points below
  the NLBSE'24 mixed setup, where the model has seen issues from the test project.
- Cost at 50k: LR/SVM train in seconds and are ~17 MB; Random Forest is ~337 MB.
