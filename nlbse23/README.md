# NLBSE'23 extension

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
3. ~~Learning curve~~ (done): train each model on 1.2k, 5k, 20k and 50k issues and test on the NLBSE'24 test set.
   The 1.2k run has the same size as the NLBSE'24 unseen setup, so it separates the effect of
   *more projects* from the effect of *more data*.
4. Models: TF-IDF (LR, SVM, RF) and DistilBERT, using the same cleaning as `nlbse24/`.

## Folder structure

```
nlbse23/
├── data/
│   ├── README.md                 how the subset was built + download instructions
│   ├── nlbse23_subset_50k.csv.gz the training subset (committed)
│   ├── nlbse23_subset_50k_aug.csv.gz augmented copies of the subset (committed)
│   └── raw/                      original NLBSE'23 files (git-ignored, ~1.8 GB)
├── src/
│   ├── build_subset.py           builds the subset from the raw data
│   ├── common.py                 loads training sizes + NLBSE'24 test set, reusing nlbse24 cleaning
│   ├── check_quality.py          data-quality comparison with NLBSE'24
│   └── build_augmented.py        augments the subset (same method as nlbse24)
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

## Data augmentation

`python -m src.build_augmented` applies the same method as the main study (`nlbse24/src/augment.py`:
template dropout, project masking, random word deletion and swap; see `nlbse24/README.md`) to the
50k subset, 2 copies per issue (100,000 rows, about 30 s). The sizes are nested, so
`load_train_augmented(n)` in `src/common.py` returns the copies of exactly the issues in `load_train(n)`:

| Training size | Augmented copies | Mean words, original → augmented |
|---|---|---|
| 1.2k | 2,400 | 92 → 82 |
| 5k | 10,000 | 94 → 83 |
| 20k | 40,000 | 95 → 84 |
| 50k | 100,000 | 93 → 82 |

Labels stay balanced. Only 0.2% of copies contain a masked project name, since the NLBSE'24 projects
were already filtered out of the subset. The NLBSE'24 test set is never augmented. The models have
**not** been retrained on the augmented data yet, so all results below are without augmentation.

## Results (macro-F1 on the NLBSE'24 test set, averaged over the 5 repos)

| Model | NLBSE'24 unseen (1.2k, 4 repos) | NLBSE'23 1.2k | 5k | 20k | 50k | NLBSE'24 mixed (project seen) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.573 | 0.595 | 0.587 | 0.622 | 0.622 | 0.761 |
| Linear SVM | 0.590 | 0.597 | 0.586 | 0.620 | 0.625 | 0.774 |
| Random Forest | 0.517 | 0.519 | 0.534 | 0.567 | 0.585 | 0.711 |
| DistilBERT (mean of 3 seeds) | 0.656 | 0.668 | 0.696 | 0.710 | 0.705 | 0.780 |

DistilBERT seed spread is small (std 0.017 at 1.2k, 0.004 at 5k–50k).

- **Same size, more projects: no significant gain.** At 1,200 issues, NLBSE'23 is +0.2 to +2.2 points
  over NLBSE'24 unseen, but none of the differences is significant (p = 0.16 to 0.82; DistilBERT
  +1.2 points, p = 0.30).
- **More data helps significantly**: at 20k–50k issues every model gains 3.5–6.8 points over the NLBSE'24
  unseen setup (p ≤ 0.04). DistilBERT already gains 4.0 points at 5k and peaks at 0.710 with 20k
  (+5.4, p = 0.001). Linear models and DistilBERT flatten out after 20k; Random Forest is still improving at 50k.
- **Still far from having seen the project**: even 50k issues from other projects stay 14–15 points below
  the NLBSE'24 mixed setup for TF-IDF, and 7–8 points below for DistilBERT, where the model has seen
  issues from the test project. DistilBERT keeps a clear lead over TF-IDF (+8 to +9 points at 20k–50k).
- Cost at 50k: LR/SVM train in seconds and are ~17 MB; Random Forest is ~337 MB. DistilBERT is ~268 MB,
  predicts in ~8 ms per issue and takes ~67 min to train on 50k issues (28 min on 20k) on an M3 Max (MPS).

### Beyond 50k: 100k and 214k issues (`models/tfidf_large.py`, `results/large/`)

The linear models flatten out between 20k and 50k. Is that the limit, or does more data still help? We
extended the learning curve to 100k and to 214,875 issues (the largest balanced subset: limited by the
number of questions). Each run is compared with the same model at 50k by a paired bootstrap on the same test issues.

| Model | 50k | 100k | 214k | 214k − 50k (95% CI) | Train time at 214k | Size at 214k |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.622 | 0.643 | **0.649** | +2.7 points (+1.3 to +4.1), p = 0.001 | 80 s | 60 MB |
| Linear SVM | 0.625 | 0.647 | 0.648 | +2.2 points (+0.4 to +3.9), p = 0.012 | 20 s | 60 MB |

- **More data still helps, but with strongly diminishing returns**: quadrupling the data (50k → 214k) adds
  about 2–3 points, and almost all of that gain comes from 50k → 100k.
- Even at 214k, TF-IDF stays about 12.5 points below the NLBSE'24 mixed setup (0.761–0.774), where the model
  has seen 300 issues *from the test project*. A few hundred in-project issues are worth more than
  ~200,000 issues from other projects (see `nlbse24/` few-label adaptation for how few are needed).
- DistilBERT at 50k (0.705) is still above TF-IDF at 214k (0.649).
- **Not run: the full imbalanced pool** (1,129,577 issues, `--full`). Word-bigram TF-IDF on 1.1M issues needs
  about 16 GB of RAM, which is the total memory of our machines. Given the flat 100k → 214k curve, we expect
  little gain; the script supports it (`python -m models.tfidf_large --full`) for a larger machine.

To rebuild the larger subsets (not committed: 433 MB for the full pool):

```bash
python -m src.build_subset --size 100000
python -m src.build_subset --size 214875
python -m models.tfidf_large
```
