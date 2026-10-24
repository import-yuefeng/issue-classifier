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
3. Learning curve: train each model on 1.2k, 5k, 20k and 50k issues and test on the NLBSE'24 test set.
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
├── models/                       training scripts (next)
└── results/                      scores/ and predictions/, same format as nlbse24/ (next)
```

All commands are run from inside this `nlbse23/` folder.
