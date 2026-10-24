# NLBSE'23 extension (in progress)

**Question:** does training on issues from many more projects improve accuracy on a project the
model has never seen (RQ2)?

The NLBSE'24 unseen setup trains on only 4 projects. Here we train on a balanced subset of up to
50,000 issues from the NLBSE'23 dataset (thousands of repos) and test on the same NLBSE'24 test set
as the main study, so scores are directly comparable.

## Plan

1. Build the subset (`data/`):
   - keep only bug / feature / question
   - remove every issue from the 5 NLBSE'24 repos (react, vscode, tensorflow, bitcoin, opencv)
     and any duplicate of an NLBSE'24 test issue, so the test projects stay unseen
   - balance the labels and cap issues per repo so no project dominates
   - sample with seed 42 and save the list of issue ids so the subset can be rebuilt exactly
2. Learning curve: train each model on 1.2k, 5k, 20k and 50k issues.
   The 1.2k run has the same size as the NLBSE'24 unseen setup, so it separates the effect of
   *more projects* from the effect of *more data*.
3. Models: TF-IDF (LR, SVM, RF), DistilBERT, RoBERTa, using the same cleaning as `nlbse24/`.

## Folder structure (planned)

```
nlbse23/
├── data/        download instructions and subset ids (raw data is not committed: too large)
├── src/         subset building and data loading
├── models/      training scripts
└── results/     scores/ and predictions/, same format as nlbse24/
```
