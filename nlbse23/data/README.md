# Dataset

## `nlbse23_subset_50k.csv.gz` (committed)

A balanced 50,000-issue training subset of the NLBSE'23 issue report classification dataset
(Kallis et al., 2023): 16,667 bug, 16,667 feature, 16,666 question.

- Columns: `id` (GitHub issue id), `label`, `title`, `body`. pandas reads the `.gz` directly.
- Built by `src/build_subset.py` (seed 42). Rebuilding gives a byte-identical file
  (SHA-256 `ec142389ea923ed857ed0a69b923a7ac5daa2bca0e143c8663310208476cc7fa`).
- Rows are shuffled, so the first *n* issues of each label form smaller nested subsets.

How it was filtered from the 1,275,881 raw training issues:

| Step | Issues left |
|---|---|
| Raw NLBSE'23 training file | 1,275,881 |
| Keep bug / feature / question (drop documentation) | 1,219,215 |
| Drop issues mentioning an NLBSE'24 project (react, vscode, tensorflow, opencv, bitcoin) | 1,182,741 |
| Drop repeated versions of the same issue, exact duplicates, and copies of NLBSE'24 issues | 1,129,577 |
| Balanced random sample | **50,000** |

Notes:
- NLBSE'23 has **no repository column**, so the NLBSE'24 projects are excluded by a text filter
  (any mention in the title or body), and issues per repository cannot be capped.
- Some issues appear in the raw file several times (once per edit); we keep one version and drop
  the 346 issues whose versions have conflicting labels.
- NLBSE'23 issues are shorter than NLBSE'24 ones (median 546 vs 1,159 characters of title + body).

## Preprocessing

**Text cleaning is identical to the main study.** `src/common.py` imports `clean()` and the test loader
directly from `nlbse24/src/common.py`, so NLBSE'23 training text and NLBSE'24 test text go through exactly
the same steps (title + body, code blocks to `codetoken`, links to `urltoken`, template comments and
markdown removed, whitespace normalised, lowercased).

**No extra filtering beyond the steps above**, because after cleaning the subset is as clean as the
NLBSE'24 test set (`python -m src.check_quality`):

| Check (after cleaning) | NLBSE'23 subset | NLBSE'24 test |
|---|---|---|
| Median words per issue | 64 | 107 |
| Under 5 words | 0.56% | 0.20% |
| Mostly non-Latin script (e.g. Chinese) | 0.10% | 0.07% |
| Label written in the text (e.g. "type: feature request") | 0.08% | 0.07% |

Removing these few issues would make the training data *less* like the test data, so they are kept.
A keyword check for bot-generated issues was also tried, but most matches were real issues *about*
bots (e.g. "Setup dependabot"), and there were fewer than 50, so no bot filter is applied.

**Training sizes:** `load_train(n)` returns the first *n* issues of the shuffled subset, balanced
across labels, for n = 1,200 / 5,000 / 20,000 / 50,000. Each smaller set is contained in the larger ones.

## Raw data (not committed)

About 1.8 GB uncompressed, too large for GitHub. To rebuild the subset, download into `data/raw/`:

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-train.csv.tar.gz
tar -xzf nlbse23-issue-classification-train.csv.tar.gz
cd ../.. && python -m src.build_subset
```

Source: https://github.com/nlbse2023/issue-report-classification. Only the training file is used;
models are tested on the NLBSE'24 test set (`../nlbse24/data/issues_test.csv`).
