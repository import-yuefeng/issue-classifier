"""
Builds the balanced NLBSE'23 training subset used by the nlbse23/ experiments.

Run from the nlbse23/ folder after downloading the raw data (see data/README.md):
    python -m src.build_subset                 # the committed 50k subset
    python -m src.build_subset --size 200000   # larger balanced subset -> data/nlbse23_subset_200k.csv.gz
    python -m src.build_subset --all           # every remaining issue, NOT balanced -> data/nlbse23_full.csv.gz

Steps (all deterministic, seed 42):
  1. keep only bug / feature / question (drop documentation)
  2. drop issues that mention any NLBSE'24 test project (react, vscode, tensorflow,
     opencv, bitcoin), so those projects stay unseen. NLBSE'23 has no repo column,
     so this text filter is the only way to exclude them.
  3. keep one version of issues stored more than once (dropping those with
     conflicting labels), drop exact duplicates, and drop any issue whose
     (title, body) is also in NLBSE'24
  4. sample SUBSET_SIZE / 3 issues per label and shuffle

The rows are shuffled, so taking the first n issues of each label gives smaller
nested subsets (e.g. 1.2k is contained in 5k, which is contained in 50k).
"""
import argparse
import os
import re

import pandas as pd

SEED = 42
SUBSET_SIZE = 50_000
LABELS = ["bug", "feature", "question"]

RAW_FILE = "data/raw/nlbse23-issue-classification-train.csv"
NLBSE24_DIR = "../nlbse24/data/"
OUT_FILE = "data/nlbse23_subset_50k.csv.gz"

# Any mention of an NLBSE'24 project, matched on lower-cased title + body
TEST_PROJECTS = {
    "react": r"\breact\b|reactjs|react-dom|react devtools",
    "vscode": r"vscode|vs code|visual studio code",
    "tensorflow": r"tensorflow|\btf\.",
    "opencv": r"opencv|\bcv2\b",
    "bitcoin": r"bitcoin",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=SUBSET_SIZE, help="balanced subset size")
    ap.add_argument("--all", action="store_true", help="keep every issue after filtering (imbalanced)")
    args = ap.parse_args()

    df = pd.read_csv(RAW_FILE, usecols=["id", "labels", "title", "body"], dtype={"title": str, "body": str})
    df = df.rename(columns={"labels": "label"}).fillna({"title": "", "body": ""})
    print(f"raw: {len(df):,} issues")

    df = df[df.label.isin(LABELS)]
    print(f"bug/feature/question only: {len(df):,}")

    text = (df.title + " " + df.body).str.lower()
    mentions = text.str.contains("|".join(TEST_PROJECTS.values()), regex=True)
    df = df[~mentions]
    print(f"without NLBSE'24 project mentions: {len(df):,}")

    # The raw file can hold several edited versions of one issue (same id):
    # drop ids whose versions disagree on the label, keep one version of the rest
    conflicting = df.groupby("id").label.transform("nunique") > 1
    df = df[~conflicting].drop_duplicates(subset="id", keep="last")
    df = df.drop_duplicates(subset=["title", "body"])
    nlbse24 = pd.concat(pd.read_csv(os.path.join(NLBSE24_DIR, f"issues_{s}.csv")) for s in ("train", "test"))
    seen = set(zip(nlbse24.title.fillna(""), nlbse24.body.fillna("")))
    df = df[[pair not in seen for pair in zip(df.title, df.body)]]
    print(f"after removing duplicates: {len(df):,}")

    counts = df.label.value_counts()
    print(f"per label: {counts.to_dict()} (largest balanced subset: {counts.min() * len(LABELS):,})")

    if args.all:
        out_file = "data/nlbse23_full.csv.gz"
        subset = df.sample(frac=1, random_state=SEED)
    else:
        if args.size == SUBSET_SIZE:
            out_file = OUT_FILE
        else:
            out_file = f"data/nlbse23_subset_{args.size // 1000}k.csv.gz"
        per_label = args.size // len(LABELS) + 1           # 16,667 each -> 50,001, trimmed below
        if per_label > counts.min():
            raise SystemExit(f"--size {args.size:,} needs {per_label:,} per label, only {counts.min():,} {counts.idxmin()} issues")
        if args.size == SUBSET_SIZE:
            subset = (df.groupby("label").sample(per_label, random_state=SEED)
                        .sample(frac=1, random_state=SEED)
                        .head(SUBSET_SIZE))
        else:
            # Larger subsets = the committed 50k + extra issues taken in a fixed shuffled order,
            # so 50k is contained in 100k, which is contained in every larger subset
            base = pd.read_csv(OUT_FILE, dtype={"title": str, "body": str}).fillna({"title": "", "body": ""})
            rest = df[~df.id.isin(base.id)].sample(frac=1, random_state=SEED)
            need = (per_label - base.label.value_counts()).to_dict()
            extra = pd.concat(rest[rest.label == l].head(need[l]) for l in LABELS)
            # trim before shuffling, so only the last extras are dropped and nesting holds
            subset = pd.concat([base, extra]).groupby("label").head(-(-args.size // len(LABELS)))
            subset = subset.iloc[:args.size].sample(frac=1, random_state=SEED)
    subset[["id", "label", "title", "body"]].to_csv(out_file, index=False,
                                                    compression={"method": "gzip", "mtime": 0})  # byte-identical rebuilds
    print(f"saved {len(subset):,} issues to {out_file}: {subset.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
