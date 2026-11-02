"""
Builds augmented copies of the NLBSE'24 TRAINING issues (the test set is never augmented).
Uses src/augment.py; 2 copies per issue, so 1,500 originals give 3,000 augmented issues.

    python -m src.build_augmented

Output: data/augmented/issues_train_aug.csv (row = position in issues_train.csv, copy, repo,
label, augmented text) and results/stats/augmentation_summary.csv.
"""
import os

import pandas as pd

from src.augment import augment_frame
from src.common import DATA_DIR, STATS_DIR, clean

N_COPIES = 2
OUT_DIR = os.path.join(DATA_DIR, "augmented")
OUT_FILE = os.path.join(OUT_DIR, "issues_train_aug.csv")


def summary(dataset, orig_text, aug):
    """How much the augmented copies differ from the cleaned originals."""
    orig = pd.Series(orig_text).reindex(aug.row).values
    words_orig = pd.Series(orig).str.split().str.len()
    words_aug = aug.text.str.split().str.len().values
    return {"dataset": dataset, "original_issues": len(orig_text), "augmented_issues": len(aug),
            "copies_per_issue": aug["copy"].nunique(),
            "label_counts": aug.label.value_counts().sort_index().to_dict(),
            "mean_words_original": round(words_orig.mean(), 1),
            "mean_words_augmented": round(words_aug.mean(), 1),
            "changed_share": round((aug.text.values != orig).mean(), 3),
            "masked_share": round(aug.text.str.contains("projecttoken").mean(), 3)}


def main():
    train = pd.read_csv(os.path.join(DATA_DIR, "issues_train.csv")).fillna({"title": "", "body": ""})
    train["row"] = range(len(train))
    aug = augment_frame(train[["row", "repo", "label", "title", "body"]], clean, N_COPIES)
    aug = aug[["row", "copy", "repo", "label", "text"]]

    os.makedirs(OUT_DIR, exist_ok=True)
    aug.to_csv(OUT_FILE, index=False)
    print(f"saved {len(aug):,} augmented issues to {OUT_FILE}")

    orig_text = [clean(t, b) for t, b in zip(train.title, train.body)]
    row = summary("NLBSE'24 train", orig_text, aug)
    os.makedirs(STATS_DIR, exist_ok=True)
    pd.DataFrame([row]).to_csv(os.path.join(STATS_DIR, "augmentation_summary.csv"), index=False)
    for k, v in row.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
