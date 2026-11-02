"""
Builds augmented copies of the NLBSE'23 training subset with the same method as nlbse24/
(nlbse24/src/augment.py), 2 copies per issue. The subset sizes are nested, so the full 50k is
augmented once and load_train_augmented(n) picks the copies of the issues in load_train(n).
The NLBSE'24 test set is never augmented.

    python -m src.build_augmented

Output: data/nlbse23_subset_50k_aug.csv.gz (id, copy, label, augmented text) and
results/stats/augmentation_summary.csv (one row per training size).
"""
import importlib.util
import os

import pandas as pd

from src.common import AUG_FILE, NLBSE24_DIR, RESULTS_DIR, SIZES, SUBSET_FILE, clean, load_train, load_train_augmented

N_COPIES = 2

# Load nlbse24/src/augment.py under its own name (both folders have a "src" package)
_spec = importlib.util.spec_from_file_location("nlbse24_augment", os.path.join(NLBSE24_DIR, "src", "augment.py"))
augment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(augment)


def main():
    subset = pd.read_csv(SUBSET_FILE, dtype={"title": str, "body": str}).fillna({"title": "", "body": ""})
    print(f"augmenting {len(subset):,} issues x {N_COPIES} copies...", flush=True)
    aug = augment.augment_frame(subset[["id", "label", "title", "body"]], clean, N_COPIES)
    aug[["id", "copy", "label", "text"]].to_csv(AUG_FILE, index=False,
                                                compression={"method": "gzip", "mtime": 0})  # byte-identical rebuilds
    print(f"saved {len(aug):,} augmented issues to {os.path.relpath(AUG_FILE)}")

    rows = []
    for n in SIZES:
        orig, a = load_train(n), load_train_augmented(n)
        rows.append({"train_size": n, "augmented_issues": len(a),
                     "label_counts": a.label.value_counts().sort_index().to_dict(),
                     "mean_words_original": round(orig.text.str.split().str.len().mean(), 1),
                     "mean_words_augmented": round(a.text.str.split().str.len().mean(), 1),
                     "masked_share": round(a.text.str.contains("projecttoken").mean(), 3)})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(RESULTS_DIR, "stats"), exist_ok=True)
    df.to_csv(os.path.join(RESULTS_DIR, "stats", "augmentation_summary.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
