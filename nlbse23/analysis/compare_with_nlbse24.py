"""
Compares TF-IDF models trained on NLBSE'23 (each training size) with the same models in the
NLBSE'24 unseen setup (trained on the other 4 repos, 1,200 issues), on the same test issues.
Paired bootstrap stratified by repo, macro-F1 averaged over the 5 repos, as in nlbse24/analysis/stats.py.

    python -m analysis.compare_with_nlbse24
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common import RESULTS_DIR, SEED, SIZES

N_BOOT = int(os.environ.get("N_BOOT", 1000))
NLBSE24_RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "nlbse24", "results")
MODELS = {"logistic_regression": "Logistic Regression", "linear_svm": "Linear SVM", "random_forest": "Random Forest"}


def macro_f1(df):
    return np.mean([f1_score(g.label, g.pred, average="macro") for _, g in df.groupby("repo")])


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for key, name in MODELS.items():
        ref = pd.read_csv(os.path.join(NLBSE24_RESULTS, "predictions", f"tfidf_{key}.csv"))
        ref = ref[ref.setup == "unseen"].reset_index(drop=True)
        mixed = pd.read_csv(os.path.join(NLBSE24_RESULTS, "scores", f"tfidf_{key}.csv")).query("setup == 'mixed'").macro_f1.mean()
        new = pd.read_csv(os.path.join(RESULTS_DIR, "predictions", f"tfidf_{key}.csv"))
        by_repo = [np.flatnonzero(ref.repo.values == r) for r in sorted(ref.repo.unique())]
        for n in SIZES:
            d = new[new.train_size == n].sort_values("repo", kind="stable").reset_index(drop=True)
            assert (d.label.values == ref.label.values).all(), "test issues are not aligned"
            diffs = []
            for _ in range(N_BOOT):
                i = np.concatenate([rng.choice(ix, len(ix)) for ix in by_repo])
                diffs.append(macro_f1(d.iloc[i]) - macro_f1(ref.iloc[i]))
            diffs = np.array(diffs)
            rows.append({"model": name, "train_size": n,
                         "nlbse23_f1": macro_f1(d), "nlbse24_unseen_f1": macro_f1(ref), "nlbse24_mixed_f1": mixed,
                         "diff_vs_unseen": macro_f1(d) - macro_f1(ref),
                         "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
                         "p_value": max(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1 / N_BOOT)})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(RESULTS_DIR, "stats"), exist_ok=True)
    out = os.path.join(RESULTS_DIR, "stats", "vs_nlbse24_unseen.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 160)
    print(df.round(3).to_string(index=False))
    print(f"\nSaved to {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
