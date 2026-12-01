# Compares training on NLBSE'23 with the NLBSE'24 unseen setup, on the same test issues (paired bootstrap).

import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common import RESULTS_DIR, SEED, SIZES

# Number of bootstrap repeats and where the NLBSE'24 results are.
N_BOOT = int(os.environ.get("N_BOOT", 1000))
NLBSE24_RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "nlbse24", "results")
MODELS = {"tfidf_logistic_regression": "Logistic Regression", "tfidf_linear_svm": "Linear SVM",
          "tfidf_random_forest": "Random Forest", "transformer_distilbert": "DistilBERT"}


# Load predictions (seed 0 if the model has no seeds).
def load(path):
    df = pd.read_csv(path)
    return df.assign(seed=0) if "seed" not in df else df


# Split the predictions by seed, in a fixed order.
def by_seed(df):
    return [g.sort_values("repo", kind="stable").reset_index(drop=True) for _, g in df.groupby("seed")]


# Macro-F1 averaged over projects and seeds.
def macro_f1(frames, idx=None):
    scores = []
    for d in frames:
        d = d if idx is None else d.iloc[idx]
        scores.append(np.mean([f1_score(g.label, g.pred, average="macro") for _, g in d.groupby("repo")]))
    return np.mean(scores)


# For each model and training size: the score, the difference from NLBSE'24 unseen, its 95% interval and p-value.
def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for key, name in MODELS.items():
        new_path = os.path.join(RESULTS_DIR, "predictions", f"{key}.csv")
        if not os.path.exists(new_path):
            continue
        # NLBSE'24 unseen predictions and the mixed (project seen) score, for reference.
        ref = by_seed(load(os.path.join(NLBSE24_RESULTS, "predictions", f"{key}.csv")).query("setup == 'unseen'"))
        mixed = pd.read_csv(os.path.join(NLBSE24_RESULTS, "scores", f"{key}.csv")).query("setup == 'mixed'")
        mixed = mixed.groupby("seed").macro_f1.mean().mean() if "seed" in mixed else mixed.macro_f1.mean()
        new = load(new_path)
        by_repo = [np.flatnonzero(ref[0].repo.values == r) for r in sorted(ref[0].repo.unique())]
        for n in SIZES:
            d = by_seed(new[new.train_size == n])
            if not d:
                continue
            assert all((x.label.values == ref[0].label.values).all() for x in d + ref), "test issues are not aligned"
            # Resample the test issues many times to see if the difference is real.
            diffs = []
            for _ in range(N_BOOT):
                i = np.concatenate([rng.choice(ix, len(ix)) for ix in by_repo])
                diffs.append(macro_f1(d, i) - macro_f1(ref, i))
            diffs = np.array(diffs)
            rows.append({"model": name, "train_size": n, "seeds": len(d),
                         "nlbse23_f1": macro_f1(d), "nlbse24_unseen_f1": macro_f1(ref), "nlbse24_mixed_f1": mixed,
                         "diff_vs_unseen": macro_f1(d) - macro_f1(ref),
                         "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
                         "p_value": max(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1 / N_BOOT)})
    # Save and print the table.
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(RESULTS_DIR, "stats"), exist_ok=True)
    out = os.path.join(RESULTS_DIR, "stats", "vs_nlbse24_unseen.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 160)
    print(df.round(3).to_string(index=False))
    print(f"\nSaved to {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
