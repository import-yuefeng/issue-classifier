"""
Does TF-IDF keep improving past 50k training issues? Extends the learning curve to the
largest balanced NLBSE'23 subsets and to the full (imbalanced) filtered pool.

Needs the larger subsets, built from the raw data (see data/README.md):
    python -m src.build_subset --size 100000
    python -m src.build_subset --size 214875     # largest balanced size (limited by questions)
    python -m src.build_subset --all             # all 1,129,577 issues, not balanced

    python -m models.tfidf_large                 # 100k + 214k
    python -m models.tfidf_large --full          # also the full pool (needs ~16 GB RAM)

Only LR and Linear SVM (Random Forest does not fit in memory at these sizes). The full pool is
55% bug / 39% feature / 6% question, so it is run both as-is and with class_weight="balanced".
Each run is compared with the same model at 50k (results/predictions/) by a paired bootstrap
on the same test issues. Results go to results/large/, leaving the 50k results untouched.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from src.common import HERE, PRED_DIR, RESULTS_DIR, SEED, load_test, load_train, run_size

DATA = os.path.join(HERE, "..", "data")
OUT_DIR = os.path.join(RESULTS_DIR, "large")
N_BOOT = int(os.environ.get("N_BOOT", 1000))

MODELS = {
    "tfidf_logistic_regression": ("Logistic Regression",
                                  lambda cw: LogisticRegression(max_iter=2000, random_state=SEED, class_weight=cw)),
    "tfidf_linear_svm": ("Linear SVM", lambda cw: LinearSVC(random_state=SEED, class_weight=cw)),
}


def macro_f1(d):
    return np.mean([f1_score(g.label, g.pred, average="macro") for _, g in d.groupby("repo")])


def vs_50k(preds, ref, rng):
    """Paired bootstrap (stratified by repo) of macro-F1 difference vs the 50k model."""
    assert (preds.label.values == ref.label.values).all(), "test issues are not aligned"
    by_repo = [np.flatnonzero(ref.repo.values == r) for r in sorted(ref.repo.unique())]
    diffs = []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(ix, len(ix)) for ix in by_repo])
        diffs.append(macro_f1(preds.iloc[i]) - macro_f1(ref.iloc[i]))
    diffs = np.array(diffs)
    return {"f1_50k": macro_f1(ref), "diff_vs_50k": macro_f1(preds) - macro_f1(ref),
            "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
            "p_value": max(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1 / N_BOOT)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also train on the full imbalanced pool")
    args = ap.parse_args()

    runs = [("100k", 100_000, "nlbse23_subset_100k.csv.gz", None),
            ("214k", 214_875, "nlbse23_subset_214k.csv.gz", None)]
    if args.full:
        runs += [("full", None, "nlbse23_full.csv.gz", None),
                 ("full_balanced_weights", None, "nlbse23_full.csv.gz", "balanced")]

    test = load_test()
    rng = np.random.default_rng(SEED)
    os.makedirs(os.path.join(OUT_DIR, "predictions"), exist_ok=True)
    out = os.path.join(OUT_DIR, "scores.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    loaded = {}
    for run, n, file, cw in runs:
        if file not in loaded:
            print(f"loading {file}...", flush=True)
            loaded = {file: load_train(n, os.path.join(DATA, file))}   # keep one training set in memory
        train = loaded[file]
        for key, (name, make) in MODELS.items():
            if any(r["model"] == name and r["run"] == run for r in rows):
                print(f"skip {name} {run} (already in {os.path.relpath(out)})")
                continue
            print(f"{name} on {run} ({len(train):,} issues)...", flush=True)
            res, preds = run_size(lambda: make(cw), train, test)
            preds.to_csv(os.path.join(OUT_DIR, "predictions", f"{key}_{run}.csv"), index=False)
            ref = pd.read_csv(os.path.join(PRED_DIR, f"{key}.csv")).query("train_size == 50000").reset_index(drop=True)
            avg = pd.DataFrame(res).mean(numeric_only=True)
            rows.append({"model": name, "run": run, "train_size": len(train), "class_weight": cw or "none",
                         "macro_f1": avg.macro_f1, "accuracy": avg.accuracy, **vs_50k(preds, ref, rng),
                         "train_time_s": avg.train_time_s, "predict_ms_per_issue": avg.predict_ms_per_issue,
                         "model_size_mb": avg.model_size_mb})
            pd.DataFrame(rows).to_csv(out, index=False)                # save after every run
            print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False), flush=True)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nSaved to {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
