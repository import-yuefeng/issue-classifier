# RQ3, first version: how sure each model is, accuracy on its most confident issues, and the LR -> DistilBERT cascade.
# Note: here the cascade is tried at every cut-off on the test set; routing_cv.py chooses the cut-off without the test set.

import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common import PRED_DIR, SCORES_DIR, SETUPS, STATS_DIR

MODELS = {"tfidf_logistic_regression": "Logistic Regression",
          "tfidf_random_forest": "Random Forest",
          "transformer_distilbert": "DistilBERT"}
# Shares of issues to auto-label (10% ... 100%).
COVERAGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# Cascade cut-offs to try: 0 = LR only, 1.01 = DistilBERT only.
THRESHOLDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
# Number of confidence groups for the calibration error (ECE).
N_BINS = 15


# Load saved predictions and add the model's confidence (its highest probability).
def load(name):
    df = pd.read_csv(os.path.join(PRED_DIR, f"{name}.csv"))
    if "seed" not in df:
        df["seed"] = 0
    probs = df.filter(like="p_")
    df["conf"] = probs.max(axis=1)
    df["correct"] = df.label == df.pred
    return df


# Calibration error: how far confidence is from real accuracy (lower is better).
def ece(g):
    bins = np.minimum((g.conf * N_BINS).astype(int), N_BINS - 1)
    return sum(len(b) / len(g) * abs(b.correct.mean() - b.conf.mean()) for _, b in g.groupby(bins))


# Accuracy on only the most confident share of issues.
def selective_accuracy(g, coverage):
    top = g.sort_values("conf", ascending=False).head(max(1, round(coverage * len(g))))
    return top.correct.mean()


# Average a score over projects (and over seeds for DistilBERT).
def per_repo_mean(df, fn):
    return df.groupby(["seed", "repo"]).apply(fn).groupby("seed").mean().mean()


# Average time per issue for a model in one setup.
def predict_ms(name, setup):
    s = pd.read_csv(os.path.join(SCORES_DIR, f"{name}.csv"))
    return s[s.setup == setup].predict_ms_per_issue.mean()


def main():
    preds = {m: load(m) for m in MODELS}
    calib, curve, cascade = [], [], []

    # For each setup and model: calibration and accuracy at each coverage.
    for setup in SETUPS:
        for m, name in MODELS.items():
            d = preds[m][preds[m].setup == setup]
            calib.append({"setup": setup, "model": name,
                          "accuracy": per_repo_mean(d, lambda g: g.correct.mean()),
                          "mean_confidence": per_repo_mean(d, lambda g: g.conf.mean()),
                          "ece": per_repo_mean(d, ece)})
            for c in COVERAGES:
                curve.append({"setup": setup, "model": name, "coverage": c,
                              "selective_accuracy": per_repo_mean(d, lambda g: selective_accuracy(g, c))})

        # Cascade: LR answers, and issues where LR is unsure go to DistilBERT.
        lr = preds["tfidf_logistic_regression"]
        lr = lr[lr.setup == setup].reset_index(drop=True)
        bert = preds["transformer_distilbert"]
        bert = bert[bert.setup == setup]
        cost_lr = predict_ms("tfidf_logistic_regression", setup)
        cost_bert = predict_ms("transformer_distilbert", setup)
        for t in THRESHOLDS:
            f1s, shares = [], []
            for _, b in bert.groupby("seed"):
                b = b.reset_index(drop=True)
                assert (b.label.values == lr.label.values).all(), "rows are not aligned"
                # Issues below the cut-off are passed to DistilBERT.
                escalate = lr.conf < t
                out = lr.assign(pred=np.where(escalate, b.pred, lr.pred))
                f1s.append(np.mean([f1_score(g.label, g.pred, average="macro") for _, g in out.groupby("repo")]))
                shares.append(escalate.mean())
            share = np.mean(shares)
            # Cost: LR always runs, DistilBERT only on the passed issues.
            cascade.append({"setup": setup, "threshold": t, "escalated_share": share,
                            "macro_f1": np.mean(f1s),
                            "cost_ms_per_issue": cost_lr + share * cost_bert})

    # Save the three tables and print them.
    os.makedirs(STATS_DIR, exist_ok=True)
    pd.set_option("display.width", 160)
    for rows, fname in [(calib, "calibration.csv"), (curve, "selective_accuracy.csv"), (cascade, "cascade.csv")]:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(STATS_DIR, fname), index=False)
        print(f"\n===== {fname} =====")
        if fname == "selective_accuracy.csv":
            print(df.pivot_table(index=["setup", "model"], columns="coverage", values="selective_accuracy").round(3))
        else:
            print(df.round(3).to_string(index=False))
    print(f"\nSaved to {STATS_DIR}/")


if __name__ == "__main__":
    main()
