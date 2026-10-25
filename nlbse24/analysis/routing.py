# RQ3 - confidence-aware routing, from the per-issue probabilities in results/predictions/.
#
#  1. calibration: expected calibration error (ECE) of each model's top-class confidence
#  2. selective labelling: auto-label only the most confident X% of issues (the rest go to a
#     human) and measure accuracy on the auto-labelled part
#  3. cascade: Logistic Regression labels issues it is confident about, the rest go to
#     DistilBERT; macro-F1, share escalated and average cost per issue for each threshold
#
# Scores are per repo, then averaged over the 5 repos (and over seeds for DistilBERT).
#
#   python -m analysis.routing
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common import PRED_DIR, SCORES_DIR, SETUPS, STATS_DIR

MODELS = {"tfidf_logistic_regression": "Logistic Regression",
          "tfidf_random_forest": "Random Forest",
          "transformer_distilbert": "DistilBERT"}
COVERAGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
THRESHOLDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]      # 0 = LR only, 1.01 = DistilBERT only
N_BINS = 15


def load(name):
    df = pd.read_csv(os.path.join(PRED_DIR, f"{name}.csv"))
    if "seed" not in df:
        df["seed"] = 0
    probs = df.filter(like="p_")
    df["conf"] = probs.max(axis=1)
    df["correct"] = df.label == df.pred
    return df


def ece(g):
    bins = np.minimum((g.conf * N_BINS).astype(int), N_BINS - 1)
    return sum(len(b) / len(g) * abs(b.correct.mean() - b.conf.mean()) for _, b in g.groupby(bins))


def selective_accuracy(g, coverage):
    top = g.sort_values("conf", ascending=False).head(max(1, round(coverage * len(g))))
    return top.correct.mean()


def per_repo_mean(df, fn):
    """fn(group) per (seed, repo), averaged over repos then seeds."""
    return df.groupby(["seed", "repo"]).apply(fn).groupby("seed").mean().mean()


def predict_ms(name, setup):
    s = pd.read_csv(os.path.join(SCORES_DIR, f"{name}.csv"))
    return s[s.setup == setup].predict_ms_per_issue.mean()


def main():
    preds = {m: load(m) for m in MODELS}
    calib, curve, cascade = [], [], []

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

        # cascade: rows of LR and of each DistilBERT seed are in the same test order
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
                escalate = lr.conf < t
                out = lr.assign(pred=np.where(escalate, b.pred, lr.pred))
                f1s.append(np.mean([f1_score(g.label, g.pred, average="macro") for _, g in out.groupby("repo")]))
                shares.append(escalate.mean())
            share = np.mean(shares)
            cascade.append({"setup": setup, "threshold": t, "escalated_share": share,
                            "macro_f1": np.mean(f1s),
                            "cost_ms_per_issue": cost_lr + share * cost_bert})   # LR always runs first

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
