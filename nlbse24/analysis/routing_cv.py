# RQ3 without test-set tuning: calibration and cascade thresholds chosen by leave-one-repo-out.
#
# analysis/routing.py reports the cascade at every threshold, so picking the best row afterwards
# tunes the threshold on the test set. Here every choice for repo r is made on the other 4 repos
# only, then applied once to r (5 folds = the 5 repos), so the reported scores are honest.
#
#  1. temperature scaling: one temperature T per model, fitted (minimum log-loss) on the other 4
#     repos and applied to repo r. Reports expected calibration error (ECE) before / after.
#  2. cascade LR -> DistilBERT: escalation threshold chosen on the other 4 repos (maximum macro-F1),
#     with raw and with temperature-scaled LR confidence. Also shows the "oracle" (best threshold
#     picked on the test repos themselves) to measure how optimistic cascade.csv is.
#  3. paired bootstrap (resampling issues within each repo) of the honest cascade vs LR alone and
#     vs DistilBERT alone. The honest cascade predictions (temperature-scaled) are saved as
#     results/predictions/cascade_lr_distilbert.csv, so analysis/stats.py also gives them a CI.
#
# Scores are per repo, averaged over the 5 repos (and over the 3 DistilBERT seeds).
#
#   python -m analysis.routing_cv
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import f1_score

from src.common import PRED_DIR, SCORES_DIR, SETUPS, STATS_DIR

LABELS = ["bug", "feature", "question"]
P_COLS = [f"p_{l}" for l in LABELS]
MODELS = {"tfidf_logistic_regression": "Logistic Regression",
          "tfidf_random_forest": "Random Forest",
          "transformer_distilbert": "DistilBERT"}
N_BOOT = int(os.environ.get("N_BOOT", 1000))
GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)     # candidate thresholds; 1.0 = always escalate
N_BINS = 15
EPS = 1e-6


def load(name):
    df = pd.read_csv(os.path.join(PRED_DIR, f"{name}.csv"))
    if "seed" not in df:
        df["seed"] = 0
    return df


# ---------- calibration ----------
def scaled(probs, T):
    """Temperature-scaled probabilities: softmax(log p / T)."""
    return np.exp(log_softmax(np.log(np.clip(probs, EPS, 1)) / T, axis=1))


def fit_temperature(probs, y):
    def nll(log_t):
        p = scaled(probs, np.exp(log_t))
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def ece(conf, correct):
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    return sum((bins == b).mean() * abs(correct[bins == b].mean() - conf[bins == b].mean())
               for b in np.unique(bins))


def calibrate_loro(d):
    """Adds 'conf_raw' and 'conf_cal' columns; T for each repo is fitted on the other repos."""
    d = d.copy()
    probs = d[P_COLS].to_numpy()
    y = d.label.map(LABELS.index).to_numpy()
    d["conf_raw"] = probs.max(axis=1)
    d["conf_cal"] = np.nan
    d["T"] = np.nan
    for r in d.repo.unique():
        fit, apply = (d.repo != r).to_numpy(), (d.repo == r).to_numpy()
        T = fit_temperature(probs[fit], y[fit])
        d.loc[apply, "conf_cal"] = scaled(probs[apply], T).max(axis=1)
        d.loc[apply, "T"] = T
    return d


# ---------- cascade ----------
def repo_f1(d):
    return {r: f1_score(g.label, g.pred, average="macro") for r, g in d.groupby("repo")}


def cascade_preds(lr, bert, conf, t):
    return lr.assign(pred=np.where(lr[conf] < t, bert.pred.values, lr.pred.values))


def paired_bootstrap(a, b, rng):
    """a, b: lists (one per seed) of prediction frames in the same row order. Returns diff, CI, p."""
    by_repo = [np.flatnonzero(a[0].repo.values == r) for r in sorted(a[0].repo.unique())]
    def score(frames, idx):
        return np.mean([np.mean([f1_score(f.label.values[i], f.pred.values[i], average="macro") for i in idx])
                        for f in frames])
    point = score(a, by_repo) - score(b, by_repo)
    diffs = []
    for _ in range(N_BOOT):
        idx = [rng.choice(ix, len(ix)) for ix in by_repo]
        diffs.append(score(a, idx) - score(b, idx))
    diffs = np.array(diffs)
    p = max(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1 / N_BOOT)
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), p


def main():
    preds = {m: load(m) for m in MODELS}
    cost = {m: pd.read_csv(os.path.join(SCORES_DIR, f"{m}.csv")).groupby("setup").predict_ms_per_issue.mean()
            for m in ("tfidf_logistic_regression", "transformer_distilbert")}
    calib_rows, casc_rows, test_rows, saved = [], [], [], []
    rng = np.random.default_rng(42)

    for setup in SETUPS:
        # 1. calibration, per model (per seed for DistilBERT)
        cal = {}
        for m, name in MODELS.items():
            parts = []
            for seed, d in preds[m][preds[m].setup == setup].groupby("seed"):
                d = calibrate_loro(d.reset_index(drop=True))
                parts.append(d)
                correct = (d.label == d.pred).to_numpy()
                calib_rows.append({"setup": setup, "model": name, "seed": seed,
                                   "accuracy": correct.mean(),
                                   "mean_conf_raw": d.conf_raw.mean(), "ece_raw": ece(d.conf_raw.to_numpy(), correct),
                                   "temperature": d["T"].mean(),
                                   "mean_conf_cal": d.conf_cal.mean(), "ece_cal": ece(d.conf_cal.to_numpy(), correct)})
            cal[m] = parts

        # 2. cascade LR -> DistilBERT, threshold chosen on the other 4 repos
        lr = cal["tfidf_logistic_regression"][0]
        for conf in ("conf_raw", "conf_cal"):
            honest, oracle, shares, chosen, honest_preds = [], [], [], [], []
            for bert in cal["transformer_distilbert"]:
                assert (bert.label.values == lr.label.values).all(), "rows are not aligned"
                table = {t: repo_f1(cascade_preds(lr, bert, conf, t)) for t in GRID}   # t -> {repo: F1}
                repos = sorted(lr.repo.unique())
                f1s, esc, pred = [], [], lr.pred.copy()
                for r in repos:
                    others = [q for q in repos if q != r]
                    t = max(GRID, key=lambda t: (np.mean([table[t][q] for q in others]), -t))  # ties -> cheaper
                    chosen.append(t)
                    f1s.append(table[t][r])
                    esc.append((lr[lr.repo == r][conf] < t).mean())
                    in_r = lr.repo == r
                    pred[in_r] = cascade_preds(lr[in_r], bert[in_r], conf, t).pred
                honest_preds.append(lr[["repo", "label"]].assign(pred=pred.values, setup=setup,
                                                                 seed=bert.seed.iloc[0]))
                honest.append(np.mean(f1s))
                shares.append(np.mean(esc))
                oracle.append(max(np.mean(list(table[t].values())) for t in GRID))
            share = np.mean(shares)
            casc_rows.append({
                "setup": setup, "lr_confidence": "raw" if conf == "conf_raw" else "temperature-scaled",
                "lr_alone": np.mean(list(repo_f1(lr).values())),
                "distilbert_alone": np.mean([np.mean(list(repo_f1(b).values())) for b in cal["transformer_distilbert"]]),
                "cascade_loro": np.mean(honest), "cascade_oracle_threshold": np.mean(oracle),
                "mean_threshold": np.mean(chosen), "escalated_share": share,
                "cost_ms_per_issue": cost["tfidf_logistic_regression"][setup]
                                     + share * cost["transformer_distilbert"][setup]})
            if conf == "conf_cal":
                saved += honest_preds
                for other, frames in [("Logistic Regression", [lr]), ("DistilBERT", cal["transformer_distilbert"])]:
                    d, lo, hi, p = paired_bootstrap(honest_preds, frames, rng)
                    test_rows.append({"setup": setup, "model_a": "Cascade LR->DistilBERT (LORO, calibrated)",
                                      "model_b": other, "diff": d, "ci_low": lo, "ci_high": hi, "p_value": p})

    os.makedirs(STATS_DIR, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    calib = pd.DataFrame(calib_rows)
    calib.to_csv(os.path.join(STATS_DIR, "calibration_cv.csv"), index=False)
    casc = pd.DataFrame(casc_rows)
    casc.to_csv(os.path.join(STATS_DIR, "cascade_cv.csv"), index=False)
    print("===== calibration_cv.csv (mean over seeds) =====")
    print(calib.groupby(["setup", "model"], sort=False).mean(numeric_only=True).drop(columns="seed").round(3))
    print("\n===== cascade_cv.csv =====")
    print(casc.round(3).to_string(index=False))
    tests = pd.DataFrame(test_rows)
    tests.to_csv(os.path.join(STATS_DIR, "cascade_cv_tests.csv"), index=False)
    print("\n===== cascade_cv_tests.csv =====")
    print(tests.round(3).to_string(index=False))
    pd.concat(saved).to_csv(os.path.join(PRED_DIR, "cascade_lr_distilbert.csv"), index=False)
    print(f"\nSaved to {STATS_DIR}/ and {PRED_DIR}/cascade_lr_distilbert.csv")


if __name__ == "__main__":
    main()
