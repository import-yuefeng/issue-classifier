# Bootstrap 95% confidence intervals + paired bootstrap tests between models.
#
# Uses the per-issue predictions in results/predictions/. Test issues are resampled
# with replacement *within each repo*; macro-F1 is computed per repo and averaged over
# the 5 repos (and over seeds for transformers), exactly like the reported scores.
#
#   python src/stats.py
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import RESULTS_DIR, SEED, SETUPS

N_BOOT = int(os.environ.get("N_BOOT", 1000))
PRED_DIR = os.path.join(RESULTS_DIR, "predictions")


def load_predictions():
    preds = {}
    for f in sorted(glob.glob(os.path.join(PRED_DIR, "*.csv"))):
        name = os.path.basename(f)[:-4]
        df = pd.read_csv(f)
        if "seed" not in df:
            df["seed"] = 0
        preds[name] = df
    return preds


def score(df, idx):
    """Macro-F1 averaged over repos (and seeds), using bootstrap indices idx[repo]."""
    per_seed = []
    for _, g in df.groupby("seed"):
        f1s = []
        for repo, gr in g.groupby("repo", sort=True):
            gr = gr.iloc[idx[repo]]
            f1s.append(f1_score(gr.label, gr.pred, average="macro"))
        per_seed.append(np.mean(f1s))
    return np.mean(per_seed)


def bootstrap(models, setup, rng):
    """Returns {model: array of N_BOOT scores}, all models sharing the same resamples (paired)."""
    some = next(iter(models.values()))
    some = some[(some.setup == setup) & (some.seed == some.seed.min())]
    sizes = some.groupby("repo").size().to_dict()
    out = {m: [] for m in models}
    for _ in range(N_BOOT):
        idx = {r: rng.integers(0, n, n) for r, n in sizes.items()}
        for m, df in models.items():
            out[m].append(score(df[df.setup == setup], idx))
    return {m: np.array(v) for m, v in out.items()}


def main():
    preds = load_predictions()
    rng = np.random.default_rng(SEED)
    rows, boots = [], {}
    for setup in SETUPS:
        models = {m: df for m, df in preds.items() if setup in set(df.setup)}
        b = bootstrap(models, setup, rng)
        boots[setup] = b
        for m, df in models.items():
            full = {r: np.arange(n) for r, n in df[(df.setup == setup) & (df.seed == df.seed.min())]
                    .groupby("repo").size().items()}
            point = score(df[df.setup == setup], full)
            lo, hi = np.percentile(b[m], [2.5, 97.5])
            rows.append({"model": m, "setup": setup, "macro_f1": round(point, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3)})

    ci = pd.DataFrame(rows)
    ci.to_csv(os.path.join(RESULTS_DIR, "stats", "confidence_intervals.csv"), index=False)
    pd.set_option("display.width", 160)
    print("Macro-F1 with bootstrap 95% CI:\n")
    print(ci.assign(ci=ci.ci_low.astype(str) + "–" + ci.ci_high.astype(str))
            .pivot(index="model", columns="setup", values="ci")[list(SETUPS)].to_string())

    # paired test: best transformer vs best TF-IDF model in each setup
    tests = []
    for setup, b in boots.items():
        best = lambda pref: max((m for m in b if m.startswith(pref)), key=lambda m: b[m].mean(), default=None)
        a, c = best("transformer_"), best("tfidf_")
        if a and c:
            diff = b[a] - b[c]
            p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
            tests.append({"setup": setup, "model_a": a, "model_b": c, "diff": round(diff.mean(), 3),
                          "ci_low": round(np.percentile(diff, 2.5), 3),
                          "ci_high": round(np.percentile(diff, 97.5), 3), "p_value": round(max(p, 1 / N_BOOT), 3)})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(RESULTS_DIR, "stats", "paired_tests.csv"), index=False)
    print("\nPaired bootstrap test (best transformer vs best TF-IDF):\n")
    print(tests.to_string(index=False))


if __name__ == "__main__":
    os.makedirs(os.path.join(RESULTS_DIR, "stats"), exist_ok=True)
    main()
