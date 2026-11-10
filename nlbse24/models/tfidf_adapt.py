# How many labelled issues does a new project need?
#
# Starts from the "unseen" setup (train on the other 4 repos, 1,200 issues) and adds k labelled
# issues from the target repo's own training split (its 300 training issues are the pool).
# k = 0 is exactly the unseen setup; k = 300 with weight 1 is exactly the mixed setup, so the curve
# shows how much of the unseen -> mixed gap a few labels recover. Test issues are never used.
#
# Ways of choosing the k issues:
#   random       k random pool issues (10 seeds)
#   uncertainty  active learning: repeatedly retrain and label the 10 pool issues the current model
#                is least sure about (LR: lowest top probability; SVM: smallest margin between the
#                top two classes). Deterministic, so one run.
#   target_only  k random pool issues and NOTHING from the other repos (10 seeds): does other-project
#                data still help once a few in-project labels exist?
# Weight: target-repo issues count once (1) or 5 times (5) in training (sample_weight).
#
#   python -m models.tfidf_adapt            # ~10 min on a laptop
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from src.common import RESULTS_DIR, SEED, load_data, make_vectorizer

OUT_DIR = os.path.join(RESULTS_DIR, "adaptation")
KS = [0, 10, 20, 50, 100, 200, 300]
BATCH = 10                   # issues labelled per active-learning round
N_SEEDS = 10
WEIGHTS = [1, 5]
MODELS = {"Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
          "Linear SVM": lambda: LinearSVC(random_state=SEED)}


def fit_predict(make_clf, tr, weights, *texts):
    vec, clf = make_vectorizer(), make_clf()
    clf.fit(vec.fit_transform(tr.text), tr.label, sample_weight=weights)
    return clf, [vec.transform(t) for t in texts]


def uncertainty(clf, X):
    """Higher = less sure."""
    if hasattr(clf, "predict_proba"):
        return -clf.predict_proba(X).max(axis=1)
    s = np.sort(clf.decision_function(X), axis=1)
    return -(s[:, -1] - s[:, -2])


def evaluate(make_clf, base, picked, test, w):
    tr = pd.concat([base, picked])
    weights = np.r_[np.ones(len(base)), np.full(len(picked), w)]
    clf, (X_te,) = fit_predict(make_clf, tr, weights, test.text)
    pred = clf.predict(X_te)
    return f1_score(test.label, pred, average="macro"), accuracy_score(test.label, pred)


def main():
    train, test = load_data()
    rows = []
    t0 = time.perf_counter()
    for repo in sorted(train.repo.unique()):
        base = train[train.repo != repo]
        pool = train[train.repo == repo].reset_index(drop=True)
        te = test[test.repo == repo]
        for name, make in MODELS.items():
            for w in WEIGHTS:
                # random
                for s in range(N_SEEDS):
                    order = np.random.default_rng(s).permutation(len(pool))
                    for k in KS:
                        f1, acc = evaluate(make, base, pool.iloc[order[:k]], te, w)
                        rows.append({"model": name, "strategy": "random", "weight": w, "repo": repo,
                                     "k": k, "seed": s, "macro_f1": f1, "accuracy": acc})
                # uncertainty sampling, BATCH issues per round
                picked = np.array([], dtype=int)
                while True:
                    k = len(picked)
                    sel = pool.iloc[picked]
                    tr = pd.concat([base, sel])
                    weights = np.r_[np.ones(len(base)), np.full(k, w)]
                    rest = np.setdiff1d(np.arange(len(pool)), picked)
                    clf, (X_te, *X_pool) = fit_predict(make, tr, weights, te.text,
                                                       *([pool.text.iloc[rest]] if len(rest) else []))
                    if k in KS:
                        pred = clf.predict(X_te)
                        rows.append({"model": name, "strategy": "uncertainty", "weight": w, "repo": repo,
                                     "k": k, "seed": 0, "macro_f1": f1_score(te.label, pred, average="macro"),
                                     "accuracy": accuracy_score(te.label, pred)})
                    if k >= KS[-1]:
                        break
                    picked = np.r_[picked, rest[np.argsort(-uncertainty(clf, X_pool[0]), kind="stable")[:BATCH]]]
            # target repo only (no other-project data); weight is irrelevant
            empty = base.iloc[:0]
            for s in range(N_SEEDS):
                order = np.random.default_rng(s).permutation(len(pool))
                for k in KS[1:]:
                    sel = pool.iloc[order[:k]]
                    if sel.label.nunique() < 2:
                        continue
                    f1, acc = evaluate(make, empty, sel, te, 1)
                    rows.append({"model": name, "strategy": "target_only", "weight": 1, "repo": repo,
                                 "k": k, "seed": s, "macro_f1": f1, "accuracy": acc})
        print(f"{repo} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "scores.csv"), index=False)

    # mean over seeds within repo, then over repos (as everywhere else in the study)
    summary = (df.groupby(["model", "strategy", "weight", "k", "repo"]).macro_f1.mean()
                 .groupby(["model", "strategy", "weight", "k"]).mean().unstack("k"))
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    pd.set_option("display.width", 200)
    print(summary.round(3))
    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
