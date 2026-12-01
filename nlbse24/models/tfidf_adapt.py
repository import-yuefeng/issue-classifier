# RQ4: how many labelled issues from a new project close the gap?
# Start from the model trained on the other 4 projects and add k labelled issues from the new project.

import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from src.common import RESULTS_DIR, SEED, load_data, make_vectorizer

# Numbers of new-project labels to try.
OUT_DIR = os.path.join(RESULTS_DIR, "adaptation")
KS = [0, 10, 20, 50, 100, 200, 300]
# Active learning adds 10 issues per round; random picking is repeated with 10 seeds.
BATCH = 10
N_SEEDS = 10
# Weight of the new-project issues in training (1 = normal, 5 = count 5 times).
WEIGHTS = [1, 5]
MODELS = {"Logistic Regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
          "Linear SVM": lambda: LinearSVC(random_state=SEED)}


# Train on the given issues (with weights) and turn the other texts into numbers.
def fit_predict(make_clf, tr, weights, *texts):
    vec, clf = make_vectorizer(), make_clf()
    clf.fit(vec.fit_transform(tr.text), tr.label, sample_weight=weights)
    return clf, [vec.transform(t) for t in texts]


# How unsure the model is about each issue (bigger = less sure).
def uncertainty(clf, X):
    if hasattr(clf, "predict_proba"):
        return -clf.predict_proba(X).max(axis=1)
    s = np.sort(clf.decision_function(X), axis=1)
    return -(s[:, -1] - s[:, -2])


# Train on other projects + picked new-project issues, then score on the new project's test issues.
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
    # Each project takes a turn as the 'new' project.
    for repo in sorted(train.repo.unique()):
        # Training data from the other 4 projects, the pool of new-project training issues, and the test issues.
        base = train[train.repo != repo]
        pool = train[train.repo == repo].reset_index(drop=True)
        te = test[test.repo == repo]
        for name, make in MODELS.items():
            for w in WEIGHTS:
                # Strategy 1: pick k new-project issues at random (10 seeds).
                for s in range(N_SEEDS):
                    order = np.random.default_rng(s).permutation(len(pool))
                    for k in KS:
                        f1, acc = evaluate(make, base, pool.iloc[order[:k]], te, w)
                        rows.append({"model": name, "strategy": "random", "weight": w, "repo": repo,
                                     "k": k, "seed": s, "macro_f1": f1, "accuracy": acc})
                # Strategy 2 (active learning): retrain, then add the 10 issues the model is least sure about, and repeat.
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
            # Strategy 3: train only on the k new-project issues, with no other-project data.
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

    # Save all scores and a summary table (mean over projects for each k).
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "scores.csv"), index=False)

    summary = (df.groupby(["model", "strategy", "weight", "k", "repo"]).macro_f1.mean()
                 .groupby(["model", "strategy", "weight", "k"]).mean().unstack("k"))
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    pd.set_option("display.width", 200)
    print(summary.round(3))
    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
