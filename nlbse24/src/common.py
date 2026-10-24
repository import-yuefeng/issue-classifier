"""
Shared code for the TF-IDF baselines. DO NOT change this file on your own:
everyone must use the same data loading, cleaning, TF-IDF settings and metrics,
otherwise our results can't be compared fairly.
"""
import os
import pickle
import re
import sys
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion

DATA_DIR = "data/"          # folder with issues_train.csv and issues_test.csv
RESULTS_DIR = "results/"
SCORES_DIR = os.path.join(RESULTS_DIR, "scores")            # one row per experiment
PRED_DIR = os.path.join(RESULTS_DIR, "predictions")         # one row per test issue
STATS_DIR = os.path.join(RESULTS_DIR, "stats")              # confidence intervals, tests
ABLATION_DIR = os.path.join(RESULTS_DIR, "ablations", "strip_tags")
SEED = 42

# within: train on the test repo only (300) | mixed: train on all 5 repos (1,500)
# unseen: train on the other 4 repos (1,200). mixed vs unseen = effect of an unseen project
SETUPS = ("within", "mixed", "unseen")


def train_split(train, setup, repo):
    if setup == "within":
        return train[train.repo == repo]
    if setup == "mixed":
        return train
    return train[train.repo != repo]


# ---------- 1. Load ----------
def load_data(strip_tags=False):
    train = pd.read_csv(os.path.join(DATA_DIR, "issues_train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "issues_test.csv"))

    # 3 issues appear in both train and test -> drop them from test (leakage)
    in_train = set(zip(train.title, train.body))
    test = test[[(t, b) not in in_train for t, b in zip(test.title, test.body)]].reset_index(drop=True)

    for df in (train, test):
        df["text"] = [clean(t, b, strip_tags) for t, b in zip(df.title.fillna(""), df.body.fillna(""))]
    return train, test


# ---------- 2. Clean ----------
def clean(title, body, strip_tags=False):
    if strip_tags:                                               # ablation: "[DevTools Bug] ..." -> "..."
        title = re.sub(r"^\s*\[[^\]]*\]\s*", "", title)
    text = f"{title} {body}"
    text = re.sub(r"```.*?```", " codetoken ", text, flags=re.S) # code blocks
    text = re.sub(r"https?://\S+", " urltoken ", text)           # links
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)          # template comments
    text = re.sub(r"[#*>`]", " ", text)                          # markdown symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


# ---------- 3. Train + evaluate one split ----------
def make_vectorizer(char=False):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if not char:
        return word
    # word + character n-grams: char n-grams cope better with unfamiliar vocabulary
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", chars)])


def run_once(make_clf, tr, te, char=False):
    vec = make_vectorizer(char)
    clf = make_clf()

    t0 = time.perf_counter()
    X_tr = vec.fit_transform(tr.text)
    clf.fit(X_tr, tr.label)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_te = vec.transform(te.text)
    pred = clf.predict(X_te)
    predict_ms = (time.perf_counter() - t0) / len(te) * 1000

    size_mb = len(pickle.dumps((vec, clf))) / 1e6

    # per-issue predictions (+ probabilities where the model has them) for CIs and RQ3
    preds = pd.DataFrame({"repo": te.repo.values, "label": te.label.values, "pred": pred})
    if hasattr(clf, "predict_proba"):
        for l, p in zip(clf.classes_, clf.predict_proba(X_te).T):
            preds[f"p_{l}"] = p

    res = {
        "macro_f1": f1_score(te.label, pred, average="macro"),
        "accuracy": accuracy_score(te.label, pred),
        "train_time_s": train_time,
        "predict_ms_per_issue": predict_ms,
        "model_size_mb": size_mb,
    }
    return res, preds


# ---------- 4. All experiments ----------
def run_experiments(model_name, make_clf):
    # --strip-tags: title-tag ablation, results go to a separate folder
    # --char: add character n-grams to TF-IDF (saved as a separate "(word+char)" model)
    strip_tags = "--strip-tags" in sys.argv
    char = "--char" in sys.argv
    scores_dir, pred_dir = ((os.path.join(ABLATION_DIR, "scores"), os.path.join(ABLATION_DIR, "predictions"))
                            if strip_tags else (SCORES_DIR, PRED_DIR))
    if char:
        model_name += " (word+char)"
    train, test = load_data(strip_tags)
    repos = sorted(train.repo.unique())
    rows, all_preds = [], []
    for setup in SETUPS:
        for r in repos:
            res, preds = run_once(make_clf, train_split(train, setup, r), test[test.repo == r], char)
            rows.append({"model": model_name, "setup": setup, "repo": r, **res})
            all_preds.append(preds.assign(setup=setup))

    df = pd.DataFrame(rows)
    name = "tfidf_" + model_name.lower().replace(" (word+char)", "_char").replace(" ", "_")
    os.makedirs(scores_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    out = os.path.join(scores_dir, f"{name}.csv")
    df.to_csv(out, index=False)
    pd.concat(all_preds).to_csv(os.path.join(pred_dir, f"{name}.csv"), index=False)

    pd.set_option("display.width", 140)
    print(f"\n===== TF-IDF + {model_name} =====")
    print(df.pivot(index="repo", columns="setup", values="macro_f1").round(3))
    print("\nAverages:")
    print(df.groupby("setup")[["macro_f1", "accuracy", "train_time_s",
                               "predict_ms_per_issue", "model_size_mb"]].mean().round(3))
    print(f"\nSaved to {out}")
    return df
