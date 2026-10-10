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

DATA_DIR = "data/"          # folder with issues_train.csv and issues_test.csv
RESULTS_DIR = "results/"
SEED = 42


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
def run_once(make_clf, tr, te):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = make_clf()

    t0 = time.perf_counter()
    X_tr = vec.fit_transform(tr.text)
    clf.fit(X_tr, tr.label)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = clf.predict(vec.transform(te.text))
    predict_ms = (time.perf_counter() - t0) / len(te) * 1000

    size_mb = len(pickle.dumps((vec, clf))) / 1e6

    return {
        "macro_f1": f1_score(te.label, pred, average="macro"),
        "accuracy": accuracy_score(te.label, pred),
        "train_time_s": train_time,
        "predict_ms_per_issue": predict_ms,
        "model_size_mb": size_mb,
    }


# ---------- 4. Both experiments ----------
def run_experiments(model_name, make_clf):
    # run with --strip-tags for the title-tag ablation; results go to a separate folder
    strip_tags = "--strip-tags" in sys.argv
    results_dir = os.path.join(RESULTS_DIR, "ablation_strip_tags") if strip_tags else RESULTS_DIR
    train, test = load_data(strip_tags)
    repos = sorted(train.repo.unique())
    rows = []
    for setup in ("within", "unseen"):
        for r in repos:
            tr = train[train.repo == r] if setup == "within" else train[train.repo != r]
            te = test[test.repo == r]
            res = run_once(make_clf, tr, te)
            rows.append({"model": model_name, "setup": setup, "repo": r, **res})

    df = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    out = os.path.join(results_dir, f"tfidf_{model_name.lower().replace(' ', '_')}.csv")
    df.to_csv(out, index=False)

    pd.set_option("display.width", 140)
    print(f"\n===== TF-IDF + {model_name} =====")
    print(df.pivot(index="repo", columns="setup", values="macro_f1").round(3))
    print("\nAverages:")
    print(df.groupby("setup")[["macro_f1", "accuracy", "train_time_s",
                               "predict_ms_per_issue", "model_size_mb"]].mean().round(3))
    print(f"\nSaved to {out}")
    return df
