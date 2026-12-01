# Shared code used by every model: load the data, clean the text, train, test and save the scores.

import os
import pickle
import re
import sys
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion

# Folders where the data is read from and the results are written to.
DATA_DIR = "data/"
RESULTS_DIR = "results/"
SCORES_DIR = os.path.join(RESULTS_DIR, "scores")
PRED_DIR = os.path.join(RESULTS_DIR, "predictions")
STATS_DIR = os.path.join(RESULTS_DIR, "stats")
ABLATION_DIR = os.path.join(RESULTS_DIR, "ablations", "strip_tags")
# Same random seed everywhere so every run gives the same result.
SEED = 42

# The three test setups: train on the same project, on all 5 projects, or on the other 4 projects.
SETUPS = ("within", "mixed", "unseen")


# Pick the training issues for one setup and one test project.
def train_split(train, setup, repo):
    if setup == "within":
        return train[train.repo == repo]
    if setup == "mixed":
        return train
    return train[train.repo != repo]


# Load the train and test issues, drop test issues that also appear in training, and clean the text.
def load_data(strip_tags=False):
    train = pd.read_csv(os.path.join(DATA_DIR, "issues_train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "issues_test.csv"))

    in_train = set(zip(train.title, train.body))
    test = test[[(t, b) not in in_train for t, b in zip(test.title, test.body)]].reset_index(drop=True)

    for df in (train, test):
        df["text"] = [clean(t, b, strip_tags) for t, b in zip(df.title.fillna(""), df.body.fillna(""))]
    return train, test


# Clean one issue: join title and body, replace code and links with placeholder words, remove markdown, lowercase.
def clean(title, body, strip_tags=False):
    if strip_tags:
        title = re.sub(r"^\s*\[[^\]]*\]\s*", "", title)
    text = f"{title} {body}"
    # Code blocks become the word 'codetoken'.
    text = re.sub(r"```.*?```", " codetoken ", text, flags=re.S)
    # Links become the word 'urltoken'.
    text = re.sub(r"https?://\S+", " urltoken ", text)
    # Remove hidden template comments and markdown symbols.
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"[#*>`]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


# TF-IDF turns text into numbers: single words and word pairs, rare words count more.
def make_vectorizer(char=False):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if not char:
        return word
    # Optional extra: also count short pieces of 2 to 5 characters.
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return FeatureUnion([("word", word), ("char", chars)])


# Train one model on one training set, test it, and measure time and size.
def run_once(make_clf, tr, te, char=False):
    vec = make_vectorizer(char)
    clf = make_clf()

    # Train and time it.
    t0 = time.perf_counter()
    X_tr = vec.fit_transform(tr.text)
    clf.fit(X_tr, tr.label)
    train_time = time.perf_counter() - t0

    # Predict the test issues and time it (milliseconds per issue).
    t0 = time.perf_counter()
    X_te = vec.transform(te.text)
    pred = clf.predict(X_te)
    predict_ms = (time.perf_counter() - t0) / len(te) * 1000

    # Model size in MB.
    size_mb = len(pickle.dumps((vec, clf))) / 1e6

    # Save every prediction (and the probabilities, if the model gives them).
    preds = pd.DataFrame({"repo": te.repo.values, "label": te.label.values, "pred": pred})
    if hasattr(clf, "predict_proba"):
        for l, p in zip(clf.classes_, clf.predict_proba(X_te).T):
            preds[f"p_{l}"] = p

    # Scores for this run.
    res = {
        "macro_f1": f1_score(te.label, pred, average="macro"),
        "accuracy": accuracy_score(te.label, pred),
        "train_time_s": train_time,
        "predict_ms_per_issue": predict_ms,
        "model_size_mb": size_mb,
    }
    return res, preds


# Run one model on every setup and every test project, then save and print the results.
def run_experiments(model_name, make_clf):
    # Command-line options: --strip-tags removes title tags, --char adds character pieces.
    strip_tags = "--strip-tags" in sys.argv
    char = "--char" in sys.argv
    scores_dir, pred_dir = ((os.path.join(ABLATION_DIR, "scores"), os.path.join(ABLATION_DIR, "predictions"))
                            if strip_tags else (SCORES_DIR, PRED_DIR))
    if char:
        model_name += " (word+char)"
    train, test = load_data(strip_tags)
    repos = sorted(train.repo.unique())
    rows, all_preds = [], []
    # Loop over the 3 setups and the 5 test projects.
    for setup in SETUPS:
        for r in repos:
            res, preds = run_once(make_clf, train_split(train, setup, r), test[test.repo == r], char)
            rows.append({"model": model_name, "setup": setup, "repo": r, **res})
            all_preds.append(preds.assign(setup=setup))

    # Save scores and predictions to results/.
    df = pd.DataFrame(rows)
    name = "tfidf_" + model_name.lower().replace(" (word+char)", "_char").replace(" ", "_")
    os.makedirs(scores_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    out = os.path.join(scores_dir, f"{name}.csv")
    df.to_csv(out, index=False)
    pd.concat(all_preds).to_csv(os.path.join(pred_dir, f"{name}.csv"), index=False)

    # Print a short summary.
    pd.set_option("display.width", 140)
    print(f"\n===== TF-IDF + {model_name} =====")
    print(df.pivot(index="repo", columns="setup", values="macro_f1").round(3))
    print("\nAverages:")
    print(df.groupby("setup")[["macro_f1", "accuracy", "train_time_s",
                               "predict_ms_per_issue", "model_size_mb"]].mean().round(3))
    print(f"\nSaved to {out}")
    return df
