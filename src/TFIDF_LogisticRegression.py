import os
import pickle
import re
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

DATA_DIR = "data/"
RESULTS_DIR = "results/"
SEED = 42


# Loading the data
train = pd.read_csv(os.path.join(DATA_DIR, "issues_train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "issues_test.csv"))

print("Train:", train.shape, " Test:", test.shape)
print(train.groupby(["repo", "label"]).size().unstack(), "\n")



# Cleaning the text
def clean(title, body):
    text = f"{title} {body}"                                      
    text = re.sub(r"```.*?```", " <CODE> ", text, flags=re.S)     
    text = re.sub(r"https?://\S+", " <URL> ", text)               
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)           
    text = re.sub(r"[#*>`]", " ", text)                           
    text = re.sub(r"\s+", " ", text).strip()                      
    return text.lower()


for df in (train, test):
    df["text"] = [clean(t, b) for t, b in zip(df.title.fillna(""), df.body.fillna(""))]



# Training + evaluating model on one train/test split
def train_and_evaluate(tr, te):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    model = LogisticRegression(max_iter=2000, random_state=SEED)

    start = time.perf_counter()
    X_train = vectorizer.fit_transform(tr.text)
    model.fit(X_train, tr.label)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    X_test = vectorizer.transform(te.text)
    pred = model.predict(X_test)
    predict_ms = (time.perf_counter() - start) / len(te) * 1000

    size_mb = len(pickle.dumps((vectorizer, model))) / 1e6

    return pred, {
        "macro_f1": f1_score(te.label, pred, average="macro"),
        "accuracy": accuracy_score(te.label, pred),
        "train_time_s": train_time,
        "predict_ms_per_issue": predict_ms,
        "model_size_mb": size_mb,
    }


# Run both experiments for every repo
repos = sorted(train.repo.unique())
rows = []

for setup in ("within", "unseen"):
    print(f"========== {setup.upper()} PROJECT ==========")
    for repo in repos:
        if setup == "within":
            tr = train[train.repo == repo]   
        else:
            tr = train[train.repo != repo]   
        te = test[test.repo == repo]         

        pred, res = train_and_evaluate(tr, te)
        rows.append({"model": "Logistic Regression", "setup": setup, "repo": repo, **res})

        print(f"\n--- {repo} (F1 = {res['macro_f1']:.3f}) ---")
        print(classification_report(te.label, pred, digits=3))


# saving results
results = pd.DataFrame(rows)
os.makedirs(RESULTS_DIR, exist_ok=True)
results.to_csv(os.path.join(RESULTS_DIR, "tfidf_logistic_regression.csv"), index=False)

pd.set_option("display.width", 140)
print("\n========== SUMMARY: macro F1 per repo ==========")
print(results.pivot(index="repo", columns="setup", values="macro_f1").round(3))

print("\n========== AVERAGES ==========")
print(results.groupby("setup")[["macro_f1", "accuracy", "train_time_s",
                                "predict_ms_per_issue", "model_size_mb"]].mean().round(3))

print("\nSaved to results/tfidf_logistic_regression.csv")
