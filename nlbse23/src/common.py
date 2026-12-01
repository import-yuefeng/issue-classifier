# Shared code for the NLBSE'23 study: train on NLBSE'23 issues, test on the same NLBSE'24 test set.

import importlib.util
import os
import pickle
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

# Paths to the NLBSE'24 folder and to the NLBSE'23 training files.
HERE = os.path.dirname(os.path.abspath(__file__))
NLBSE24_DIR = os.path.join(HERE, "..", "..", "nlbse24")
SUBSET_FILE = os.path.join(HERE, "..", "data", "nlbse23_subset_50k.csv.gz")
AUG_FILE = os.path.join(HERE, "..", "data", "nlbse23_subset_50k_aug.csv.gz")

# Training sizes for the learning curve.
SIZES = (1_200, 5_000, 20_000, 50_000)

# Reuse the NLBSE'24 code, so the cleaning and TF-IDF settings are exactly the same.
_spec = importlib.util.spec_from_file_location("nlbse24_common", os.path.join(NLBSE24_DIR, "src", "common.py"))
nlbse24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nlbse24)
nlbse24.DATA_DIR = os.path.join(NLBSE24_DIR, "data")
clean = nlbse24.clean
SEED = nlbse24.SEED


# Load the first n issues of the subset, balanced across the 3 labels, and clean them.
def load_train(n=50_000, path=SUBSET_FILE):
    df = pd.read_csv(path, dtype={"title": str, "body": str}).fillna({"title": "", "body": ""})
    if n is not None:
        df = df.groupby("label").head(-(-n // 3)).head(n)
    df["text"] = [clean(t, b) for t, b in zip(df.title, df.body)]
    return df.reset_index(drop=True)


# Load the augmented copies of exactly those n issues.
def load_train_augmented(n=50_000):
    ids = set(load_train(n).id)
    aug = pd.read_csv(AUG_FILE, dtype={"text": str}).fillna({"text": ""})
    return aug[aug.id.isin(ids)].reset_index(drop=True)


# The NLBSE'24 test set, the same one as in the main study.
def load_test():
    _, test = nlbse24.load_data()
    return test


# Where the results are saved.
RESULTS_DIR = os.path.join(HERE, "..", "results")
SCORES_DIR = os.path.join(RESULTS_DIR, "scores")
PRED_DIR = os.path.join(RESULTS_DIR, "predictions")


# Train one TF-IDF model on one training size, test it, and measure time and size.
def run_size(make_clf, train, test):
    vec, clf = nlbse24.make_vectorizer(), make_clf()

    # Train and time it.
    t0 = time.perf_counter()
    clf.fit(vec.fit_transform(train.text), train.label)
    train_time = time.perf_counter() - t0

    # Predict the test issues and time it.
    t0 = time.perf_counter()
    X_te = vec.transform(test.text)
    pred = clf.predict(X_te)
    predict_ms = (time.perf_counter() - t0) / len(test) * 1000

    # Model size in MB.
    size_mb = len(pickle.dumps((vec, clf))) / 1e6

    # Save every prediction (and the probabilities, if the model gives them).
    preds = pd.DataFrame({"repo": test.repo.values, "label": test.label.values, "pred": pred})
    if hasattr(clf, "predict_proba"):
        for l, p in zip(clf.classes_, clf.predict_proba(X_te).T):
            preds[f"p_{l}"] = p

    # Scores for each test project.
    rows = [{"repo": r,
             "macro_f1": f1_score(g.label, g.pred, average="macro"),
             "accuracy": accuracy_score(g.label, g.pred),
             "train_time_s": train_time,
             "predict_ms_per_issue": predict_ms,
             "model_size_mb": size_mb} for r, g in preds.groupby("repo")]
    return rows, preds


# Run one model for every training size, then save and print the results.
def run_experiments(model_name, make_clf):
    test = load_test()
    rows, all_preds = [], []
    for n in SIZES:
        print(f"training on {n:,} issues...", flush=True)
        res, preds = run_size(make_clf, load_train(n), test)
        rows += [{"model": model_name, "train_size": n, **r} for r in res]
        all_preds.append(preds.assign(train_size=n))

    # Save scores and predictions to results/.
    df = pd.DataFrame(rows)
    name = "tfidf_" + model_name.lower().replace(" ", "_")
    os.makedirs(SCORES_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    out = os.path.join(SCORES_DIR, f"{name}.csv")
    df.to_csv(out, index=False)
    pd.concat(all_preds).to_csv(os.path.join(PRED_DIR, f"{name}.csv"), index=False)

    # Print a short summary.
    pd.set_option("display.width", 140)
    print(f"\n===== TF-IDF + {model_name}, trained on NLBSE'23 =====")
    print(df.pivot(index="repo", columns="train_size", values="macro_f1").round(3))
    print("\nAverages over the 5 test repos:")
    print(df.groupby("train_size")[["macro_f1", "accuracy", "train_time_s",
                                    "predict_ms_per_issue", "model_size_mb"]].mean().round(3))
    print(f"\nSaved to {os.path.relpath(out)}")
    return df
