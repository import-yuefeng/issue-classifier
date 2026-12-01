# Finds real test issues that the SVM and DistilBERT both get wrong in the same way (unseen setup).

import os

import pandas as pd

from src.common import PRED_DIR, STATS_DIR, load_data

# How many examples to keep per project.
PER_REPO = 2


def main():
    # Load the test issues in the same order as the saved predictions.
    _, test = load_data()
    order = pd.concat(test[test.repo == r] for r in sorted(test.repo.unique())).reset_index(drop=True)
    svm = pd.read_csv(os.path.join(PRED_DIR, "tfidf_linear_svm.csv")).query("setup == 'unseen'").reset_index(drop=True)
    bert = pd.read_csv(os.path.join(PRED_DIR, "transformer_distilbert.csv")).query("setup == 'unseen'")
    # DistilBERT's answer: the majority vote of its 3 seeds.
    bert_vote = pd.concat([g.reset_index(drop=True).pred for _, g in bert.groupby("seed")], axis=1).mode(axis=1)[0]
    assert (svm.label.values == order.label.values).all(), "rows are not aligned"

    # Keep issues where both models give the same wrong label.
    d = order[["repo", "label", "title", "body"]].assign(svm=svm.pred.values, distilbert=bert_vote.values)
    both_wrong = d[(d.svm != d.label) & (d.distilbert != d.label) & (d.svm == d.distilbert)]
    counts = both_wrong.groupby(["label", "svm"]).size().sort_values(ascending=False)
    print(f"{len(both_wrong)} of {len(d)} unseen-project test issues are wrong in the same way for both models:")
    print(counts.rename("issues").to_string(), "\n")

    # Save a few 'bug labelled as question' examples per project.
    top = both_wrong[(both_wrong.label == "bug") & (both_wrong.svm == "question")]
    ex = top.groupby("repo").head(PER_REPO).copy()
    ex["body_start"] = ex.body.fillna("").str.replace(r"<!--.*?-->", " ", regex=True) \
                              .str.replace(r"\s+", " ", regex=True).str.strip().str[:300]
    ex = ex.rename(columns={"svm": "predicted"})[["repo", "label", "predicted", "title", "body_start"]]
    # Save the examples and the counts of each type of mistake.
    os.makedirs(STATS_DIR, exist_ok=True)
    ex.to_csv(os.path.join(STATS_DIR, "error_examples.csv"), index=False)
    counts.rename("issues").reset_index().rename(columns={"svm": "predicted"}) \
          .to_csv(os.path.join(STATS_DIR, "shared_errors.csv"), index=False)
    for r in ex.itertuples():
        print(f"[{r.repo}] {r.title}\n    {r.body_start[:200]}\n")
    print(f"Saved to {STATS_DIR}/error_examples.csv and shared_errors.csv")


if __name__ == "__main__":
    main()
