# Error analysis for the SVM and DistilBERT: confusion matrices, F1 per class and F1 per project.

import os

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.common import PRED_DIR, SETUPS, STATS_DIR

MODELS = {"tfidf_linear_svm": "Linear SVM", "transformer_distilbert": "DistilBERT"}
LABELS = ["bug", "feature", "question"]


# For each model and setup, count which labels get mixed up.
def main():
    cms, per_class, per_repo = [], [], []
    for f, name in MODELS.items():
        d = pd.read_csv(os.path.join(PRED_DIR, f"{f}.csv"))
        for setup in SETUPS:
            x = d[d.setup == setup]
            # Share of each true label that gets each predicted label.
            cm = confusion_matrix(x.label, x.pred, labels=LABELS, normalize="true")
            for i, true in enumerate(LABELS):
                cms.append({"model": name, "setup": setup, "true": true,
                            **{f"pred_{p}": cm[i, j] for j, p in enumerate(LABELS)}})
            # F1 for bug, feature and question separately.
            f1 = f1_score(x.label, x.pred, labels=LABELS, average=None)
            per_class.append({"model": name, "setup": setup, **dict(zip(LABELS, f1))})
            # F1 for each project.
            for repo, g in x.groupby("repo"):
                per_repo.append({"model": name, "setup": setup, "repo": repo,
                                 "macro_f1": f1_score(g.label, g.pred, average="macro")})

    # Save the three tables and print them.
    os.makedirs(STATS_DIR, exist_ok=True)
    pd.set_option("display.width", 160)
    for rows, fname in [(cms, "confusion_matrices.csv"), (per_class, "per_class_f1.csv"), (per_repo, "per_repo_f1.csv")]:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(STATS_DIR, fname), index=False)
        print(f"\n===== {fname} =====")
        if fname == "per_repo_f1.csv":
            print(df.pivot_table(index="repo", columns=["model", "setup"], values="macro_f1").round(3).to_string())
        else:
            print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
