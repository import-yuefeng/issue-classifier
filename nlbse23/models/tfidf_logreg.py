# TF-IDF + Logistic Regression trained on 1.2k, 5k, 20k and 50k NLBSE'23 issues (run: python -m models.tfidf_logreg).

from sklearn.linear_model import LogisticRegression
from src.common import run_experiments, SEED

run_experiments("Logistic Regression",
                lambda: LogisticRegression(max_iter=2000, random_state=SEED))
