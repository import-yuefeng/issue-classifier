# TF-IDF + Random Forest trained on 1.2k, 5k, 20k and 50k NLBSE'23 issues (run: python -m models.tfidf_random_forest).

from sklearn.ensemble import RandomForestClassifier
from src.common import run_experiments, SEED

run_experiments("Random Forest",
                lambda: RandomForestClassifier(n_estimators=100, random_state=SEED))
