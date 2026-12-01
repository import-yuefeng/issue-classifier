# TF-IDF + Random Forest with 100 trees on every setup (run: python -m models.tfidf_random_forest).

from sklearn.ensemble import RandomForestClassifier
from src.common import run_experiments, SEED

run_experiments("Random Forest",
                lambda: RandomForestClassifier(n_estimators=100, random_state=SEED))
