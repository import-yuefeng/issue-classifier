# TF-IDF + Random Forest, trained on NLBSE'23 (same settings as nlbse24/models/tfidf_random_forest.py)
from sklearn.ensemble import RandomForestClassifier
from src.common import run_experiments, SEED

run_experiments("Random Forest",
                lambda: RandomForestClassifier(n_estimators=100, random_state=SEED))
