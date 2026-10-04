# Member 3 - TF-IDF + Random Forest
from sklearn.ensemble import RandomForestClassifier
from common import run_experiments, SEED

run_experiments("Random Forest",
                lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))
