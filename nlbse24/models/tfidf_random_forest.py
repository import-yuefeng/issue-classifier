
# Snehal - TF-IDF + Random Forest
from sklearn.ensemble import RandomForestClassifier
from src.common import run_experiments, SEED

run_experiments("Random Forest",
                lambda: RandomForestClassifier(n_estimators=100, random_state=SEED))
