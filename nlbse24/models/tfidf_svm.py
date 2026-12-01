# TF-IDF + Linear SVM on every setup (run: python -m models.tfidf_svm).

from sklearn.svm import LinearSVC
from src.common import run_experiments, SEED

run_experiments("Linear SVM",
                lambda: LinearSVC(random_state=SEED))
