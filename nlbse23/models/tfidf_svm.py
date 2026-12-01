# TF-IDF + Linear SVM trained on 1.2k, 5k, 20k and 50k NLBSE'23 issues (run: python -m models.tfidf_svm).

from sklearn.svm import LinearSVC
from src.common import run_experiments, SEED

run_experiments("Linear SVM",
                lambda: LinearSVC(random_state=SEED))
