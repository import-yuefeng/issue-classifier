# TF-IDF + Linear SVM, trained on NLBSE'23 (same settings as nlbse24/models/tfidf_svm.py)
from sklearn.svm import LinearSVC
from src.common import run_experiments, SEED

run_experiments("Linear SVM",
                lambda: LinearSVC(random_state=SEED))
