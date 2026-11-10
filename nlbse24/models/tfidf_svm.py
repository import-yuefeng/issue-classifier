# Member: Yuefeng
# TF-IDF + Linear SVM
from sklearn.svm import LinearSVC
from src.common import run_experiments, SEED

run_experiments("Linear SVM",
                lambda: LinearSVC(random_state=SEED))
