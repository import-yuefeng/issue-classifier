"""
Data loading for the NLBSE'23 experiments.

Training data: the NLBSE'23 50k subset (see data/README.md).
Test data:     the NLBSE'24 test set, exactly as in nlbse24/ (1,497 issues).

Text cleaning is NOT redefined here: clean() and load_data() are imported from
nlbse24/src/common.py, so NLBSE'23 training text and NLBSE'24 test text are
processed identically and results are comparable with the main study.
"""
import importlib.util
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NLBSE24_DIR = os.path.join(HERE, "..", "..", "nlbse24")
SUBSET_FILE = os.path.join(HERE, "..", "data", "nlbse23_subset_50k.csv.gz")

SIZES = (1_200, 5_000, 20_000, 50_000)   # learning-curve training sizes

# Load nlbse24/src/common.py under its own name (both folders have a "src" package)
_spec = importlib.util.spec_from_file_location("nlbse24_common", os.path.join(NLBSE24_DIR, "src", "common.py"))
nlbse24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nlbse24)
nlbse24.DATA_DIR = os.path.join(NLBSE24_DIR, "data")
clean = nlbse24.clean
SEED = nlbse24.SEED


def load_train(n=50_000):
    """First n issues of the shuffled subset, balanced across labels (±1), with a cleaned 'text' column."""
    df = pd.read_csv(SUBSET_FILE, dtype={"title": str, "body": str}).fillna({"title": "", "body": ""})
    df = df.groupby("label").head(-(-n // 3)).head(n)        # nested: smaller sizes are subsets of larger ones
    df["text"] = [clean(t, b) for t, b in zip(df.title, df.body)]
    return df.reset_index(drop=True)


def load_test():
    """The NLBSE'24 test set, loaded and cleaned by the nlbse24 code itself."""
    _, test = nlbse24.load_data()
    return test
