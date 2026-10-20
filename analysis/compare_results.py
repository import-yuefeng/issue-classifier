# Combines everyone's results into one table for the progress report
#   python -m analysis.compare_results
import glob
import os
import pandas as pd

from src.common import SCORES_DIR, SETUPS

pd.set_option("display.width", 160)
df = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(SCORES_DIR, "*.csv")))
summary = df.groupby(["model", "setup"]).mean(numeric_only=True).round(3)
f1 = summary["macro_f1"].unstack()
f1 = f1[[s for s in SETUPS if s in f1]]
if {"mixed", "unseen"} <= set(f1):
    # same amount of training data, only difference is whether the test project was seen
    f1["unseen_gap"] = (f1["mixed"] - f1["unseen"]).round(3)
print("Macro F1:\n", f1, "\n")
print("Cost (within-project):\n",
      summary.xs("within", level="setup")[["train_time_s", "predict_ms_per_issue", "model_size_mb"]])
