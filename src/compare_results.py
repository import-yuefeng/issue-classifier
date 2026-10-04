# Combines everyone's results into one table for the progress report
import glob
import pandas as pd

df = pd.concat(pd.read_csv(f) for f in glob.glob("results/tfidf_*.csv"))
summary = df.groupby(["model", "setup"]).mean(numeric_only=True).round(3)
f1 = summary["macro_f1"].unstack()
f1["drop"] = (f1["within"] - f1["unseen"]).round(3)
print("Macro F1:\n", f1, "\n")
print("Cost (within-project):\n",
      summary.xs("within", level="setup")[["train_time_s", "predict_ms_per_issue", "model_size_mb"]])
