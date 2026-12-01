# Quick data-quality check: compares the NLBSE'23 subset with the NLBSE'24 test set.

import pandas as pd

from src.common import load_test, load_train

# Text such as 'Issue type: Bug' that gives the label away.
LABEL_METADATA = r"(?:labels?|type|issue type|kind)\s*[:=]\s*[\[\('\"]*\s*(?:type-)?(?:bug|enhancement|feature|question|defect|improvement)\b"


# Share of letters that are not Latin (to spot non-English issues).
def non_latin_share(text):
    letters = [c for c in text if c.isalpha()]
    latin = sum("a" <= c <= "z" or "À" <= c <= "ɏ" for c in letters)
    return 1 - latin / max(len(letters), 1)


# Simple numbers for one dataset: size, length, very short issues, non-English issues, label hints.
def report(name, df):
    words = df.text.str.split().str.len()
    return {
        "dataset": name,
        "issues": len(df),
        "median words": int(words.median()),
        "under 5 words (%)": round((words < 5).mean() * 100, 2),
        "mostly non-Latin (%)": round((df.text.map(non_latin_share) > 0.5).mean() * 100, 2),
        "label metadata in text (%)": round(df.text.str.contains(LABEL_METADATA, regex=True).mean() * 100, 2),
    }


if __name__ == "__main__":
    rows = [report("NLBSE'23 subset (train)", load_train()), report("NLBSE'24 test", load_test())]
    print(pd.DataFrame(rows).set_index("dataset").T.astype(object).to_string())
