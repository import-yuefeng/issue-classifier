# Data augmentation: makes extra copies of training issues with small random changes; each copy keeps its label.

import re

import numpy as np
import pandas as pd

SEED = 42
# Chance of dropping a template heading, and an '(automated)' template section.
P_HEADING = 0.5
P_AUTOMATED = 0.5
# Chance of deleting a word, and how many word pairs to swap per 20 words.
P_DELETE = 0.1
N_SWAPS_PER_20 = 1
# Placeholder words that are never deleted or moved.
PROTECTED = {"codetoken", "urltoken", "projecttoken"}

# Project names (react, vscode, tensorflow, opencv, bitcoin and short forms) to hide.
PROJECT_NAMES = re.compile(
    r"\breact(?:js|-dom|-devtools(?:-core)?)?\b|\bvs ?code\b|visual studio code"
    r"|\btensorflow\b|\btf\b|\bopencv\b|\bcv2\b|\bbitcoin(?:-core)?\b", re.I)
# A markdown heading line, like '### Repro steps'.
HEADING = re.compile(r"^\s*#{1,6}\s")


# Randomly drop template headings, and sometimes whole '(automated)' sections.
def drop_template(body, rng):
    lines, out, skipping = body.split("\n"), [], False
    for line in lines:
        if HEADING.match(line):
            skipping = "(automated)" in line.lower() and rng.random() < P_AUTOMATED
            if skipping or rng.random() < P_HEADING:
                continue
        elif skipping:
            continue
        out.append(line)
    return "\n".join(out)


# Replace project names with one shared word.
def mask_projects(text):
    return PROJECT_NAMES.sub("projecttoken", text)


# Randomly delete about 10% of the words.
def delete_words(words, rng):
    kept = [w for w in words if w in PROTECTED or rng.random() >= P_DELETE]
    return kept or words


# Randomly swap one pair of words per 20 words.
def swap_words(words, rng):
    words = list(words)
    free = [i for i, w in enumerate(words) if w not in PROTECTED]
    for _ in range(len(words) // 20 * N_SWAPS_PER_20 if len(free) > 1 else 0):
        i, j = rng.choice(free, 2, replace=False)
        words[i], words[j] = words[j], words[i]
    return words


# Make one augmented copy of an issue.
def augment_issue(title, body, rng, clean):
    title, body = mask_projects(title), mask_projects(drop_template(body, rng))
    words = clean(title, body).split()
    return " ".join(swap_words(delete_words(words, rng), rng))


# Make n copies of every issue; the seed makes the copies the same every time.
def augment_frame(df, clean, n_copies=2, seed=SEED):
    rows = []
    for copy in range(1, n_copies + 1):
        for i, r in enumerate(df.itertuples(index=False)):
            rng = np.random.default_rng([seed, copy, i])
            rows.append({**r._asdict(), "copy": copy,
                         "text": augment_issue(r.title or "", r.body or "", rng, clean)})
    return pd.DataFrame(rows)
