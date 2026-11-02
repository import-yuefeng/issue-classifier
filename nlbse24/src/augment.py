"""
Text data augmentation for issue classification, shared by nlbse24/ and nlbse23/.

Each augmented copy keeps the original label. Steps on the raw title + body:
  1. template dropout: drop template section headings ("### Repro steps") and, sometimes,
     whole automated sections ("### DevTools version (automated)" + its content)
  2. project masking: replace project names (react, vscode, tensorflow, ...) with "projecttoken"
These target the unseen-project problem: models learn each project's template and name
instead of the issue description. Then on the cleaned text (EDA-style, Wei & Zou 2019):
  3. random deletion: drop each word with probability P_DELETE
  4. random swap: swap N_SWAPS_PER_20 random word pairs per 20 words
Placeholder tokens (codetoken, urltoken, projecttoken) are never deleted or moved.
"""
import re

import numpy as np

SEED = 42
P_HEADING = 0.5       # chance of dropping each template heading line
P_AUTOMATED = 0.5     # chance of dropping each "(automated)" section with its content
P_DELETE = 0.1        # chance of deleting each ordinary word
N_SWAPS_PER_20 = 1    # word swaps per 20 words
PROTECTED = {"codetoken", "urltoken", "projecttoken"}

# Same project patterns as nlbse23/src/build_subset.py, plus common short forms
PROJECT_NAMES = re.compile(
    r"\breact(?:js|-dom|-devtools(?:-core)?)?\b|\bvs ?code\b|visual studio code"
    r"|\btensorflow\b|\btf\b|\bopencv\b|\bcv2\b|\bbitcoin(?:-core)?\b", re.I)
HEADING = re.compile(r"^\s*#{1,6}\s")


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


def mask_projects(text):
    return PROJECT_NAMES.sub("projecttoken", text)


def delete_words(words, rng):
    kept = [w for w in words if w in PROTECTED or rng.random() >= P_DELETE]
    return kept or words                                     # never return an empty issue


def swap_words(words, rng):
    words = list(words)
    free = [i for i, w in enumerate(words) if w not in PROTECTED]
    for _ in range(len(words) // 20 * N_SWAPS_PER_20 if len(free) > 1 else 0):
        i, j = rng.choice(free, 2, replace=False)
        words[i], words[j] = words[j], words[i]
    return words
