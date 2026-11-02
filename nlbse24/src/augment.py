"""
Text data augmentation for issue classification, shared by nlbse24/ and nlbse23/.

Each augmented copy keeps the original label. Steps on the raw title + body:
  1. template dropout: drop template section headings ("### Repro steps") and, sometimes,
     whole automated sections ("### DevTools version (automated)" + its content)
  2. project masking: replace project names (react, vscode, tensorflow, ...) with "projecttoken"
These target the unseen-project problem: models learn each project's template and name
instead of the issue description.
"""
import re

import numpy as np

SEED = 42
P_HEADING = 0.5       # chance of dropping each template heading line
P_AUTOMATED = 0.5     # chance of dropping each "(automated)" section with its content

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
