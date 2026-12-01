#!/usr/bin/env bash
# Re-runs the NLBSE'23 experiments in order. Use --fast to skip DistilBERT.
set -euo pipefail
cd "$(dirname "$0")"

# Data check, then the three TF-IDF models.
python -m src.check_quality
for model in tfidf_logreg tfidf_svm tfidf_random_forest; do
    python -m models.$model
done

# DistilBERT (slow, about 5 hours), skipped with --fast.
if [[ "${1:-}" != "--fast" ]]; then
    python -m models.transformer
fi

# Compare with the NLBSE'24 unseen setup, then build the augmented data.
python -m analysis.compare_with_nlbse24
python -m src.build_augmented
