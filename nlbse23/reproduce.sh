#!/usr/bin/env bash
# Re-runs everything, from nlbse23/:  ./reproduce.sh (~5 h)  |  ./reproduce.sh --fast (~9 min)
# Uses the committed 50k subset (rebuild: python -m src.build_subset).
set -euo pipefail
cd "$(dirname "$0")"

python -m src.check_quality
for model in tfidf_logreg tfidf_svm tfidf_random_forest; do
    python -m models.$model
done

if [[ "${1:-}" != "--fast" ]]; then
    python -m models.transformer
fi

python -m analysis.compare_with_nlbse24
python -m src.build_augmented        # augmented training data (not used for training yet)
