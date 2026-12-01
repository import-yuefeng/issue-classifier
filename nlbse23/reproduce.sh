#!/usr/bin/env bash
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
python -m src.build_augmented
