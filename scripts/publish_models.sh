#!/usr/bin/env bash
set -euo pipefail
branch="${1:?Default branch required}"
git check-ref-format --branch "$branch" >/dev/null
if ! git diff --cached --quiet; then
    echo "Unexpected staged changes; refusing publication." >&2
    exit 1
fi
# Explicitly inspect approval, not just working tree modifications.
decision=$(python -c 'import json; print(json.load(open(".retraining/decision.json"))["decision"])')
if [ "$decision" != "promote" ]; then
    echo "No model publication: $decision"
    exit 0
fi
files=()
for v in tomato carrot beans cabbage brinjal; do
    for h in 1 7; do files+=("models/final_v5/${v}_${h}day.pkl"); done
done
files+=("reports/weekly_retraining.json")
git add -- "${files[@]}"
if git diff --cached --quiet; then
    echo "No changed artifacts."
    exit 0
fi
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit -m "chore(ml): promote verified weekly model bundle"
git push origin "HEAD:refs/heads/$branch"
