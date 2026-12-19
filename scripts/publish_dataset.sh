#!/usr/bin/env bash
# Called only after update, validation and API verification have succeeded.
set -euo pipefail
branch="${1:?Default branch is required}"
git check-ref-format --branch "$branch" >/dev/null
if ! git diff --cached --quiet; then
    echo "Unexpected staged changes. Refusing to commit." >&2
    exit 1
fi
if git diff --quiet -- data/cleaned_prices.csv; then
    echo "No new data: no commit or push."
    exit 0
fi
git diff --check -- data/cleaned_prices.csv
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -- data/cleaned_prices.csv
git commit -m "chore(data): refresh AgriLanka daily prices"
# No force push; conflicting concurrent changes must fail safely.
git push origin "HEAD:refs/heads/$branch"
