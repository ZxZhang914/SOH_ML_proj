#!/usr/bin/env bash
# Deploy the committed `main` tree to the Hugging Face Space.
#
# The Space rejects binary files unless they are stored with Xet, and the history of `main`
# contains binary report figures (and older binary model files) that the app does not need.
# So `git push hf main` does not work. Instead this script makes one commit whose tree is
# the tree of `main` without the paths in EXCLUDE, with the Space's current head as parent,
# and pushes that. `main` itself is not changed and no force push is needed.
#
# Usage (from the repo root):
#   bash scripts/deploy_hf.sh --dry-run   # build the commit and show what would change
#   bash scripts/deploy_hf.sh             # build and push it
set -euo pipefail

REMOTE=hf
SOURCE=${DEPLOY_SOURCE:-main}   # any commit; defaults to main
EXCLUDE=(reports/figures)   # binary files the app does not use

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

git fetch --quiet "$REMOTE" main
parent=$(git rev-parse FETCH_HEAD)

# Build the tree in a throw-away index, so the working tree and the real index are untouched.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export GIT_INDEX_FILE="$tmp/index"
git read-tree "$SOURCE"
git rm -r --cached --quiet --ignore-unmatch "${EXCLUDE[@]}"
tree=$(git write-tree)
unset GIT_INDEX_FILE

if [[ "$tree" == "$(git rev-parse "$parent^{tree}")" ]]; then
    echo "The Space already serves this tree; nothing to deploy."
    exit 0
fi

# Refuse new binary files: the Space would reject the push.
binary=$(git diff --numstat "$parent" "$tree" | awk '$1 == "-" && $2 == "-" {print $3}')
if [[ -n "$binary" ]]; then
    echo "These binary files would be added; store them as text or add them to EXCLUDE:" >&2
    echo "$binary" | sed 's/^/  /' >&2
    exit 1
fi

src=$(git rev-parse --short "$SOURCE")
commit=$(git commit-tree "$tree" -p "$parent" \
    -m "Deploy $src from $SOURCE" \
    -m "Tree of $SOURCE at $src without: ${EXCLUDE[*]}. Built by scripts/deploy_hf.sh.")

echo "Space head:  $(git log --oneline -1 "$parent")"
echo "Deploying:   $(git log --oneline -1 "$SOURCE")"
git diff --stat "$parent" "$commit" | tail -1
if (( DRY_RUN )); then
    echo "Dry run: built $commit, not pushed."
else
    git push "$REMOTE" "$commit:refs/heads/main"
fi
