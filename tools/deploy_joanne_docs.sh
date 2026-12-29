#!/usr/bin/env bash
# With the docs environment active, run tools/deploy_joanne_docs.sh [--publish].
# Build the pushed branch only. Rerun after a main deployment replaces gh-pages.
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --publish ) ]]; then
    echo "Usage: $0 [--publish]" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
branch=joanne-feature1
remote=$(git remote get-url origin)
url=https://mctp.github.io/cerberus/$branch/
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
pages=$work/pages
preview=$pages/$branch

git clone -q --single-branch --branch gh-pages --depth 1 "$remote" "$pages"
if [[ -L "$preview" || ( -e "$preview" && ! -f "$preview/preview-commit.txt" ) ]]; then
    echo "Refusing to replace an existing site at $url" >&2
    exit 1
fi

# Keep the history for the revision-date plugin and reuse local Git objects.
git clone -q --single-branch --branch "$branch" --reference "$PWD" "$remote" "$work/source"
cd "$work/source"
revision=$(git rev-parse HEAD)

# Adjust only the temporary copy, including the standalone map and LLM links.
sed -i "s|^site_name: .*|site_name: Cerberus ($branch)|
        s|^site_url: .*|site_url: $url|
        s|^repo_url: .*|repo_url: https://github.com/mctp/cerberus/tree/$branch|" mkdocs.yml
sed -i -E "s@(github.com/mctp/cerberus/(blob|tree))/main/@\1/$branch/@g" \
    docs/*.md docs/workflow_map.html docs/llms*.txt
sed -i "s|https://mctp.github.io/cerberus|${url%/}|g" docs/llms*.txt
python -m mkdocs build --strict --site-dir "$preview"
echo "$revision" > "$preview/preview-commit.txt"

cd "$pages"
git add -A -- "$branch/"
git diff --cached --shortstat
echo "Source: $branch at $revision"
if [[ ${1:-} == --publish ]] && ! git diff --cached --quiet; then
    git commit -qm "docs: publish $branch preview from ${revision:0:12}" -- "$branch/"
    git push origin HEAD:refs/heads/gh-pages
fi
echo "Preview URL: $url"
