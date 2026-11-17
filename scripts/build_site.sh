#!/bin/bash
# Assemble the static website into _site/ (or the folder given as the first argument).
# The in-browser app (stlite/index.html) fetches the Python files from one level up,
# so they are copied to the matching places: there is still a single copy of the code.
set -euo pipefail
cd "$(dirname "$0")/.."

site="${1:-_site}"
rm -rf "$site"
mkdir -p "$site/stlite" "$site/tests/data"

cp stlite/index.html "$site/stlite/"
cp streamlit_app.py blend_search.py "$site/"
cp tests/data/hsp_solvents.csv "$site/tests/data/"

# The site's front page just forwards to the app. The documentation can replace this later.
cat > "$site/index.html" <<'EOF'
<!doctype html>
<meta charset="UTF-8" />
<meta http-equiv="refresh" content="0; url=stlite/" />
<title>Solvent Optimiser</title>
<a href="stlite/">Open the Solvent Optimiser</a>
EOF
