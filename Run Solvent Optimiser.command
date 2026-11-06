#!/bin/bash
# Double-click launcher for macOS. Everything it installs lives inside this folder
# (.runtime for the tools and Python, .venv for the packages), so nothing system-wide is touched.
set -o pipefail
cd "$(dirname "$0")" || exit 1

RUNTIME="$PWD/.runtime"
export UV_CACHE_DIR="$RUNTIME/cache"
export UV_PYTHON_INSTALL_DIR="$RUNTIME/python"
export UV_PYTHON_PREFERENCE=only-managed  # never use a Python installed elsewhere on this Mac
export UV_PYTHON=3.13

fail() {
    echo
    echo "$1"
    read -n 1 -s -r -p "Press any key to close this window."
    exit 1
}

if [ ! -x "$RUNTIME/uv" ]; then
    echo "First run: downloading the tools this app needs. This needs internet and can take a few minutes."
    case "$(uname -m)" in
        arm64) target=aarch64-apple-darwin ;;
        *) target=x86_64-apple-darwin ;;
    esac
    mkdir -p "$RUNTIME"
    curl -fL "https://github.com/astral-sh/uv/releases/latest/download/uv-$target.tar.gz" \
        | tar -xz -C "$RUNTIME" --strip-components=1 \
        || fail "Download failed. Check your internet connection and try again."
fi

echo "Starting Solvent Optimiser. Your browser will open shortly."
echo "Keep this window open while you use the app. Close it to stop the app."
"$RUNTIME/uv" run --frozen --no-dev streamlit run streamlit_app.py \
    || fail "Something went wrong (see the messages above)."
