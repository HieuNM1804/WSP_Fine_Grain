#!/usr/bin/env bash
# Prepare WSP-FG on a Kaggle GPU notebook (idempotent). Works with Internet on or off:
#   bash wsp_fg/setup_kaggle.sh /kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg
# With Internet off, code, CLIP weights and missing wheels arrive through the VS Code bridge
# (python wsp_fg/local/relay.py push | weights | deps), and the editor runs on your machine (WSP_BACKEND=relay).
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dataset="${1:-/kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg}"
python="${WSP_GPU_PYTHON:-$(command -v python3)}"
backend="${WSP_BACKEND:-claude-code}"
weights="$PWD/ViT-B-32.pt"
sha=40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af

if [[ ! -d "$dataset/sketch" || ! -d "$dataset/photo" ]]; then
    printf 'Missing dataset: %s must contain sketch/ and photo/\n' "$dataset" >&2
    exit 1
fi
if "$python" -c 'import urllib.request as u; u.urlopen("https://pypi.org", timeout=8)' 2>/dev/null; then
    online=1
else
    online=0
fi
echo "== Internet: $([[ $online == 1 ]] && echo on || echo off), editor backend: $backend"

echo "== GPU Python: $python"
if [[ -d wheels ]] && ls wheels/*.whl >/dev/null 2>&1; then
    "$python" -m pip install -q --no-index --find-links wheels wheels/*.whl || true
fi
missing=$("$python" -c '
import importlib.util as u
print(" ".join(m for m in ("ftfy", "regex", "sympy", "networkx", "safetensors") if u.find_spec(m) is None))')
if [[ -n "$missing" ]]; then
    if [[ $online == 1 ]]; then
        "$python" -m pip install -q --no-cache-dir $missing
    else
        echo "Missing Python packages: $missing. Run on your machine: python wsp_fg/local/relay.py deps" >&2
        if [[ "$missing" == *ftfy* || "$missing" == *regex* ]]; then
            exit 1
        fi
    fi
fi
"$python" -c 'import torch, torchvision, numpy, scipy, sklearn, pandas, PIL, ftfy, regex; assert torch.cuda.is_available(); print("torch", torch.__version__, "|", torch.cuda.device_count(), "x", torch.cuda.get_device_name())'

echo "== Sandbox (bubblewrap if the container allows it, else plain mode)"
if ! command -v bwrap >/dev/null && [[ $online == 1 ]]; then
    (apt-get install -y -qq bubblewrap >/dev/null 2>&1 || \
     (apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq bubblewrap >/dev/null 2>&1)) || true
fi
(cd wsp_fg/harness && "$python" -c 'import kernel_client as k; print("sandbox mode:", "bwrap" if k.bwrap_available() else "plain (bubblewrap unavailable here)")')

if [[ "$backend" == claude-code ]]; then
    echo "== Claude Code CLI"
    if [[ ! -x .kaggle-tools/node_modules/.bin/claude ]]; then
        npm install --prefix "$PWD/.kaggle-tools" --no-fund --no-audit --loglevel=error @anthropic-ai/claude-code
    fi
    .kaggle-tools/node_modules/.bin/claude --version
fi

echo "== CLIP ViT-B/32 weights"
if [[ ! -f "$weights" ]]; then
    found=$(find /kaggle/input -maxdepth 6 -name ViT-B-32.pt -type f 2>/dev/null | head -1 || true)
    if [[ -n "$found" ]]; then
        ln -sfn "$found" "$weights"
    elif [[ $online == 1 ]]; then
        "$python" -c 'import os; from clip.clip import _download, _MODELS; _download(_MODELS["ViT-B/32"], os.getcwd())'
    else
        echo "No ViT-B-32.pt. Run on your machine: python wsp_fg/local/relay.py weights" >&2
        exit 1
    fi
fi
echo "$sha  $weights" | sha256sum -c -

echo "== Practice split and task"
OMP_NUM_THREADS=8 "$python" wsp_fg/prepare.py --root "$dataset" --weights "$weights"

echo "== Unit tests"
"$python" -m pytest tests -q -p no:cacheprovider
