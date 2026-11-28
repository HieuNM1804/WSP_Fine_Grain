#!/usr/bin/env bash
# Prepare WSP-FG on a Kaggle GPU notebook (run from the notebook; idempotent).
#   bash wsp_fg/setup_kaggle.sh /kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dataset="${1:-/kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg}"
python="${WSP_GPU_PYTHON:-$(command -v python3)}"
weights="$PWD/ViT-B-32.pt"

if [[ ! -d "$dataset/sketch" || ! -d "$dataset/photo" ]]; then
    printf 'Missing dataset: %s must contain sketch/ and photo/\n' "$dataset" >&2
    exit 1
fi

echo "== GPU Python: $python"
if ! "$python" -c 'import ftfy, regex' 2>/dev/null; then
    "$python" -m pip install -q --no-cache-dir ftfy regex
fi
"$python" -c 'import torch, torchvision, numpy, scipy, sklearn, pandas, PIL; assert torch.cuda.is_available(); print("torch", torch.__version__, "|", torch.cuda.device_count(), "x", torch.cuda.get_device_name())'

echo "== Sandbox (bubblewrap if the container allows it, else plain mode)"
if ! command -v bwrap >/dev/null; then
    (apt-get install -y -qq bubblewrap >/dev/null 2>&1 || \
     (apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq bubblewrap >/dev/null 2>&1)) || true
fi
for module in sympy networkx safetensors; do
    "$python" -c "import $module" 2>/dev/null || "$python" -m pip install -q --no-cache-dir "$module"
done
(cd wsp_fg/harness && "$python" -c 'import kernel_client as k; print("sandbox mode:", "bwrap" if k.bwrap_available() else "plain (bubblewrap unavailable here)")')

echo "== Claude Code CLI"
if [[ ! -x .kaggle-tools/node_modules/.bin/claude ]]; then
    npm install --prefix "$PWD/.kaggle-tools" --no-fund --no-audit --loglevel=error @anthropic-ai/claude-code
fi
.kaggle-tools/node_modules/.bin/claude --version

echo "== CLIP ViT-B/32 weights"
"$python" -c 'import os; from clip.clip import _download, _MODELS; print(_download(_MODELS["ViT-B/32"], os.getcwd()))'

echo "== Practice split and task"
OMP_NUM_THREADS=8 "$python" wsp_fg/prepare.py --root "$dataset" --weights "$weights"

echo "== Unit tests"
"$python" -m pytest tests -q
