#!/usr/bin/env bash
# Launch or resume a WSP-FG run with limits sized for a Kaggle GPU machine. Extra arguments go to the driver:
#   bash wsp_fg/run_kaggle.sh --task wsp_fg/tasks/sketchy_fg --run wsp_fg/runs/<run> --budget 50 --gpu 0
#   bash wsp_fg/run_kaggle.sh --run wsp_fg/runs/<run> --resume
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export TMPDIR="${TMPDIR:-/tmp}"
export DISABLE_AUTOUPDATER=1
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export WSP_CLAUDE_BIN="${WSP_CLAUDE_BIN:-$PWD/.kaggle-tools/node_modules/.bin/claude}"
backend="${WSP_BACKEND:-claude-code}"   # relay: the editor runs on your machine (wsp_fg/local/relay.py)
if [[ "$backend" == claude-code && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" && -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "Set CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY (Kaggle secret), or use WSP_BACKEND=relay." >&2
    exit 1
fi
exec "${WSP_GPU_PYTHON:-$(command -v python3)}" wsp_fg/harness/driver.py \
    --backend "$backend" --model "${WSP_MODEL:-claude-opus-5-5}" --effort "${WSP_EFFORT:-xhigh}" \
    --mem-gb "${WSP_MEM_GB:-48}" --min-free-ram-gb 16 --forward-ram-gb 24 --forward-gpu-gb 8 \
    --kernel-threads 16 --gpu-job-threads 8 --forward-workers 8 --eval-workers 8 --eval-batch-size 256 \
    --min-disk-gb "${WSP_MIN_DISK_GB:-20}" --work-quota-gb "${WSP_WORK_QUOTA_GB:-60}" --pass-gb "${WSP_PASS_GB:-20}" \
    --snapshot-dir "${WSP_SNAPSHOT_DIR:-/kaggle/working/wsp_snapshots}" \
    "$@"
