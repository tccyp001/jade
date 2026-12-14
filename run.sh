#!/usr/bin/env bash
# Start jade's OpenAI-compatible server in the foreground (Ctrl-C stops it). Run ./setup.sh once first.
#
#   ./run.sh                    text only, http://127.0.0.1:8087/v1, model id Qwen4-35B-A3B
#   ./run.sh --vision           also accept images (the vision tower on a second GPU if there is one, else on the one
#                               GPU when it has 48 GB or more (RTX PRO 6000), else the CPU;
#                               needs ./setup.sh --vision)
#   ./run.sh --port 9000        another port (or JADE_PORT); --host 0.0.0.0 listens on every interface (no auth!)
#
# Settings come from the environment: JADE_DATA (the weights, default ~/jade-data), QWEN4_MAX_CTX (context length,
# default 262144), and the rest in docs/ENV.md. The engine uses CUDA device 0, the RTX 5090.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
export JADE_ROOT=$ROOT
export JADE_DATA=${JADE_DATA:-$HOME/jade-data}
export JADE_PORT=${JADE_PORT:-8087}
export JADE_HOST=${JADE_HOST:-127.0.0.1}
VISION=0
args=()
while [ $# -gt 0 ]; do
    case $1 in
        --vision) VISION=1; shift ;;
        --port) JADE_PORT=${2:?--port needs a number}; shift 2 ;;
        --host) JADE_HOST=${2:?--host needs an address}; shift 2 ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) args+=("$1"); shift ;;
    esac
done

die() { printf 'error: %s\n' "$1" >&2; shift; for l in "$@"; do printf '       %s\n' "$l" >&2; done; exit 1; }
[ -x "$ROOT/jade" ] || die "./jade is not built." "Run ./setup.sh first."
[ -x "$ROOT/.venv/bin/python" ] || die "no .venv." "Run ./setup.sh first."
[ -s "$JADE_DATA/Qwen4-35B-A3B-${JADE_GGUF:-UD-Q4_K_XL}-00002-of-00002.gguf" ] && [ -s "$JADE_DATA/dflash2/model.safetensors" ] ||
    die "the weights are not in $JADE_DATA." "Run ./setup.sh (or set JADE_DATA to where they are)."
if (exec 3<>"/dev/tcp/127.0.0.1/$JADE_PORT") 2>/dev/null; then
    die "port $JADE_PORT is already in use (is jade.service running? systemctl status jade)." \
        "Stop that, or pick another port: ./run.sh --port 8090"
fi

# The engine always runs on device 0 (CUDA numbers the fastest GPU first: the 5090).
export JADE_ENGINE_CMD=${JADE_ENGINE_CMD:-"env CUDA_VISIBLE_DEVICES=0 $ROOT/jade --serve"}
if [ $VISION = 1 ]; then
    "$ROOT/.venv/bin/python" -c 'import torch, safetensors, PIL, numpy' 2>/dev/null ||
        die "image input needs torch and friends in .venv." "Run ./setup.sh --vision"
    [ -s "$JADE_DATA/vision/visual.safetensors" ] || die "no vision weights in $JADE_DATA/vision." "Run ./setup.sh --vision"
    # The server sees every GPU: with two or more, the tower takes the last one; with one of 48 GB or more it shares
    # that GPU with the engine; else it runs on the CPU.
    export JADE_VISION=1
else
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi

echo "jade: http://$JADE_HOST:$JADE_PORT/v1 (model Qwen4-35B-A3B, data $JADE_DATA$([ $VISION = 1 ] && echo ', image input on'))"
echo "      loading takes up to a minute (a few minutes the first time); GET /health answers 200 when ready"
exec "$ROOT/server/run.sh" ${args[@]+"${args[@]}"}
