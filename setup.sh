#!/usr/bin/env bash
# jade setup: from a fresh clone to a server you can start. Safe to run again: every step skips what is already done.
#
#   ./setup.sh                  check the machine, build ./jade, create .venv, download the weights (~38 GB)
#   ./setup.sh --vision         also enable image input: torch in .venv and the vision tower's weights (0.9 GB)
#   ./setup.sh --service        also install and start the systemd unit jade.service (needs sudo)
#   ./setup.sh --check          only check the machine and report what each step would do; changes nothing
#
# Options:
#   --data DIR     where the weights go (default $JADE_DATA, else ~/jade-data)
#   --from DIR     reuse weights from an existing data directory (hard links on the same filesystem, else copies)
#   --cuda DIR     the CUDA toolkit to build with (default $CUDA, else the newest /usr/local/cuda-13*)
#   --gguf Q       the model file: UD-Q4_K_XL (default, 36 GB) or UD-Q6_K_XL (52 GB: experts in Q6_K, for a GPU of
#                  48 GB or more such as the RTX PRO 6000); also $JADE_GGUF. Start it with JADE_GGUF=Q ./run.sh
#   --dry-run      the same as --check
#   -h, --help     this help
#
# Needs: Linux, an NVIDIA RTX 5090 or RTX PRO 6000 (Blackwell, sm_120) with driver 580 or newer, the CUDA 13 toolkit, gcc with OpenMP, make, curl,
# python3 3.10 or newer, ~50 GB of free disk and 32 GB of RAM or more. Image input is optional and runs on a second
# GPU if there is one, else on the CPU.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
DATA=${JADE_DATA:-$HOME/jade-data}
CUDA_DIR=${CUDA:-}
VISION=0 SERVICE=0 CHECK=0 FROM=
PORT=8087

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
    case $1 in
        --vision) VISION=1; shift ;;
        --service) SERVICE=1; shift ;;
        --check|--dry-run) CHECK=1; shift ;;
        --data) DATA=${2:?--data needs a directory}; shift 2 ;;
        --from) FROM=${2:?--from needs a directory}; shift 2 ;;
        --cuda) CUDA_DIR=${2:?--cuda needs a directory}; shift 2 ;;
        --gguf) JADE_GGUF=${2:?--gguf needs UD-Q4_K_XL or UD-Q6_K_XL}; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1 (see ./setup.sh --help)" >&2; exit 2 ;;
    esac
done
DATA=${DATA/#\~/$HOME}

if [ -t 1 ]; then B=$'\e[1m' G=$'\e[32m' Y=$'\e[33m' R=$'\e[31m' N=$'\e[0m'; else B= G= Y= R= N=; fi
step() { printf '\n%s==> %s%s\n' "$B" "$*" "$N"; }
ok()   { printf '    %sok%s    %s\n' "$G" "$N" "$*"; }
info() { printf '          %s\n' "$*"; }
warn() { printf '    %swarn%s  %s\n' "$Y" "$N" "$*"; }
die()  {   # message, then lines of what to do
    printf '\n%serror:%s %s\n' "$R" "$N" "$1" >&2; shift
    for l in "$@"; do printf '       %s\n' "$l" >&2; done
    exit 1
}
gib() { awk -v b="$1" 'BEGIN { printf "%.1f GB", b / 1e9 }'; }
[ $CHECK = 1 ] && printf '%sCheck only (--check): nothing is changed.%s\n' "$B" "$N"

# ---------------------------------------------------------------------------------------------------------------------
step "Checking the machine"

[ "$(uname -s)" = Linux ] || die "jade runs on Linux only (this is $(uname -s))."
ok "Linux $(uname -r) ($(uname -m))"

command -v nvidia-smi >/dev/null || die "nvidia-smi not found: the NVIDIA driver is not installed." \
    "Install driver 580 or newer (the open kernel modules, which RTX 50-series cards need), e.g. on Ubuntu:" \
    "  sudo apt install nvidia-driver-580-open && sudo reboot"
gpus=$(nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version --format=csv,noheader 2>&1) ||
    die "nvidia-smi failed: the driver is installed but not working." "$gpus" "A reboot after a driver install usually fixes this."
NGPU=$(printf '%s\n' "$gpus" | grep -c .)
driver=$(printf '%s\n' "$gpus" | head -1 | awk -F', ' '{print $5}')
[ "${driver%%.*}" -ge 580 ] 2>/dev/null || die "NVIDIA driver $driver is too old: CUDA 13 needs 580 or newer." \
    "Install a newer driver, e.g. sudo apt install nvidia-driver-580-open && sudo reboot"
ok "NVIDIA driver $driver"
sm120=$(printf '%s\n' "$gpus" | awk -F', ' '$3 == "12.0"')
[ -n "$sm120" ] || die "no RTX 5090 (compute capability 12.0) found. The GPUs here:" "$gpus" \
    "jade's kernels are written for the RTX 5090 (sm_120) and do not run on older GPUs."
gpu=$(printf '%s\n' "$sm120" | head -1)
gname=$(printf '%s' "$gpu" | awk -F', ' '{print $2}'); gidx=${gpu%%,*}
case $gname in
    *5090*) ok "$gname, $(printf '%s' "$gpu" | awk -F', ' '{print $4}')" ;;
    *"RTX PRO 6000"*) ok "$gname, $(printf '%s' "$gpu" | awk -F', ' '{print $4}') (the PLE table goes into VRAM, the K/V cache stays bf16 to 2M)" ;;
    *) warn "$gname is sm_120 but not an RTX 5090 or RTX PRO 6000: jade is tested on those two only; it may not work" ;;
esac
if [ "$NGPU" -gt 1 ]; then
    info "$NGPU GPUs: the engine uses CUDA device 0 (CUDA numbers the fastest card first, normally the 5090)"
    [ "$gidx" = 0 ] || info "(nvidia-smi lists it as $gidx: nvidia-smi orders by PCI bus, CUDA by speed)"
    [ $VISION = 1 ] && info "image input will run on the other GPU"
elif [ $VISION = 1 ]; then
    gmem=$(printf '%s' "$gpu" | awk -F', ' '{print $4 + 0}')   # MiB
    if [ "$gmem" -ge 49152 ]; then info "one GPU of $((gmem / 1024)) GiB: image input will run on it, beside the engine"
    else info "one GPU: image input will run on the CPU (about 1.5 s for a 500-token screenshot)"; fi
fi

for t in make gcc curl sha256sum; do
    command -v $t >/dev/null || die "$t not found." "On Ubuntu/Debian: sudo apt install build-essential curl coreutils"
done
printf '#include <omp.h>\nint main(void) { return omp_get_max_threads() < 0; }\n' |
    gcc -fopenmp -x c - -o /dev/null 2>/dev/null || die "gcc cannot build with OpenMP (-fopenmp)." \
    "On Ubuntu/Debian: sudo apt install build-essential (libgomp comes with gcc)"
ok "gcc $(gcc -dumpversion) with OpenMP"

if [ -z "$CUDA_DIR" ]; then
    CUDA_DIR=$(ls -d /usr/local/cuda-13* 2>/dev/null | sort -V | tail -1 || true)
    if [ -z "$CUDA_DIR" ] && command -v nvcc >/dev/null; then CUDA_DIR=$(dirname "$(dirname "$(command -v nvcc)")"); fi
    [ -n "$CUDA_DIR" ] || CUDA_DIR=/usr/local/cuda
fi
[ -x "$CUDA_DIR/bin/nvcc" ] || die "no CUDA toolkit at $CUDA_DIR (no bin/nvcc)." \
    "Install the CUDA 13 toolkit (https://developer.nvidia.com/cuda-downloads, e.g. sudo apt install cuda-toolkit-13-0)," \
    "or point to one: ./setup.sh --cuda /path/to/cuda-13.x"
cuda_ver=$("$CUDA_DIR/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p')
[ "${cuda_ver%%.*}" -ge 13 ] 2>/dev/null || die "the CUDA toolkit at $CUDA_DIR is $cuda_ver; jade needs 13 or newer." \
    "Install the CUDA 13 toolkit, or point to one: ./setup.sh --cuda /usr/local/cuda-13.x"
ok "CUDA $cuda_ver at $CUDA_DIR"

PY=python3
command -v $PY >/dev/null || die "python3 not found." "On Ubuntu/Debian: sudo apt install python3 python3-venv"
pyver=$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')
$PY -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "python3 is $pyver; the server needs 3.10 or newer." \
    "Install a newer Python and put it first on PATH."
ok "Python $pyver"

mem=$(awk '/^MemTotal:/ { print $2 * 1024 }' /proc/meminfo)
[ "$mem" -ge 16000000000 ] || die "$(gib "$mem") of RAM: jade keeps an 11.5 GB table in pinned memory and needs 16 GB at the very least (32 GB or more recommended)."
if [ "$mem" -lt 32000000000 ]; then warn "$(gib "$mem") of RAM: 11.5 GB of it stays pinned while jade runs; 32 GB or more is recommended"
else ok "$(gib "$mem") of RAM (11.5 GB of it stays pinned while jade runs)"; fi

# Disk: the files that are not there yet (by size), plus the engine's requant/ cache (~14 GB, written at first start).
need=0
export JADE_GGUF=${JADE_GGUF:-UD-Q4_K_XL}
case $JADE_GGUF in
    UD-Q4_K_XL) s1=24719106144 s2=11520258240 ;;
    UD-Q6_K_XL) s1=30450999392 s2=21760487616 ;;
    *) die "--gguf $JADE_GGUF: jade knows UD-Q4_K_XL and UD-Q6_K_XL." ;;
esac
want=("Qwen4-35B-A3B-$JADE_GGUF-00001-of-00002.gguf $s1" "Qwen4-35B-A3B-$JADE_GGUF-00002-of-00002.gguf $s2"
      "dflash2/model.safetensors 790326352")
[ $VISION = 1 ] && want+=("vision/visual.safetensors 893182280")
for w in "${want[@]}"; do
    f=${w% *} size=${w#* }
    have=$(stat -c %s "$DATA/$f" 2>/dev/null || stat -c %s "$DATA/$f.part" 2>/dev/null || echo 0)
    [ "$have" = "$size" ] && continue
    [ -n "$FROM" ] && [ "$(stat -c %s "$FROM/$f" 2>/dev/null || echo 0)" = "$size" ] && continue   # linked, not copied
    need=$((need + size - have))
done
[ -n "$(ls -A "$DATA/requant" 2>/dev/null)" ] || need=$((need + 14000000000))
d=$DATA; while [ ! -d "$d" ]; do d=$(dirname "$d"); done
free=$(df -PB1 "$d" | awk 'NR == 2 { print $4 }')
if [ "$need" -eq 0 ]; then ok "disk: the weights and the cache are already in $DATA"
elif [ "$free" -ge $((need + 2000000000)) ]; then ok "disk: $(gib "$need") more needed in $DATA, $(gib "$free") free"
else die "not enough disk in $d: $(gib "$need") more are needed (weights and the engine's cache), $(gib "$free") are free." \
    "Free some space, or choose another place for the weights: ./setup.sh --data /big/disk/jade-data"; fi
[ -n "$FROM" ] && info "(--from $FROM: files on the same filesystem are hard-linked and take no space)"

# ---------------------------------------------------------------------------------------------------------------------
step "Building the engine (make CUDA=$CUDA_DIR)"
if make -C "$ROOT" -q CUDA="$CUDA_DIR" >/dev/null 2>&1; then
    ok "./jade is up to date"
elif [ $CHECK = 1 ]; then
    info "would build ./jade (a few minutes)"
else
    make -C "$ROOT" -j"$(nproc)" CUDA="$CUDA_DIR" ||
        die "the build failed (above)." "Check that $CUDA_DIR is a complete CUDA 13 toolkit, then run ./setup.sh again."
    ok "built ./jade"
fi
if [ -x "$ROOT/jade" ] && ldd "$ROOT/jade" | grep -q 'not found'; then
    die "./jade cannot find its CUDA runtime library:" "$(ldd "$ROOT/jade" | grep 'not found')" \
        "Rebuild against your toolkit (rm -f jade && ./setup.sh --cuda DIR), or add DIR/lib64 to LD_LIBRARY_PATH."
fi

# ---------------------------------------------------------------------------------------------------------------------
step "Python environment (.venv)"
VPY=$ROOT/.venv/bin/python
reqs=("$ROOT/requirements.txt"); mods="jinja2, tokenizers"
if [ $VISION = 1 ]; then reqs=("$ROOT/requirements-vision.txt"); mods="jinja2, tokenizers, torch, safetensors, PIL, numpy"; fi
if [ -x "$VPY" ] && "$VPY" -c "import $mods" 2>/dev/null; then
    ok ".venv has the packages ($mods)"
elif [ $CHECK = 1 ]; then
    [ -x "$VPY" ] && info "would install into .venv: ${reqs[*]##*/}" || info "would create .venv and install ${reqs[*]##*/}"
else
    if [ ! -x "$VPY" ]; then
        if ! $PY -m venv "$ROOT/.venv" 2>/dev/null; then
            rm -rf "$ROOT/.venv"   # a failed venv (no ensurepip) leaves a .venv without pip behind
            { command -v uv >/dev/null && uv venv -q -p "$PY" "$ROOT/.venv"; } ||
                die "could not create .venv." "On Ubuntu/Debian: sudo apt install python3-venv"
        fi
        ok "created .venv"
    fi
    [ $VISION = 1 ] && info "installing torch (a large download)"
    if "$VPY" -m pip --version >/dev/null 2>&1 || "$VPY" -m ensurepip -q >/dev/null 2>&1; then
        "$VPY" -m pip install -q --disable-pip-version-check -r "${reqs[0]}"
    elif command -v uv >/dev/null; then
        uv pip install -q --python "$VPY" -r "${reqs[0]}"
    else
        die ".venv has no pip." "Remove .venv and install python3-venv (sudo apt install python3-venv), then run ./setup.sh again."
    fi
    "$VPY" -c "import $mods" || die "the packages installed but do not import (above)."
    ok "installed ${reqs[*]##*/}"
fi

# ---------------------------------------------------------------------------------------------------------------------
step "Weights in $DATA"
dl=(); [ $VISION = 1 ] || dl+=(--no-vision); [ -n "$FROM" ] && dl+=(--from "$FROM")
if [ $CHECK = 1 ]; then
    if [ -d "$DATA" ]; then
        info "verifying what is there (sha256, about a minute):"
        JADE_DATA="$DATA" "$ROOT/tools/download.sh" --check "${dl[@]}" 2>&1 | sed -u 's/^/          /' &&
            ok "all weights present and verified" || info "would download what is missing above"
    else
        info "would download the weights (~38 GB) into $DATA"
    fi
else
    info "files already there are verified (sha256, about a minute) and kept; the rest is downloaded (resumable)"
    JADE_DATA="$DATA" "$ROOT/tools/download.sh" "${dl[@]}" 2>&1 | sed -u 's/^/          /' ||
        die "the download did not complete (above)." \
        "Run ./setup.sh again to resume. Behind a proxy, set HTTPS_PROXY; for gated access, set HF_TOKEN."
    ok "weights verified"
fi

# ---------------------------------------------------------------------------------------------------------------------
if [ $SERVICE = 1 ]; then
    step "systemd service (jade.service)"
    command -v systemctl >/dev/null || die "systemctl not found: --service needs systemd. Use ./run.sh instead."
    unit=$(mktemp); trap 'rm -f "$unit"' EXIT
    sed -e '/^# Template: install with/d' -e '/^#   sed -e /d' -e "s|@HOME@/jade/|$ROOT/|g" -e "s|JADE_DATA=@HOME@/jade-data|JADE_DATA=$DATA|" \
        -e "s|@USER@|$USER|g" -e "s|@HOME@|$HOME|g" "$ROOT/deploy/jade.service" > "$unit"
    if [ $VISION = 1 ]; then
        if [ "$NGPU" -gt 1 ]; then   # the server sees both GPUs and puts the tower on the second; the engine keeps device 0
            sed -i "s|^Environment=CUDA_VISIBLE_DEVICES=0 JADE_PORT=\(.*\)$|Environment=CUDA_VISIBLE_DEVICES=0,1 JADE_PORT=\1 JADE_VISION=1 JADE_VISION_DEVICE=cuda:1|" "$unit"
        else
            sed -i "s|^Environment=CUDA_VISIBLE_DEVICES=0 JADE_PORT=\(.*\)$|Environment=CUDA_VISIBLE_DEVICES=0 JADE_PORT=\1 JADE_VISION=1|" "$unit"
        fi
    fi
    dst=/etc/systemd/system/jade.service
    if cmp -s "$unit" "$dst"; then
        ok "$dst is up to date"
        changed=0
    elif [ $CHECK = 1 ]; then
        info "would install $dst:"
        if [ -e "$dst" ]; then diff -u "$dst" "$unit" | sed 's/^/          /' || true; else sed 's/^/          /' "$unit"; fi
        changed=1
    else
        [ -e "$dst" ] && sudo cp "$dst" "$dst.bak" && info "kept the previous unit as $dst.bak"
        sudo install -m 644 "$unit" "$dst"
        ok "installed $dst"
        changed=1
    fi
    if [ $CHECK = 0 ]; then
        sudo systemctl daemon-reload
        if systemctl is-active -q jade; then
            [ $changed = 1 ] && { sudo systemctl restart jade; ok "restarted jade.service"; } || ok "jade.service is running"
        else
            sudo systemctl enable --now jade && ok "enabled and started jade.service"
        fi
    fi
fi

# ---------------------------------------------------------------------------------------------------------------------
step "Done"
vflag=; [ $VISION = 1 ] && vflag=" --vision"
[ $CHECK = 1 ] && echo "    This was a check. Run ./setup.sh$vflag without --check to do the steps above."
if [ $SERVICE = 1 ]; then
    [ $CHECK = 1 ] && s="would run" || s=runs
    echo "    jade $s as a service on http://127.0.0.1:$PORT (follow it: journalctl -u jade -f)."
else
    cat <<EOF
    Start the server (foreground, Ctrl-C stops it):

        ./run.sh$vflag

    Or run it as a systemd service that starts at boot: ./setup.sh$vflag --service
EOF
fi
cat <<EOF

    The first start converts the experts' weights once (a few minutes, written to $DATA/requant/);
    later starts take under a minute. Then try it:

        curl -s http://127.0.0.1:$PORT/health
        curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \\
          -d '{"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "Say hello."}], "reasoning_effort": "none"}'
EOF
