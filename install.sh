#!/usr/bin/env bash
# install.sh - the Linux counterpart of install.bat: .venv, the PyTorch build for your GPU, the packages and llama.cpp's tools.
# Safe to run again: what is already there is skipped. LLM_SKIP_CUDA_LLAMA=1 leaves out the large GPU build of llama.cpp.
set -e
cd "$(dirname "$(readlink -f "$0")")"
# missing system packages are installed with apt (Ubuntu, Debian, Mint); sudo asks for your password
if command -v apt-get >/dev/null 2>&1; then
    need=""
    "${PYTHON:-python3}" -c "import ensurepip" 2>/dev/null || need="$need python3-venv"
    command -v gcc >/dev/null 2>&1 || need="$need gcc"
    for p in libxcb-cursor0 libgomp1; do
        dpkg -s "$p" >/dev/null 2>&1 || need="$need $p"
    done
    if [ -n "$need" ]; then
        echo "Installing:$need"
        sudo apt-get install -y $need || echo "Could not install. Run: sudo apt update && sudo apt install$need"
    fi
fi

echo "============================================================"
echo "  LLM Training Studio Installer - NeHe Productions"
echo "============================================================"

if [ ! -x .venv/bin/python ]; then
    command -v python3 >/dev/null || { echo "[ERROR] Python 3.10 or newer is needed."; exit 1; }
    python3 -m venv .venv || { echo "[ERROR] Could not make the environment (on Ubuntu/Debian: sudo apt install python3-venv)."; exit 1; }
fi
PY="$PWD/.venv/bin/python"
"$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip --upgrade
"$PY" -m pip install --upgrade pip --quiet || echo "[WARN] pip upgrade failed - continuing"

# at_least A B: is version A >= B
at_least() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }

# -- PyTorch for this GPU (the same rules as tools/select_torch.ps1) --
GPU="" ; CC="" ; DRV="0.0"
if command -v nvidia-smi >/dev/null; then
    IFS=',' read -r GPU CC < <(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -n1) || true
    CC="$(echo "$CC" | tr -d ' ')"
    DRV="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA (UMD )?Version:[[:space:]]*[0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -n1)"
    DRV="${DRV:-0.0}"
fi
TAG="" ; SPEC="torch torchvision torchaudio"
if [ -z "$GPU" ]; then
    TAG=cpu
    echo "[INFO] No NVIDIA GPU found - installing CPU-only PyTorch. Training on a CPU is extremely slow."
elif ! at_least "$CC" 7.5; then
    if at_least "$DRV" 12.6; then TAG=cu126; SPEC="torch~=2.14.0 torchvision torchaudio"; fi
elif at_least "$DRV" 13.0; then TAG=cu130
elif at_least "$DRV" 12.8; then TAG=cu128
elif at_least "$DRV" 12.6 && ! at_least "$CC" 12.0; then TAG=cu126; SPEC="torch~=2.14.0 torchvision torchaudio"
fi
[ -n "$TAG" ] || { echo "[ERROR] Your NVIDIA driver (CUDA $DRV) is too old for the $GPU. Update it and run this again."; exit 1; }
echo "[OK] GPU: ${GPU:-none}  -  PyTorch build $TAG"
# shellcheck disable=SC2086
"$PY" -m pip install $SPEC --index-url "https://download.pytorch.org/whl/$TAG"
"$PY" tools/check_torch.py || echo "[WARN] The GPU check failed - training may not work until this is fixed."

echo "Installing Python packages (requirements.txt)..."
"$PY" -m pip install -r requirements.txt

echo "Installing llama.cpp tools (GGUF export, quality calibration, chat tester)..."
"$PY" tools/install_llama_linux.py "$DRV" || echo "[WARN] Could not install the llama.cpp tools: q4_k_m export falls back to f16 until they are."

echo
echo "Installation complete.  Start with:  ./start_app.sh  (desktop window)  or  ./start_web.sh  (browser)"
