#!/usr/bin/env bash
# Set up a Vast.ai instance for training. Put this in the template's On-start
# Script field (image e.g. vastai/base-image:cuda-13.0.2-auto, SSH launch mode,
# CUDA >= 13.0 host, >= 30-40 GB disk):
#
#   curl -fsSL --connect-timeout 10 --max-time 30 --retry 5 --retry-all-errors https://raw.githubusercontent.com/kev0960/rcatan/main/python/vast_onstart.sh | bash
#
# It runs on every start of the instance, so each step can be repeated. It
# never updates an existing clone and doesn't start training. When it
# finishes, /workspace/SETUP_DONE exists; the log is /var/log/rcatan-setup.log.
# No SETUP_DONE means a step failed, including the check that torch sees the GPU.
# Start training with `uv run --no-sync python -m train` so catan-engine isn't
# rebuilt on every launch.

# The CUDA images bundle their own libcuda (/usr/local/cuda/compat), which the
# loader prefers over the host driver's. If the bundled one is newer than the
# driver, CUDA fails on GeForce cards with error 804 and torch sees no GPU. Put
# the host's first, here and in later SSH shells.
use_host_libcuda() {
    local lib_dir=/usr/lib/x86_64-linux-gnu
    [ -e "$lib_dir/libcuda.so.1" ] || return 0
    export LD_LIBRARY_PATH=$lib_dir
    local line="export LD_LIBRARY_PATH=$lib_dir"
    grep -qxF "$line" "$HOME/.bashrc" 2>/dev/null || echo "$line" >>"$HOME/.bashrc"
}

# The trainer falls back to the CPU without an error, so catch that here.
check_gpu() {
    if ! .venv/bin/python -c '
import torch
torch.cuda.init()
x = torch.ones(8, 8, device="cuda")
assert (x @ x).sum().item() == 512
print("GPU OK:", torch.cuda.get_device_name())
'; then
        echo "ERROR: torch cannot use the GPU; training would run on the CPU." >&2
        return 1
    fi
}

# In a function, so bash has read the whole script before running any of it:
# otherwise a command that reads stdin would swallow the rest of the pipe.
main() {
    set -euxo pipefail
    exec > >(tee -a /var/log/rcatan-setup.log) 2>&1
    export HOME=/root
    export PATH="/usr/local/bin:$HOME/.cargo/bin:$PATH"
    export DEBIAN_FRONTEND=noninteractive

    mkdir -p /workspace
    cd /workspace
    rm -f SETUP_DONE

    # rsync is for pull_runs.sh, which copies the checkpoints home.
    local pkgs=(build-essential ca-certificates curl git pkg-config rsync tmux)
    if ! dpkg -s "${pkgs[@]}" >/dev/null 2>&1; then
        apt-get update
        apt-get install -y --no-install-recommends "${pkgs[@]}"
    fi

    # Install uv into /usr/local/bin so we don't rely on any older uv bundled
    # in the base image's venv, and so non-interactive SSH finds it on PATH.
    [ -x /usr/local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
    [ -x "$HOME/.cargo/bin/cargo" ] || curl -fsSL https://sh.rustup.rs \
        | sh -s -- -y --profile minimal

    [ -d rcatan ] || git clone https://github.com/kev0960/rcatan.git
    cd rcatan/python
    # The locked torch only has wheels for Python 3.14; uv would otherwise take
    # the newest version that requires-python allows.
    uv sync --locked --python 3.14

    use_host_libcuda
    check_gpu
    touch /workspace/SETUP_DONE
}

main "$@" </dev/null
