#!/usr/bin/env bash
# Set up a Vast.ai instance for training. Put this in the template's On-start
# Script field (image e.g. vastai/base-image:cuda-13.0.2-auto, SSH launch mode,
# CUDA >= 13.0 host, >= 30-40 GB disk):
#
#   curl -fsSL https://raw.githubusercontent.com/kev0960/rcatan/main/python/vast_onstart.sh | bash
#
# It runs on every start of the instance, so each step can be repeated. It
# never updates an existing clone and doesn't start training. When it
# finishes, /workspace/SETUP_DONE exists; the log is /var/log/rcatan-setup.log.
# Start training with `uv run --no-sync python -m train` so catan-engine isn't
# rebuilt on every launch.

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

    touch /workspace/SETUP_DONE
}

main "$@" </dev/null
