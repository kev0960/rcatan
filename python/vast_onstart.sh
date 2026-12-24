#!/usr/bin/env bash
# Set up a Vast.ai instance for training. Put this in the template's On-start
# Script field (image vastai/base-image, SSH launch mode, CUDA >= 13.0 host):
#
#   curl -fsSL https://raw.githubusercontent.com/kev0960/rcatan/main/python/vast_onstart.sh | bash
#
# It runs on every start of the instance, so each step can be repeated. It
# never updates an existing clone and doesn't start training. When it
# finishes, /workspace/SETUP_DONE exists; the log is /var/log/rcatan-setup.log.

# In a function, so bash has read the whole script before running any of it:
# otherwise a command that reads stdin would swallow the rest of the pipe.
main() {
    set -euxo pipefail
    exec > >(tee -a /var/log/rcatan-setup.log) 2>&1
    export HOME=/root
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export DEBIAN_FRONTEND=noninteractive

    mkdir -p /workspace
    cd /workspace
    rm -f SETUP_DONE

    # rsync is for pull_runs.sh, which copies the checkpoints home.
    apt-get update
    apt-get install -y build-essential ca-certificates curl git pkg-config rsync tmux

    command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
    command -v cargo || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal

    [ -d rcatan ] || git clone https://github.com/kev0960/rcatan.git
    cd rcatan/python
    # The locked torch only has wheels for Python 3.14; uv would otherwise take
    # the newest version that requires-python allows.
    uv sync --locked --python 3.14

    touch /workspace/SETUP_DONE
}

main "$@" </dev/null
