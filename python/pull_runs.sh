#!/usr/bin/env bash
# Copy a remote trainer's checkpoints/ and logs/ here every few minutes, so a
# run can be resumed elsewhere if its (spot) instance goes away.
#
#   ./pull_runs.sh root@HOST PORT [SECONDS] [REMOTE_DIR]
#
# Needs rsync on both ends; many Vast.ai images lack it. On the instance:
#   apt-get update && apt-get install -y rsync
#
# Never deletes local files, and skips files that are newer here. Failures
# (e.g. a paused instance) are reported and retried. Stop with Ctrl-C.
set -uo pipefail

if (( $# < 2 )); then
    echo "usage: $0 USER@HOST PORT [SECONDS=300] [REMOTE_DIR=/workspace/rcatan/python]" >&2
    exit 2
fi
host=$1
port=$2
interval=${3:-300}
remote=${4:-/workspace/rcatan/python}

cd "$(dirname "$0")" || exit 1
trap 'exit 0' INT TERM
while true; do
    if rsync -azu --exclude='*.tmp' --timeout=60 \
        -e "ssh -p $port -o BatchMode=yes -o ConnectTimeout=15" \
        "$host:$remote/checkpoints" "$host:$remote/logs" .; then
        echo "$(date '+%F %T') synced"
    else
        echo "$(date '+%F %T') sync failed; retrying in ${interval}s" >&2
    fi
    sleep "$interval"
done
