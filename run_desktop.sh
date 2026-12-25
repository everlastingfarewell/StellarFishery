#!/usr/bin/env bash
# Launch the StellarFishery Desktop High-Precision 60fps CG Application.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
. "$root/tools/env.sh"

if [ ! -x "$root/.venv/bin/python" ]; then
    echo "error: .venv is missing; please create the project virtualenv first." >&2
    exit 1
fi

PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
    exec "$root/.venv/bin/python" -m stellar.desktop_app "$@"
