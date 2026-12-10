#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$project_dir/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    printf 'Set up the Python environment first. See %s/README.md.\n' "$project_dir" >&2
    exit 1
fi
exec "$python" "$project_dir/main.py" "$@"
