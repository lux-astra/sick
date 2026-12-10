#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$project_dir/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    python=python3
fi
exec "$python" "$project_dir/main.py" "$@"
