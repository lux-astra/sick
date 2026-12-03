#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p vendor/cds
export WINEDEBUG=-all,+timestamp,+pid,+comm
exec bash ./start-cds.sh > "vendor/cds/serial-debug-$(date +%Y%m%d-%H%M%S).log" 2>&1
