#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export WINEPREFIX="$PWD/vendor/cds/wine-prefix"
export WINEDEBUG="${WINEDEBUG:--all}"
cd -- "$WINEPREFIX/drive_c/Program Files (x86)/SICK/CDS/3.7.2"
exec wine ./CDS.exe "$@"
