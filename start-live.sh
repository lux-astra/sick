#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --capture ]]; then
    shift
    mkdir -p captures
    session_dir=$(mktemp -d "captures/live-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    printf 'Aufnahme: %s/%s\nLog: %s/%s\n' "$PWD" "$session_dir/scan.bin" "$PWD" "$session_dir/diagnose.log"
    set -- --record "$session_dir/scan.bin" --log "$session_dir/diagnose.log" "$@"
fi
exec .venv/bin/python -m s3000 --mode serial --port /dev/serial/by-id/usb-FTDI_FT232R_USB_UART_AL065B9H-if00-port0 --baud 500000 "$@"
