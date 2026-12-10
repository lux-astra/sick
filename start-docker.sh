#!/usr/bin/env bash
# Start S3000 Scan Studio in Docker on Arch or Ubuntu (Wayland or Xorg).
# Usage: ./start-docker.sh [--build] [other `docker compose up` options]
#        S3000_CMD="./start-demo.sh" ./start-docker.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! docker info >/dev/null 2>&1; then
    echo "Docker läuft nicht oder keine Berechtigung. Start: sudo systemctl start docker" >&2
    echo "Ohne sudo nutzbar nach: sudo usermod -aG docker \"\$USER\" (neu anmelden)" >&2
    exit 1
fi

export HOST_UID=$(id -u) HOST_GID=$(id -g)

# Group owning the serial adapter: from the device itself, else dialout (Ubuntu) / uucp (Arch).
port=$(ls /dev/ttyUSB* 2>/dev/null | head -n1 || true)
if [[ -n $port ]]; then
    SERIAL_GID=$(stat -c %g "$port")
else
    SERIAL_GID=$(getent group dialout uucp | head -n1 | cut -d: -f3)
fi
export SERIAL_GID=${SERIAL_GID:-20}

# Display: Wayland socket if there is one, otherwise X11.
runtime=${XDG_RUNTIME_DIR:-/run/user/$HOST_UID}
if [[ -n ${WAYLAND_DISPLAY:-} && -S $runtime/$WAYLAND_DISPLAY ]]; then
    export WAYLAND_SOCKET=$runtime/$WAYLAND_DISPLAY
    export S3000_QT_PLATFORM="wayland;xcb"
    display="Wayland ($WAYLAND_DISPLAY)"
else
    export WAYLAND_SOCKET=/dev/null S3000_QT_PLATFORM=xcb
    if [[ -z ${DISPLAY:-} ]]; then
        echo "Keine grafische Sitzung gefunden (weder WAYLAND_DISPLAY noch DISPLAY)." >&2
        exit 1
    fi
    if [[ -n ${XAUTHORITY:-} && -f $XAUTHORITY ]]; then
        export XAUTH_FILE=$XAUTHORITY
    elif command -v xhost >/dev/null; then
        # Allow only this local user (same UID as in the container), not everyone.
        xhost "+SI:localuser:$(id -un)" >/dev/null
    else
        echo "Hinweis: weder XAUTHORITY noch xhost gefunden; X11-Zugriff kann fehlschlagen." >&2
    fi
    display="X11 ($DISPLAY)"
fi

mkdir -p captures logs
echo "Anzeige: $display · Benutzer $HOST_UID:$HOST_GID · Portgruppe $SERIAL_GID${port:+ ($port)} · Start: ${S3000_CMD:-./start-live.sh}"
exec docker compose up "$@"
