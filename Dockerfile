FROM python:3.13-slim

# Qt (PyQt6 wheel) runtime libraries for Wayland and X11, plus lsusb for --diagnose.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libglib2.0-0 libfontconfig1 libdbus-1-3 fonts-dejavu-core \
        libxkbcommon0 libxkbcommon-x11-0 \
        libwayland-client0 libwayland-cursor0 libwayland-egl1 \
        libx11-xcb1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 \
        usbutils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Same layout as a local checkout, so the start-*.sh scripts work unchanged.
COPY requirements.txt .
RUN python -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt

COPY s3000/ s3000/
COPY tests/ tests/
COPY read_values.py start-demo.sh start-live.sh ./
RUN chmod +x start-*.sh \
    && mkdir -p captures logs /tmp/runtime \
    && chmod 0777 captures logs \
    && chmod 0700 /tmp/runtime && chown 1000:1000 /tmp/runtime

ENV XDG_RUNTIME_DIR=/tmp/runtime \
    QT_QPA_PLATFORM="wayland;xcb" \
    PYTHONUNBUFFERED=1

CMD ["./start-live.sh"]
