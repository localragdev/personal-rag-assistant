#!/bin/bash
APPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="/tmp/assistant-$(basename "$APPDIR").pid"
NAME="$(cd "$APPDIR" && .venv/bin/python -c 'import config; print(config.ASSISTANT_NAME)' 2>/dev/null || echo "Assistant")"

notify() {
    DISPLAY=:0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus \
        notify-send -i dialog-information "$1" "$2" 2>/dev/null || true
}

if [ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null; then
    rm -f "$PIDFILE"
    notify "$NAME" "Stopped."
else
    rm -f "$PIDFILE"
    notify "$NAME" "$NAME was not running."
fi
