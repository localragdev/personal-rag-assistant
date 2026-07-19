#!/bin/bash
APPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="/tmp/assistant-$(basename "$APPDIR").pid"
NAME="$(cd "$APPDIR" && .venv/bin/python -c 'import config; print(config.ASSISTANT_NAME)' 2>/dev/null || echo "Assistant")"
URL="$(cd "$APPDIR" && .venv/bin/python -c 'import config; print(f"http://{config.HOST}:{config.PORT}")' 2>/dev/null || echo "http://127.0.0.1:8100")"

notify() {
    DISPLAY=:0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus \
        notify-send -i dialog-information "$1" "$2" 2>/dev/null || true
}

# Already running? Just open the browser.
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    notify "$NAME" "Already running — opening browser."
    xdg-open "$URL"
    exit 0
fi

notify "$NAME" "Starting up… this takes about 30 seconds."

cd "$APPDIR"
source .venv/bin/activate
nohup python app.py > /tmp/assistant.log 2>&1 &
echo $! > "$PIDFILE"

# Wait until the web server is ready
until curl -s -o /dev/null "$URL/"; do sleep 2; done

notify "$NAME" "Ready! Opening browser."
xdg-open "$URL"
