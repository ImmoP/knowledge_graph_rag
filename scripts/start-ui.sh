#!/bin/sh
# Serve the local browser interface. Binds 127.0.0.1 only: no authentication, never expose it.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
if [ -f kg.local.env ]; then set -a; . ./kg.local.env; set +a; fi

python=${KG_PYTHON:-python3}
command -v "$python" >/dev/null 2>&1 || { echo "REFUSED: $python not found." \
    " Install Python 3.11+ or set KG_PYTHON." >&2; exit 2; }
[ -f knowledge_graph.sqlite3 ] || { echo "REFUSED: knowledge_graph.sqlite3 not found in $root." \
    " Restore a backup or create the graph before starting the interface." >&2; exit 2; }
port=8765
if pgrep -f "$root/ui.py" >/dev/null 2>&1; then
    echo "already running: an interface for $root (stop it with Ctrl-C in its terminal)"; exit 0
fi

echo "interface on http://127.0.0.1:$port (Ctrl-C stops it)"
exec "$python" "$root/ui.py" --port "$port" "$@"
