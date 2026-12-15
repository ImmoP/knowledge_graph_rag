#!/bin/sh
# Drain the claim-extraction queue. Ctrl-C finishes the chunk in flight and exits.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
if [ -f kg.local.env ]; then set -a; . ./kg.local.env; set +a; fi

python=${KG_PYTHON:-python3}
command -v "$python" >/dev/null 2>&1 || { echo "REFUSED: $python not found." \
    " Install Python 3.11+ or set KG_PYTHON." >&2; exit 2; }
[ -f knowledge_graph.sqlite3 ] || { echo "REFUSED: knowledge_graph.sqlite3 not found in $root." \
    " Restore a backup or create the graph before starting the worker." >&2; exit 2; }
if pgrep -f "$root/kg.py claims-run" >/dev/null 2>&1; then
    echo "already running: a claims-run worker is extracting"; exit 0
fi
[ -n "${KG_LLM_URL:-}" ] || echo "note: KG_LLM_URL is unset, using the built-in default endpoint"

exec "$python" "$root/kg.py" claims-run "$@"
