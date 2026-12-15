#!/bin/sh
# Start the local CPU GLiNER2 extractor. Idempotent: an answering server is left alone.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
if [ -f kg.local.env ]; then set -a; . ./kg.local.env; set +a; fi

endpoint=${KG_GLINER_URL:-http://127.0.0.1:8001/extract}
health=${endpoint%/extract}/health
python=${KG_GLINER_PYTHON:-$root/.venv-gliner/bin/python}

if curl -sf --max-time 2 "$health" >/dev/null 2>&1; then
    echo "already running: $health"; exit 0
fi
case "$endpoint" in
    *//127.0.0.1[:/]*|*//localhost[:/]*) ;;
    *) echo "REFUSED: KG_GLINER_URL=$endpoint is not this host." \
            " Run scripts/start-gliner.sh on that host, or unset KG_GLINER_URL." >&2; exit 2 ;;
esac
[ -x "$python" ] || { echo "REFUSED: no GLiNER2 interpreter at $python." \
    " Create the venv (see docs/QUICKSTART.md) or set KG_GLINER_PYTHON." >&2; exit 2; }
[ -n "${GLINER_MODEL_DIR:-}" ] || { echo "REFUSED: GLINER_MODEL_DIR is unset." \
    " Point it at the pinned snapshot directory (see docs/QUICKSTART.md)." >&2; exit 2; }
[ -f "${GLINER_MODEL_DIR}/config.json" ] || { echo "REFUSED: $GLINER_MODEL_DIR holds no model." \
    " Set GLINER_MODEL_DIR to the snapshot directory itself." >&2; exit 2; }

echo "starting GLiNER2 on $endpoint (model load takes ~17 s on CPU)"
exec "$python" "$root/gliner_server.py"
