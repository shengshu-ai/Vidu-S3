#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

local_studio=false
if [[ ${1:-} == --local ]]; then
  local_studio=true
  shift
fi

DIRECTOR_CONFIG_PATH="$(realpath -m "${1:-${DIRECTOR_CONFIG:-configs/director/example.yaml}}")"
if [[ ! -f "$DIRECTOR_CONFIG_PATH" ]]; then
  mkdir -p "$(dirname "$DIRECTOR_CONFIG_PATH")"
  cp configs/director/example.yaml "$DIRECTOR_CONFIG_PATH"
  echo "Created $DIRECTOR_CONFIG_PATH from configs/director/example.yaml."
  if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
    echo "Set keys.dashscope in $DIRECTOR_CONFIG_PATH (or export DASHSCOPE_API_KEY), then run this script again."
    exit 0
  fi
fi

# The local demo uses the active environment and the bundled portrait.
if [[ "$local_studio" == true ]]; then
  ENGINE_PYTHON="${ENGINE_PYTHON:-python}"
  if [[ "$DIRECTOR_CONFIG_PATH" == "$ROOT/configs/director/example.yaml" ]]; then
    export DIRECTOR_VIDU_ENABLED="${DIRECTOR_VIDU_ENABLED:-true}"
    export DIRECTOR_REF_IMAGE_PATH="${DIRECTOR_REF_IMAGE_PATH:-$ROOT/assets/avatar_example_image.png}"
    if [[ -z ${DASHSCOPE_API_KEY:-} && -t 0 ]]; then
      read -rsp 'DashScope API key: ' DASHSCOPE_API_KEY
      echo
      export DASHSCOPE_API_KEY
    fi
  fi
fi

ENGINE_PYTHON="${ENGINE_PYTHON:-python}"

if [[ "$local_studio" == true ]]; then
  proxy_args=(--host 127.0.0.1)
else
  TLS_DIR="$ROOT/outputs/tls"
  CERT="${ENGINE_SSL_CERTFILE:-$TLS_DIR/cert.pem}"
  KEY="${ENGINE_SSL_KEYFILE:-$TLS_DIR/key.pem}"
  if [[ ! -r "$CERT" || ! -r "$KEY" ]]; then
    echo "HTTPS requires a certificate and key. For localhost, run bash scripts/start-all.sh --local." >&2
    exit 1
  fi
  proxy_args=(--host "${PROXY_HOST:-0.0.0.0}" --cert "$CERT" --key "$KEY")
fi

# Both backends use HTTP and WebSocket on loopback.
export ENGINE_HOST=127.0.0.1 ENGINE_SSL_CERTFILE= ENGINE_SSL_KEYFILE=
export DIRECTOR_HOST=127.0.0.1 DIRECTOR_SSL_CERTFILE= DIRECTOR_SSL_KEYFILE=
export DIRECTOR_PORT="${DIRECTOR_PORT:-8001}"
export DIRECTOR_STUDIO_DIR="${DIRECTOR_STUDIO_DIR:-$ROOT/studio}"
ENGINE_ADDRESS="$ENGINE_HOST:${ENGINE_PORT:-10802}"
DIRECTOR_ADDRESS="$DIRECTOR_HOST:$DIRECTOR_PORT"
export DIRECTOR_VIDU_REALTIME_URL="ws://$ENGINE_ADDRESS/control"
export DIRECTOR_VIDU_MODELS_URL="http://$ENGINE_ADDRESS/models"
export DIRECTOR_VIDU_REFERENCE_CONTROLS="${DIRECTOR_VIDU_REFERENCE_CONTROLS:-append-pop-batch-v1}"
export DIRECTOR_VIDEO_MEDIA_PATH=/video/media

wait_for_health() {
  local service=$1 address=$2 pid=$3 timeout=$4
  local deadline=$((SECONDS + timeout))
  while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$service exited during startup" >&2
      return 1
    fi
    if curl -fsS --max-time 2 "http://$address/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "$service did not become ready within ${timeout}s" >&2
  return 1
}

ENGINE_PID= DIRECTOR_PID= PROXY_PID=
cleanup() {
  local pid
  for pid in "$PROXY_PID" "$DIRECTOR_PID" "$ENGINE_PID"; do
    if [ -n "$pid" ]; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"$ENGINE_PYTHON" -m engine.apps.video_server \
  --config "${ENGINE_CONFIG:-configs/engine/video_server.yaml}" &
ENGINE_PID=$!

(
  cd "$ROOT/director"
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
  exec python -m director --config "$DIRECTOR_CONFIG_PATH"
) &
DIRECTOR_PID=$!
wait_for_health "S3-Director" "$DIRECTOR_ADDRESS" "$DIRECTOR_PID" 120
wait_for_health "S3-Engine" "$ENGINE_ADDRESS" "$ENGINE_PID" 1800

python scripts/tls_proxy.py \
  "${proxy_args[@]}" --port "${PROXY_PORT:-8000}" \
  --director "http://$DIRECTOR_ADDRESS" --engine "http://$ENGINE_ADDRESS" &
PROXY_PID=$!

wait -n "$ENGINE_PID" "$DIRECTOR_PID" "$PROXY_PID"
