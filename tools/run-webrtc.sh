#!/usr/bin/env bash
# Launch StellarFishery Route B: Host GPU 1024x768 Vulkan Renderer -> WebRTC -> TrimUI Brick Pro
# Modes:
#   ./tools/run-webrtc.sh                   # USB cable (adb forward + WebRTC ICE-TCP) + browser :8088
#   ./tools/run-webrtc.sh --wifi 10.x.x.x   # Wireless Wi-Fi/hotspot WebRTC UDP + browser :8088
#   ./tools/run-webrtc.sh --browser-only    # Local GPU -> Browser WebRTC only (no Brick Pro needed)
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

MODE="usb"
BRICK_IP=""
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --wifi)
            MODE="wifi"
            BRICK_IP="$2"
            shift 2
            ;;
        --browser-only)
            MODE="browser"
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# Build Go WebRTC binaries if missing
if [ ! -x tools/webrtc/bin/stellar-webrtc-host ] || [ ! -x tools/webrtc/bin/stellar-webrtc-client ]; then
    bash tools/webrtc/build.sh
fi

source tools/env.sh

CLEANUP_PIDS=()
cleanup() {
    for pid in "${CLEANUP_PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    if [ "$MODE" = "usb" ]; then
        adb shell "killall stellar-webrtc-client 2>/dev/null || true; killall -CONT MainUI 2>/dev/null || true; rm -f /tmp/stay_awake" >/dev/null 2>&1 || true
        adb forward --remove tcp:8090 >/dev/null 2>&1 || true
        adb forward --remove tcp:8091 >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

if [ "$MODE" = "usb" ]; then
    adb wait-for-device
    adb shell "mkdir -p /opt/stellar/bin && killall stellar-webrtc-client 2>/dev/null || true"
    if ! adb shell "[ -x /opt/stellar/bin/stellar-webrtc-client ]"; then
        adb push tools/webrtc/bin/stellar-webrtc-client /opt/stellar/bin/stellar-webrtc-client
        adb shell "chmod +x /opt/stellar/bin/stellar-webrtc-client"
    fi
    adb forward tcp:8090 tcp:8090
    adb forward tcp:8091 tcp:8091
    adb shell "/opt/stellar/bin/stellar-webrtc-client -advertise-ip 127.0.0.1" &
    CLEANUP_PIDS+=($!)
    sleep 1
    PYTHONPATH=. .venv/bin/python -m stellar.stream_host \
        --brick http://127.0.0.1:8090/offer \
        --web 127.0.0.1:8088 \
        "${EXTRA_ARGS[@]}"
elif [ "$MODE" = "wifi" ]; then
    echo "Connecting wirelessly to Brick Pro at http://${BRICK_IP}:8090/offer ..."
    PYTHONPATH=. .venv/bin/python -m stellar.stream_host \
        --brick "http://${BRICK_IP}:8090/offer" \
        --web 0.0.0.0:8088 \
        "${EXTRA_ARGS[@]}"
else
    echo "Browser-only WebRTC mode: open http://127.0.0.1:8088"
    PYTHONPATH=. .venv/bin/python -m stellar.stream_host \
        --brick "" \
        --web 127.0.0.1:8088 \
        "${EXTRA_ARGS[@]}"
fi
