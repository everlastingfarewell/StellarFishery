#!/usr/bin/env bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$dir"
mkdir -p bin
if [ ! -f go.mod ]; then
    go mod init stellar-webrtc
    go get github.com/pion/webrtc/v4@latest
fi
go mod tidy
echo "Building host relay (linux/amd64)..."
go build -ldflags="-s -w" -o bin/stellar-webrtc-host ./cmd/host-relay
echo "Building TrimUI Brick Pro client (linux/arm64)..."
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -ldflags="-s -w" -o bin/stellar-webrtc-client ./cmd/brick-client
ls -lh bin/stellar-webrtc-host bin/stellar-webrtc-client
