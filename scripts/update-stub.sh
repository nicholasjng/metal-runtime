#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if ! grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$PWD" build/clangd/CMakeCache.txt 2>/dev/null; then
    uv run --no-sync python scripts/configure-clangd.py
fi
cmake --build build/clangd --target update_metal_runtime_core_stub
