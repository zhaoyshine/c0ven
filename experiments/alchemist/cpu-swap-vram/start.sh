#!/bin/bash
# 用本工作树的构建起一次服务；bench.py 负责起停与收集。第一个参数是端口。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUTER="$(cd "$ROOT/../.." && pwd)"
MODEL="$HOME/workspace/ai/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
PORT="${1:-18080}"
shift || true

mkdir -p "${ENGINE_CACHE_DIR:-/tmp/csv-engine-cache}"
export ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
export ZES_ENABLE_SYSMAN=1
export ENGINE_TRACE_KERNELS=1
export ENGINE_TRACE_STEPS=64
export EnableDeferBacking=0
export ENGINE_LIBRARY="$ROOT/build/core/libengine.so"
export ENGINE_CACHE_DIR="${ENGINE_CACHE_DIR:-/tmp/csv-engine-cache}"
export PYTHONPATH="$ROOT"
export ENGINE_NO_P2P=1
export ALCHEMIST_PREF_ON="${ALCHEMIST_PREF_ON:-1}"

cd "$ROOT"
exec "$OUTER/.venv/bin/python" -m frontend \
    --model "$MODEL" \
    --slots 1 \
    --context 262144 \
    --host 127.0.0.1 \
    --port "$PORT" \
    --engine-arg=--hugepages \
    --engine-arg=--table-cache \
    --engine-arg="$OUTER/cache/tables" \
    "$@"
