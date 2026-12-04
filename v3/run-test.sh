#!/bin/bash
# 听墨长视频测试服务
# 固定使用 v3/.venv，且不启用 uvicorn reload。
set -e
cd "$(dirname "$0")"

VENV_PYTHON=".venv/bin/python"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "找不到虚拟环境，请先运行: python3 -m venv .venv && .venv/bin/pip install -e ."
    exit 1
fi

echo "听墨 · TingMo 测试服务  http://localhost:8766"
exec "$VENV_PYTHON" -m uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port 8766
