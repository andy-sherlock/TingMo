#!/bin/bash
# 启动听墨本地服务
# 确保始终使用项目 venv 里的 Python，不走错门
set -e
cd "$(dirname "$0")"

VENV_PYTHON=".venv/bin/python"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "❌ 找不到虚拟环境，请先运行: python3 -m venv .venv && .venv/bin/pip install -e ."
    exit 1
fi

echo "听墨 · TingMo  http://localhost:8766"
exec "$VENV_PYTHON" -m uvicorn backend.main:app \
    --host 127.0.0.1 \
    --port 8766 \
    --reload \
    --reload-dir backend \
    --reload-dir frontend
