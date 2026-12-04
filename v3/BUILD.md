# 运行和构建听墨

以下命令从仓库的 `v3/` 目录执行。桌面应用使用 Rust 和 Tauri 打开窗口，Python 后端负责处理音视频。请先安装 Rust、Node.js、npm、uv 和目标平台的桌面编译工具。

## 从源码运行

```sh
uv sync --frozen --python 3.12
npm ci
npm run desktop:dev
```

在开发环境中处理视频，需要能运行 `ffmpeg` 和 `ffprobe`。如果只需要网页界面，可以执行 `uv run --frozen python -m uvicorn backend.main:app --host 127.0.0.1 --port 8766`，再在浏览器打开 `http://127.0.0.1:8766`。

## 构建安装包

请在目标系统上构建，在 Mac 上生成 Mac 安装包，在 Windows 上生成 Windows 安装包。先完成上面的依赖安装，再把带 libass 字幕渲染支持的 FFmpeg 和与它配套的 ffprobe 放进 `src-tauri/resources/bin/`。Windows 使用 `ffmpeg.exe` 和 `ffprobe.exe`，macOS 使用可执行的 `ffmpeg` 和 `ffprobe`。

| 平台 | 安装打包工具 | 生成独立后端 |
| --- | --- | --- |
| macOS | `uv pip install --python .venv/bin/python 'pyinstaller>=6,<7'` | `.venv/bin/python scripts/build_backend.py` |
| Windows PowerShell | `uv pip install --python .\.venv\Scripts\python.exe 'pyinstaller>=6,<7'` | `.\.venv\Scripts\python.exe scripts\build_backend.py` |

在 Windows 上，若虚拟环境里安装了旧的 `typing` 兼容包，在运行后端打包脚本前用 `uv pip uninstall --python .\.venv\Scripts\python.exe typing` 移除它。Python 3.12 自带的同名标准库仍可使用。

打包脚本会生成 `src-tauri/resources/backend-dist/`。请保留整个目录，其中包含后端程序、运行库、界面和字体。执行以下命令检查随包资源并生成桌面安装包。

```sh
uv run --no-sync python -I -X utf8 scripts/check_bundled_backend.py src-tauri/resources
npm run desktop:build
```

成品位于 `src-tauri/target/release/bundle/`。Windows 的手动构建流程也可参考[仓库中的构建配置](../.github/workflows/build-windows-exe.yml)。
