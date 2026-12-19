"""在目标 Mac 或 Windows 的项目 Python 环境安装 PyInstaller 6 后运行此脚本。"""

import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile


V3 = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(V3))
from backend.core.hardware_detector import WHISPER_CUDA_DIR, WHISPER_CUDA_DLLS

NAME = "tingmo-backend"
PACKAGES = (
    "cryptography", "uvicorn", "fastapi", "starlette", "faster_whisper", "ctranslate2", "onnxruntime",
    # Qwen 导入日文分词器时会按文件路径读取 nagisa 的模块和内置词典。
    "funasr", "qwen_asr", "nagisa", "transformers", "tokenizers", "librosa", "jieba", "zhconv",
    "yt_dlp", "yt_dlp_ejs", "torchaudio", "torch", "modelscope",
)
APPLE_PACKAGES = ("mlx", "mlx_whisper", "mlx_qwen3_asr")
WINDOWS_CUDA_PACKAGES = ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12")


def windows_cuda_sources():
    sources = {}
    for package in WINDOWS_CUDA_PACKAGES:
        dist = importlib.metadata.distribution(package)
        for file in dist.files or ():
            if file.name in WHISPER_CUDA_DLLS:
                sources[file.name] = Path(dist.locate_file(file))
            elif file.name.upper().startswith("LICENSE"):
                sources[f"{package}-{file.name}"] = Path(dist.locate_file(file))
    for name in WHISPER_CUDA_DLLS:
        if name not in sources or not sources[name].is_file() or not sources[name].stat().st_size:
            raise FileNotFoundError(f"当前打包环境缺少 NVIDIA CUDA DLL：{name}")
    return sources


def prune_torch_headers(built):
    # 只处理本轮 Windows 暂存包。听墨使用预编译的算子，不在用户机上编译 C++ 扩展。
    include = built / "_internal/torch/include"
    count = size = 0
    if include.is_dir() and include.resolve() == built.resolve() / "_internal/torch/include":
        for folder, children, files in os.walk(include):
            directory = Path(folder)
            children[:] = [
                name for name in children
                if not getattr((directory / name).lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ]
            for name in files:
                path = directory / name
                if path.suffix.lower() in {".h", ".hpp", ".cuh"} and not path.is_symlink():
                    size += path.stat().st_size
                    path.unlink()
                    count += 1
    print(f"torch/include 已剔除 {count:,} 个开发头文件，未压缩合计 {size:,} 字节（{size / 2**20:.2f} MiB）")


def main():
    windows = sys.platform == "win32"
    apple_silicon = sys.platform == "darwin" and platform.machine().lower() == "arm64"
    packages = PACKAGES + APPLE_PACKAGES if apple_silicon else PACKAGES
    specs = {name: importlib.util.find_spec(name) for name in ("PyInstaller", *packages)}
    missing = [name for name, spec in specs.items() if spec is None]
    if missing:
        raise SystemExit(f"当前 Python 环境缺少打包依赖：{', '.join(missing)}")
    cuda_sources = windows_cuda_sources() if windows else {}

    tauri = V3 / "src-tauri"
    target = tauri / "target"
    target.mkdir(parents=True, exist_ok=True)
    output = tauri / "resources" / "backend-dist"
    with tempfile.TemporaryDirectory(prefix="tingmo-backend-", dir=target) as temp:
        stage = Path(temp)
        dist = stage / "dist"
        command = [
            sys.executable, "-m", "PyInstaller", "--onedir", "--name", NAME,
            "--distpath", str(dist), "--workpath", str(stage / "work"), "--specpath", str(stage),
            "--paths", str(V3), "--contents-directory", "_internal",
            # Worker 的 JSON 进度管道由父进程按 UTF-8 读取，包括中文 Windows。
            "--python-option", "X utf8",
            "--add-data", f"{V3 / 'frontend'}{os.pathsep}frontend",
            "--add-data", f"{V3 / 'pyproject.toml'}{os.pathsep}.",
            "--hidden-import", "backend.worker", "--hidden-import", "backend.core.sound_map",
            "--copy-metadata", "torch",
            "--recursive-copy-metadata", "transformers",
        ]
        for name in packages:
            command.extend(["--collect-all", name])
        if apple_silicon:
            # mlx 是命名空间包。独立后端从 _internal 加载 libmlx.dylib，Metal 程序库也要放在同一层。
            for package_dir in specs["mlx"].submodule_search_locations or ():
                metallib = Path(package_dir) / "lib" / "mlx.metallib"
                if metallib.is_file():
                    command.extend(["--add-data", f"{metallib.resolve()}{os.pathsep}."])
                    break
            else:
                raise FileNotFoundError("已安装的 MLX 缺少 mlx/lib/mlx.metallib")
        else:
            for name in APPLE_PACKAGES:
                command.extend(["--exclude-module", name])
        command.append(str(V3 / "backend" / "desktop_entry.py"))
        subprocess.run(command, cwd=V3, check=True)

        built = dist / NAME
        exe = NAME + (".exe" if windows else "")
        required = [exe, "_internal/pyproject.toml", "_internal/frontend/index.html",
                    "_internal/frontend/fonts/SarasaUiSC-Regular.ttf", "_internal/frontend/fonts/LICENSE",
                    "_internal/faster_whisper/assets/silero_vad_v6.onnx"]
        if apple_silicon:
            required.extend(["_internal/libmlx.dylib", "_internal/mlx.metallib"])
        if windows:
            prune_torch_headers(built)
            cuda_dir = built / "_internal" / WHISPER_CUDA_DIR
            cuda_dir.mkdir()
            for name, source in cuda_sources.items():
                shutil.copy2(source, cuda_dir / name)
            required.append("_internal/ctranslate2/cudnn64_9.dll")
            required.extend(f"_internal/{WHISPER_CUDA_DIR}/{name}" for name in WHISPER_CUDA_DLLS)
        for relative in required:
            if not (built / relative).is_file():
                raise FileNotFoundError(f"打包产物缺少 {relative}")

        # 整目录交付，保留动态库和符号链接。打包或校验失败时旧产物仍可用。
        output.parent.mkdir(exist_ok=True)
        previous = stage / "previous"
        try:
            if output.exists():
                output.rename(previous)
            built.rename(output)
        finally:
            if previous.exists() and not output.exists():
                previous.rename(output)
    print(f"独立后端已生成：{output / exe}")


if __name__ == "__main__":
    main()
