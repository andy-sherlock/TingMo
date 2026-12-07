"""听墨独立后端入口，共用同一个可执行文件。"""

import importlib.metadata
import json
import logging
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys

from backend.runtime_paths import cuda_runtime_roots, is_frozen, settings_root, subprocess_no_window_kwargs

_log = logging.getLogger(__name__)
_CUDA_VERSION = "12.6"
_CUDA_VARIANT = "cu" + _CUDA_VERSION.replace(".", "")
_PROBE_ARG = "--probe-cuda-runtime"
_INVENTORY_ARG = "--uninstall-inventory"
# 首页等服务最多 90 秒，60 秒探针超时后仍留有时间启动 HTTP 服务。
_PROBE_TIMEOUT_SECONDS = 60
_dll_handles = []
_cuda_startup_result = {"status": "not_checked", "reason": None}


def cuda_runtime_compat_tag(bundled_torch_version):
    match = re.match(r"^(\d+\.\d+)\.", bundled_torch_version)
    if not match:
        raise ValueError(f"无法识别内置 PyTorch 版本 {bundled_torch_version}")
    python = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"{python}-torch{match[1]}-{_CUDA_VARIANT}"


def _validated_extension(folder, tag):
    manifest_file = folder / "manifest.json"
    if not manifest_file.resolve().is_relative_to(folder):
        raise ValueError("manifest 路径指向扩展目录之外")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or manifest.get("ready") is not True
            or manifest.get("compat_tag") != tag):
        raise ValueError("manifest 未就绪、格式不支持或兼容标签不匹配")
    packages = folder / "site-packages"
    torch_init = packages / "torch/__init__.py"
    torch_lib = packages / "torch/lib"
    if (not torch_init.is_file() or not torch_lib.is_dir()
            or not all(p.resolve().is_relative_to(folder) for p in (packages, torch_init, torch_lib))):
        raise ValueError("扩展缺少独立的 torch 包或 torch/lib")
    # Only unpack the official torch wheel. Other libraries use the bundle's
    # locked dependencies and must not be shadowed by the extension.
    for child in packages.iterdir():
        if not child.resolve().is_relative_to(folder) or not is_cuda_wheel_package(child.name):
            raise ValueError(f"扩展目录包含不支持的项目：{child.name}")
    return packages


def is_cuda_wheel_package(name):
    return name in {"torch", "torchgen", "functorch"} or bool(
        re.fullmatch(rf"torch-[0-9.]+\+{_CUDA_VARIANT}\.dist-info", name)
    )


def find_cuda_extension(tag, *, report_invalid=False):
    invalid = False
    for root in cuda_runtime_roots():
        folder = root / tag
        if not folder.is_dir():
            continue
        try:
            if folder.resolve() != folder:
                raise ValueError("兼容目录指向外部位置")
            return _validated_extension(folder, tag)
        except (OSError, ValueError, RuntimeError) as exc:
            invalid = True
            _log.warning("跳过 Windows GPU 扩展目录：%s", exc)
    if invalid and report_invalid:
        raise ValueError("已安装的显卡组件不兼容或文件不完整")
    return None


def _load_external_torch(packages, tag, *, probe):
    path = str(packages)
    modules_before = set(sys.modules)
    sys.path.insert(0, path)
    handle = None
    try:
        handle = os.add_dll_directory(str(packages / "torch/lib"))
        import torch

        torch_file = Path(torch.__file__).resolve()
        if (not torch_file.is_relative_to((packages / "torch").resolve())
                or cuda_runtime_compat_tag(torch.__version__) != tag
                or torch.version.cuda != _CUDA_VERSION or not torch.cuda.is_available()):
            raise RuntimeError("外置 PyTorch 来源、版本或 CUDA 设备校验失败")
        if probe:
            # 只在子进程做实际运算，驱动不支持、DLL 崩溃或超时均不会带走启动进程。
            import torchaudio  # noqa: F401
            from backend.core.hardware_detector import probe_whisper_runtime

            torch.ones(1, device="cuda").add_(1).cpu()
            # 验证 GPU torch 与基础包的 CTranslate2 原生库可以同时加载。
            whisper = probe_whisper_runtime()
            if not whisper.cpu_ready:
                raise RuntimeError(f"扩展加载后 Whisper CPU 后端不可用：{whisper.cpu_error}")
    except Exception:
        sys.path.remove(path)
        if handle is not None:
            handle.close()
        for name in sys.modules.keys() - modules_before:
            if name.split(".", 1)[0] in {"torch", "torchgen", "functorch", "torchaudio"}:
                sys.modules.pop(name, None)
        raise
    _dll_handles.append(handle)


def probe_cuda_runtime(folder=None):
    """在独立进程验证实际 CUDA 运算，兼容启动探针和安装中的临时目录。"""
    if sys.platform != "win32" or not is_frozen():
        raise RuntimeError("需要使用 Windows 安装版验证显卡组件")
    command = [sys.executable, _PROBE_ARG]
    if folder is not None:
        command.append(str(folder))
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=_PROBE_TIMEOUT_SECONDS,
            **subprocess_no_window_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        _log.debug("显卡预检超时（%s 秒）\n%s\n%s", exc.timeout, stdout, stderr)
        raise
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        detail = lines[-1] if lines else f"退出码 {result.returncode}"
        _log.warning("外置 PyTorch 预检失败：%s", detail)
        _log.debug("显卡预检输出（退出码 %s）\n%s\n%s", result.returncode, result.stdout, result.stderr)
        raise RuntimeError("显卡组件未通过 CUDA 运算检查，请检查 NVIDIA 驱动或重新准备组件")


def _mount_windows_cuda_runtime(*, probe=False, staged_folder=None):
    if sys.platform != "win32" or not is_frozen():
        return False

    def report(status, reason=None, compat_tag=None):
        if not probe:
            _cuda_startup_result.update(status=status, reason=reason, compat_tag=compat_tag)
        return status == "enabled"

    stage = "incompatible"
    try:
        tag = cuda_runtime_compat_tag(importlib.metadata.version("torch"))
        if staged_folder is not None:
            folder = Path(staged_folder)
            if (not probe or folder.resolve() != folder or folder.name != ".installing-" + tag
                    or folder.parent not in cuda_runtime_roots()):
                raise ValueError("显卡组件临时目录无效")
            packages = _validated_extension(folder, tag)
        else:
            packages = find_cuda_extension(tag, report_invalid=True)
        if packages is None:
            if any(root.is_dir() for root in cuda_runtime_roots()):
                _log.warning("Windows GPU 扩展没有匹配版本，使用内置 CPU 版 PyTorch（%s）", tag)
            else:
                _log.warning("Windows GPU 扩展尚未安装，使用内置 CPU 版 PyTorch（%s）", tag)
            return report("not_installed", "尚未找到与当前版本匹配的显卡组件")
        stage = "probe_failed"
        if not probe:
            probe_cuda_runtime()
        stage = "load_failed"
        if "torch" in sys.modules:
            raise RuntimeError("当前进程已加载 PyTorch")
        _load_external_torch(packages, tag, probe=probe)
    except subprocess.TimeoutExpired as exc:
        _log.warning("Windows GPU 扩展探针等待超过 %s 秒，使用内置 CPU 版 PyTorch", exc.timeout)
        return report("probe_failed", "显卡组件启动检查超时")
    except Exception as exc:
        _log.warning("跳过 Windows GPU 扩展，使用内置 PyTorch：%s", exc)
        reason = {
            "incompatible": "显卡组件版本不匹配或文件不完整",
            "probe_failed": "显卡组件未通过 CUDA 运算检查，请检查 NVIDIA 驱动",
            "load_failed": "后台未能加载显卡组件，请检查 NVIDIA 驱动或重新准备组件",
        }
        return report(stage, reason[stage])
    return report("enabled", compat_tag=tag)


def main(argv=None):
    multiprocessing.freeze_support()
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == [_INVENTORY_ARG]:
        if len(argv) != 1:
            return 1
        from backend.uninstall_inventory import build_inventory
        try:
            inventory = build_inventory()
        except (OSError, ValueError, RuntimeError):
            print("uninstall_inventory_unavailable", file=sys.stderr)
            return 1
        # 使用 ASCII 转义，安装器重定向输出时不依赖 Windows 控制台代码页。
        print(json.dumps(inventory, ensure_ascii=True))
        return 0
    if argv[:1] == [_PROBE_ARG]:
        if len(argv) not in (1, 2):
            return 1
        folder = argv[1] if len(argv) == 2 else None
        return 0 if _mount_windows_cuda_runtime(probe=True, staged_folder=folder) else 1
    if argv[:1] != ["--sound-map"]:
        log_startup_probe = sys.platform == "win32" and is_frozen() and argv[:1] != ["--worker"]
        if log_startup_probe:
            from backend.global_logs import start_global_logging, stop_global_logging
            start_global_logging(settings_root() / "logs")
        _mount_windows_cuda_runtime()
        if log_startup_probe:
            # Uvicorn 会重设日志，交由 FastAPI startup 重新挂载文件日志。
            stop_global_logging()
    if argv[:1] == ["--worker"]:
        sys.argv[1:] = argv[1:]
        from backend import worker
        return worker.main()
    if argv[:1] == ["--sound-map"]:
        from backend.core import sound_map
        # 与模块入口一致：看门狗仍在读父进程管道，不能等 Python 回收标准输入。
        os._exit(sound_map.main(argv[1:]))

    from backend import model_registry
    from backend.main import run
    model_registry.cuda_startup_result = dict(_cuda_startup_result)
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
