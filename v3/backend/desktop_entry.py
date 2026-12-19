"""听墨独立后端入口，共用同一个可执行文件。"""

import hashlib
import importlib.metadata
import json
import logging
import multiprocessing
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

from backend.core.stage_timing import measure
from backend import runtime_paths
from backend.core.safe_archive import read_json_archive, write_json_archive
from backend.runtime_paths import (
    bundle_root, cuda_runtime_roots, direct_path_stat, is_frozen, is_link_or_reparse_point,
    settings_root, subprocess_no_window_kwargs,
)

_log = logging.getLogger(__name__)
_CUDA_VERSION = "12.6"
_CUDA_VARIANT = "cu" + _CUDA_VERSION.replace(".", "")
_PROBE_ARG = "--probe-cuda-runtime"
_INVENTORY_ARG = "--uninstall-inventory"
_CLEANUP_ARG = "--uninstall-cleanup"
# 首页等服务最多 90 秒，60 秒探针超时后仍留有时间启动 HTTP 服务。
_PROBE_TIMEOUT_SECONDS = 60
_PROBE_CACHE = "verified-gpu.json"
_dll_handles = []
_cuda_startup_result = {"status": "not_checked", "reason": None}


def cuda_runtime_compat_tag(bundled_torch_version):
    match = re.match(r"^(\d+\.\d+)\.", bundled_torch_version)
    if not match:
        raise ValueError(f"无法识别内置 PyTorch 版本 {bundled_torch_version}")
    python = f"py{sys.version_info.major}{sys.version_info.minor}"
    return f"{python}-torch{match[1]}-{_CUDA_VARIANT}"


def _read_cuda_manifest(folder, tag):
    manifest_file = folder / "manifest.json"
    if not stat.S_ISREG(direct_path_stat(manifest_file).st_mode):
        raise ValueError("manifest 不是普通文件")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1 or not isinstance(manifest.get("ready"), bool)
            or manifest.get("compat_tag") != tag):
        raise ValueError("manifest 格式不支持或兼容标签不匹配")
    return manifest


def _cuda_package_entries(folder, *, variant=None):
    """列出已确认无链接的包内文件。variant 只用于首层包名白名单。"""
    with os.scandir(folder) as entries:
        for entry in entries:
            if variant is not None and not is_cuda_wheel_package(entry.name, variant=variant):
                raise ValueError(f"扩展目录包含不支持的项目：{entry.name}")
            info = entry.stat(follow_symlinks=False)
            if is_link_or_reparse_point(info) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                raise ValueError(f"扩展目录包含链接或其他不支持的文件：{entry.name}")
            path = Path(entry.path)
            yield path, info
            if stat.S_ISDIR(info.st_mode):
                yield from _cuda_package_entries(path)


def _validated_extension(folder, tag, *, allow_unready=False, inventory=None):
    manifest = _read_cuda_manifest(folder, tag)
    if not manifest["ready"] and not allow_unready:
        raise ValueError("manifest 尚未就绪")
    packages = folder / "site-packages"
    torch_init = packages / "torch/__init__.py"
    torch_lib = packages / "torch/lib"
    if (not stat.S_ISREG(direct_path_stat(torch_init).st_mode)
            or not stat.S_ISDIR(direct_path_stat(torch_lib).st_mode)):
        raise ValueError("扩展缺少独立的 torch 包或 torch/lib")
    # 内置依赖继续用锁定版本，外置包只允许提供 torch wheel 的文件。
    files = []
    for path, info in _cuda_package_entries(packages, variant=_CUDA_VARIANT):
        if inventory is not None and stat.S_ISREG(info.st_mode):
            relative = path.relative_to(packages)
            # Python 首次导入会写字节码缓存，不属于安装组件。上面的链接校验仍覆盖它。
            if "__pycache__" not in relative.parts:
                files.append((str(relative), info.st_size, info.st_mtime_ns))
    if inventory is not None:
        inventory.extend((str(folder), manifest, sorted(files)))
    return packages


def is_cuda_wheel_package(name, *, variant=_CUDA_VARIANT):
    return name in {"torch", "torchgen", "functorch"} or bool(
        re.fullmatch(rf"torch-[0-9.]+\+{re.escape(variant)}\.dist-info", name)
    )


def find_cuda_extension(tag, *, report_invalid=False, inventory=None):
    invalid = False
    for root in cuda_runtime_roots():
        folder = root / tag
        try:
            try:
                info = direct_path_stat(folder)
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError("兼容目录不是文件夹")
            return _validated_extension(folder, tag, inventory=inventory)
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
        raise RuntimeError("显卡加速检查没通过，请检查显卡驱动，或重新安装显卡组件。")


def _cuda_probe_fingerprint(torch_version, inventory):
    from backend.core.hardware_detector import (
        WHISPER_CUDA_DIR, WHISPER_CUDA_DLLS, windows_cuda_device_identity,
    )

    if not inventory:
        return None
    devices = windows_cuda_device_identity()
    if not devices:
        return None
    libraries = []
    library_dir = bundle_root() / WHISPER_CUDA_DIR
    for name in WHISPER_CUDA_DLLS:
        path = library_dir / name
        try:
            info = path.stat()
        except FileNotFoundError:
            libraries.append((str(path), None))
        except OSError:
            return None
        else:
            libraries.append((str(path), info.st_size, info.st_mtime_ns))
    visible = [os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_PATH")]
    program = Path(sys.executable).stat()
    parts = [sys.executable, program.st_size, program.st_mtime_ns, torch_version,
             devices, visible, libraries, inventory]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _probe_cache_matches(path, fingerprint):
    if not fingerprint:
        return False
    try:
        if runtime_paths.data_owner_path(path) and not runtime_paths.owned_data_file(path):
            return False
        return read_json_archive(path, max_bytes=1024) == {"signature": fingerprint, "verified": True}
    except (OSError, ValueError, RuntimeError):
        return False


def _save_probe_result(path, fingerprint, verified):
    if not fingerprint:
        return
    try:
        write_json_archive(path, {"signature": fingerprint, "verified": verified},
                           before_replace=runtime_paths.private_write_guard(path))
    except (OSError, ValueError, RuntimeError) as exc:
        _log.debug("显卡预检结果未缓存，下次启动重新检查：%s", exc)


def remember_verified_cuda(folder, tag):
    """安装或修复已经完成独立试算，首次重开即可复用。"""
    if sys.platform != "win32" or not is_frozen():
        return
    try:
        inventory = []
        _validated_extension(folder, tag, inventory=inventory)
        fingerprint = _cuda_probe_fingerprint(importlib.metadata.version("torch"), inventory)
        _save_probe_result(folder.parent / _PROBE_CACHE, fingerprint, True)
    except Exception as exc:
        _log.debug("无法记录安装后的显卡环境：%s", exc)


def _mount_windows_cuda_runtime(*, probe=False, staged_folder=None, early=False):
    if sys.platform != "win32" or not is_frozen():
        return False

    def report(status, reason=None, compat_tag=None):
        if not probe:
            _cuda_startup_result.update(status=status, reason=reason, compat_tag=compat_tag)
        return status == "enabled"

    # early 是执行任务的独立进程。HTTP 后台只核对环境，不加载外置 torch。
    inventory = None if probe else []
    fingerprint = None
    reused = False
    stage = "incompatible"
    try:
        with measure("startup.extension", early=early):
            torch_version = importlib.metadata.version("torch")
            tag = cuda_runtime_compat_tag(torch_version)
            if staged_folder is not None:
                folder = Path(staged_folder)
                if (not probe or folder.name not in {tag, ".installing-" + tag}
                        or folder.parent not in cuda_runtime_roots()):
                    raise ValueError("显卡组件临时目录无效")
                packages = _validated_extension(folder, tag, allow_unready=True)
            else:
                packages = find_cuda_extension(tag, report_invalid=True, inventory=inventory)
        if packages is None:
            if any(root.is_dir() for root in cuda_runtime_roots()):
                _log.warning("Windows GPU 扩展没有匹配版本，使用内置 CPU 版 PyTorch（%s）", tag)
            else:
                _log.warning("Windows GPU 扩展尚未安装，使用内置 CPU 版 PyTorch（%s）", tag)
            return report("not_installed", "尚未找到与当前版本匹配的显卡组件")
        stage = "probe_failed"
        if not probe:
            try:
                fingerprint = _cuda_probe_fingerprint(torch_version, inventory)
            except Exception as exc:
                _log.debug("无法确定显卡环境指纹，执行独立试算：%s", exc)
            cache = Path(packages).parent.parent / _PROBE_CACHE
            reused = _probe_cache_matches(cache, fingerprint)
            if reused:
                _log.info("显卡、驱动及组件未变化，复用已通过的独立试算")
            else:
                with measure("startup.probe", early=early):
                    probe_cuda_runtime()
            if not early:
                if not reused:
                    _save_probe_result(cache, fingerprint, True)
                return report("enabled", compat_tag=tag)
        stage = "load_failed"
        if "torch" in sys.modules:
            raise RuntimeError("当前进程已加载 PyTorch")
        try:
            with measure("startup.torch", early=early):
                _load_external_torch(packages, tag, probe=probe)
        except Exception:
            if not reused:
                raise
            # 实际加载异常使启动时的试算结论失效。独立重查通过才重试本进程。
            _save_probe_result(cache, fingerprint, False)
            reused = False
            stage = "probe_failed"
            with measure("startup.probe", early=early):
                probe_cuda_runtime()
            stage = "load_failed"
            with measure("startup.torch", early=early):
                _load_external_torch(packages, tag, probe=False)
    except subprocess.TimeoutExpired as exc:
        _log.warning("Windows GPU 扩展探针等待超过 %s 秒，使用内置 CPU 版 PyTorch", exc.timeout)
        return report("probe_failed", "检查显卡用时过长，请稍后重试。")
    except Exception as exc:
        _log.warning("跳过 Windows GPU 扩展，使用内置 PyTorch：%s", exc)
        reason = {
            "incompatible": "显卡组件版本不匹配或文件不完整",
            "probe_failed": "显卡加速检查没通过，请检查显卡驱动。",
            "load_failed": "听墨没能启用显卡加速，请检查显卡驱动，或重新安装显卡组件。",
        }
        return report(stage, reason[stage])
    if not probe and not reused:
        _save_probe_result(cache, fingerprint, True)
    return report("enabled", compat_tag=tag)


def _maintenance_locks_held(kernel, install):
    import ctypes

    # NSIS 以共享模式 0 独占安装租约。探测允许其他读者共存，与 Rust 的 setup_lease_held 一致。
    setup = str(install / ".tingmo-setup.lock")
    attributes = kernel.GetFileAttributesW(setup)
    if attributes == 0xFFFFFFFF or attributes & (0x10 | 0x400):
        return False
    lease = kernel.CreateFileW(setup, 0x80000000, 7, None, 3, 0x00200080, None)
    if lease != ctypes.c_void_p(-1).value:
        kernel.CloseHandle(lease)
        return False
    if ctypes.get_last_error() != 32:  # ERROR_SHARING_VIOLATION
        return False

    # 与 Rust 的 instance_key 一致，取 App 上一级目录的卷号和 128 位文件 ID。
    root = direct_path_stat(install.parent)
    if not stat.S_ISDIR(root.st_mode) or not root.st_ino:
        return False
    name = rf"Global\TingMo.Desktop.{root.st_dev:016x}.{root.st_ino:032x}"
    # 维护父进程在整个清理调用期间保管创建者句柄。子进程只打开已有对象，
    # 每次核验后立即关闭，以免自己延长这把运行锁的寿命。
    mutex = kernel.OpenMutexW(0x00100000, False, name)  # SYNCHRONIZE
    if not mutex:
        return False
    return bool(kernel.CloseHandle(mutex))


def _maintenance_authorized():
    """仅接受同一 App 中维护窗口的管道，且安装器和维护窗口仍分别占有两把锁。"""
    if sys.platform != "win32" or not is_frozen():
        return False
    import ctypes
    from ctypes import wintypes
    import msvcrt

    install = Path(os.environ.get("VSUB_INSTALL_DIR", ""))
    if (not install.is_absolute() or install.name.casefold() != "app"
            or Path(sys.executable) != install / "backend-dist/tingmo-backend.exe"):
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE
    word = wintypes.DWORD
    kernel.OpenProcess.argtypes = [word, wintypes.BOOL, word]
    kernel.OpenProcess.restype = handle
    kernel.CloseHandle.argtypes = [handle]
    kernel.QueryFullProcessImageNameW.argtypes = [handle, word, wintypes.LPWSTR, ctypes.POINTER(word)]
    kernel.GetFileType.argtypes = [handle]
    kernel.GetFileAttributesW.argtypes = [wintypes.LPCWSTR]
    kernel.GetFileAttributesW.restype = word
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, word, word, ctypes.c_void_p, word, word, handle]
    kernel.CreateFileW.restype = handle
    kernel.OpenMutexW.argtypes = [word, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.OpenMutexW.restype = handle
    try:
        if not stat.S_ISDIR(direct_path_stat(install).st_mode):
            return False
        for path in (Path(sys.executable), install / "TingMo.exe"):
            info = direct_path_stat(path)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return False
        if kernel.GetFileType(msvcrt.get_osfhandle(sys.stdin.fileno())) != 3:  # FILE_TYPE_PIPE
            return False
        parent = kernel.OpenProcess(0x1000, False, os.getppid())
        if not parent:
            return False
        try:
            exe = ctypes.create_unicode_buffer(32768)
            length = word(len(exe))
            if (not kernel.QueryFullProcessImageNameW(parent, 0, exe, ctypes.byref(length))
                    or Path(exe.value) != install / "TingMo.exe"):
                return False
            return _maintenance_locks_held(kernel, install)
        finally:
            kernel.CloseHandle(parent)
    except (OSError, ValueError, AttributeError):
        return False


def main(argv=None):
    multiprocessing.freeze_support()
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--check-license-runtime"]:
        # 仅供验包。离线确认设备可识别、内置公钥能拒绝无效签名，不读取或输出用户授权。
        from backend import license_client, license_verify
        try:
            device = license_client.get_device_hash()
        except license_client.DeviceIdError:
            return 1
        if not device.strip():
            return 1
        # 空对象配 64 字节全零签名，确保验证走到验签这一步。
        sample = {"format": "vsub-license-v1", "payload_b64": "e30", "signature": "A" * 86}
        result = license_verify.verify_license_data(sample, device)
        return 0 if not result.valid and result.reason == "invalid_signature" else 1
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
    if argv[:1] == [_CLEANUP_ARG]:
        if len(argv) != 1 or not _maintenance_authorized():
            return 1
        from backend.uninstall_inventory import cleanup_inventory
        try:
            message = sys.stdin.buffer.read(2 * 1024 * 1024 + 1)
            if len(message) > 2 * 1024 * 1024:
                return 1
            result = cleanup_inventory(json.loads(message), authorized=_maintenance_authorized)
        except (OSError, ValueError, RuntimeError):
            return 1
        print(json.dumps(result, ensure_ascii=True))
        return 0
    if argv[:1] == [_PROBE_ARG]:
        if len(argv) not in (1, 2):
            return 1
        folder = argv[1] if len(argv) == 2 else None
        return 0 if _mount_windows_cuda_runtime(probe=True, staged_folder=folder) else 1
    log_startup_probe = sys.platform == "win32" and is_frozen() and argv[:1] != ["--worker"]
    if log_startup_probe:
        from backend.global_logs import start_global_logging, stop_global_logging
        start_global_logging(settings_root() / "logs")
    is_worker = argv[:1] == ["--worker"]
    with measure("startup.cuda_check", early=is_worker):
        _mount_windows_cuda_runtime(early=is_worker)
    if log_startup_probe:
        # Uvicorn 会重设日志，交由 FastAPI startup 重新挂载文件日志。
        stop_global_logging()
    if is_worker:
        sys.argv[1:] = argv[1:]
        with measure("startup.worker_imports", early=True):
            from backend import worker
        return worker.main()
    from backend import model_registry
    from backend.main import run
    model_registry.cuda_startup_result = dict(_cuda_startup_result)
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
