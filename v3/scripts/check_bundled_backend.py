"""从独立的临时用户目录检查已打包的命令行入口、HTTP 服务和随包资源。"""

import argparse
import http.client
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core.hardware_detector import WHISPER_CUDA_DIR, WHISPER_CUDA_DLLS
from backend.runtime_paths import subprocess_no_window_kwargs


_POPEN_TYPE = subprocess.Popen


def check_windows_cuda_files(resources):
    internal = resources / "backend-dist" / "_internal"
    dlls = [internal / WHISPER_CUDA_DIR / name for name in WHISPER_CUDA_DLLS]
    dlls.append(internal / "ctranslate2" / "cudnn64_9.dll")
    missing = [str(path) for path in dlls if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Windows 验包缺少 CUDA DLL：" + "、".join(missing))


def check_uninstall_inventory(backend, install, env):
    result = subprocess.run([backend, "--uninstall-inventory"], cwd=install,
                            env=dict(env, VSUB_INSTALL_DIR=str(install)),
                            capture_output=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"包内后端读取卸载清单失败（退出码 {result.returncode}）")
    try:
        data = json.loads(result.stdout.decode("utf-8"))
        if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ValueError("清单版本无效")
        if data["current_output"] is not None and not Path(data["current_output"]).is_absolute():
            raise ValueError("当前成品位置必须是绝对路径")
        for key in ("output_dirs", "protected_cache_paths", "unresolved", "cleanup_targets"):
            if not isinstance(data[key], list):
                raise ValueError(f"{key} 必须是列表")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("包内后端未输出有效的卸载清单") from exc
    print("包内后端卸载清单入口及当前用户上下文检查通过。", flush=True)


def _start_isolated_popen(command, **kwargs):
    new_session = os.name != "nt"
    if new_session:
        kwargs["start_new_session"] = True
    process = subprocess.Popen(command, **kwargs)
    if new_session and issubclass(type(process), _POPEN_TYPE):
        process._tingmo_owns_process_group = True
    return process


def _try_signal_process_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except OSError:
        return False
    return True


def _stop_process_tree(process, env):
    owns_pg = (
        os.name != "nt"
        and getattr(process, "_tingmo_owns_process_group", False) is True
        and isinstance(getattr(process, "pid", None), int)
    )
    if process.poll() is not None:
        if owns_pg:
            _try_signal_process_group(process.pid, signal.SIGKILL)
        return process.returncode
    if os.name == "nt":
        taskkill = Path(env["SystemRoot"]) / "System32" / "taskkill.exe"
        try:
            subprocess.run(
                [taskkill, "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, timeout=5, **subprocess_no_window_kwargs(),
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif not (owns_pg and _try_signal_process_group(process.pid, signal.SIGTERM)):
        process.terminate()
    try:
        code = process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if not (owns_pg and _try_signal_process_group(process.pid, signal.SIGKILL)):
            process.kill()
        return process.wait()
    if owns_pg:
        # 父进程退出后，同组子进程可能仍在运行。
        _try_signal_process_group(process.pid, signal.SIGKILL)
    return code


def check_sound_map(backend, resources, home, env):
    suffix = ".exe" if os.name == "nt" else ""
    bundled_bin = resources / "bin"
    ffmpeg = bundled_bin / ("ffmpeg" + suffix)
    media = home / "人声 测试 (样本 1).m4a"
    sample = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=0.4", "-ac", "2", "-c:a", "aac", str(media)],
        stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=20,
        **subprocess_no_window_kwargs(),
    )
    if sample.returncode != 0:
        raise RuntimeError(f"声音地图验包样本生成失败：{sample.stderr.decode('utf-8', errors='replace')}")
    cache_dir = home / "sound-map-cache"
    command = [backend, "--worker", "--check-sound-map", str(media), str(cache_dir)]
    with tempfile.TemporaryFile(dir=home) as stderr:
        with _start_isolated_popen(
            command, cwd=home, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=stderr, **subprocess_no_window_kwargs(),
        ) as child:
            wait_started = time.monotonic()
            try:
                return_code = child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                return_code = None
            wait_seconds = time.monotonic() - wait_started
            if return_code != 0:
                cleanup_code = _stop_process_tree(child, env)
                stderr_size = stderr.seek(0, os.SEEK_END)
                stderr.seek(max(0, stderr_size - 4096))
                detail = stderr.read().decode("utf-8", errors="replace").strip()
                reason = (f"等待超过 60 秒超时，清理退出码 {cleanup_code}" if return_code is None else
                          f"运行失败，进程退出码 {return_code}")
                raise RuntimeError(
                    f"包内声音地图{reason}（实际等待 {wait_seconds:.2f} 秒，stderr 原始总字节数 {stderr_size}）\n{detail}"
                )

    try:
        record = json.loads((cache_dir / "sound_map.json").read_text(encoding="utf-8"))
        samples = record["total_samples"]
        if record["map_status"] != "ok" or type(samples) is not int or samples <= 0:
            raise ValueError("声音地图不可用或没有采样")
        if record["map_input_identity"]["track_identity"]["codec"] != "aac":
            raise ValueError("声音地图未绑定 AAC 音轨")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("包内声音地图未返回有效的结果") from exc
    print(f"包内声音地图检查通过，共 {samples} 个采样。", flush=True)


def isolated_env(resources, home, port):
    # 只继承 Windows 系统运行库需要的环境。用户配置、Python 环境和开发工具均来自空白起点。
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive", "COMSPEC",
                                      "PATHEXT", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS")
           if k in os.environ}
    path = "/usr/bin:/bin"
    if os.name == "nt":
        # PyTorch 在加载千问时用 getpass.getuser() 生成缓存路径，给隔离环境一个临时用户名。
        env["USERNAME"] = "tingmo-smoke"
        windows = Path(env["SystemRoot"])
        path = os.pathsep.join(map(str, (windows / "System32", windows)))
        for key, folder in (("APPDATA", "Roaming"), ("LOCALAPPDATA", "Local")):
            directory = home / "AppData" / folder
            directory.mkdir(parents=True)
            env[key] = str(directory)
    # 下载组件能借用本机的 GMP 数学库，验包时使用它自带的计算实现。
    bundled_bin = str(resources / "bin")
    return dict(env, HOME=str(home), USERPROFILE=str(home), CFFIXED_USER_HOME=str(home),
                TMPDIR=str(home), TEMP=str(home), TMP=str(home), LANG="en_US.UTF-8",
                PATH=os.pathsep.join((bundled_bin, path)),
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                DO_NOT_TRACK="1", PYCRYPTODOME_DISABLE_GMP="1", VSUB_PORT=str(port),
                VSUB_BUNDLED_BIN_DIR=bundled_bin)


def get(port, path, timeout=120):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"GET {path} 返回 HTTP {response.status}")
        body = response.read()
        print(f"GET {path}  200  {len(body):,} 字节", flush=True)
        return body
    finally:
        conn.close()


def host_has_metal_device():
    # 直接问系统，避免用待验的 MLX 自己判断宿主机有没有 GPU。
    import ctypes

    metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    create_device = metal.MTLCreateSystemDefaultDevice
    create_device.argtypes = []
    create_device.restype = ctypes.c_void_p
    device = create_device()
    if not device:
        return False
    release = ctypes.CDLL("/usr/lib/libobjc.A.dylib").objc_release
    release.argtypes = [ctypes.c_void_p]
    release.restype = None
    release(device)
    return True


def prepare_mlx_check(resources, *, force=False):
    """核对 Apple 芯片包的文件，返回验包时是否要求 Qwen 使用 MLX。"""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        if force:
            raise SystemExit("--require-mlx 需要在 Apple 芯片 Mac 上运行")
        return False
    internal = resources / "backend-dist" / "_internal"
    for name in ("libmlx.dylib", "mlx.metallib"):
        if not (internal / name).is_file():
            raise FileNotFoundError(f"缺少 MLX 随包文件 {internal / name}")
    if force or host_has_metal_device():
        return True
    print("MLX 随包文件齐全。当前系统未提供 Metal 设备，MLX 运行待真机验收。", flush=True)
    return False


def check_server(server, port, resources, *, require_mlx=False):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"后端提前退出，退出码 {server.returncode}")
        try:
            health = json.loads(get(port, "/api/health", timeout=2))
            break
        except OSError:
            time.sleep(0.5)
    else:
        raise TimeoutError("等待独立后端启动超时")

    status = json.loads(get(port, "/api/env"))
    license_status = json.loads(get(port, "/api/license/status"))
    page = get(port, "/").decode("utf-8")
    font_name = "SarasaUiSC-Regular.ttf"
    font = get(port, "/fonts/" + font_name)
    font_file = resources / "backend-dist" / "_internal" / "frontend" / "fonts" / font_name
    ffmpeg = status["ffmpeg"]
    executable = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    packages = {k: status[k].get("installed_pkg") for k in ("whisper", "qwen_asr", "qwen_aligner", "sensevoice")}
    qwen_backend = status["qwen_asr"].get("backend") or "未报告"
    print(f"FFmpeg {ffmpeg}，语音组件 {packages}，Qwen ASR 后端 {qwen_backend}，"
          f"yt-dlp {status['ytdlp']}，激活检查 {license_status}", flush=True)
    checks = {
        "服务健康": health.get("ok") is True,
        "随包 FFmpeg 和 libass": ffmpeg.get("installed") is True and ffmpeg.get("has_libass") is True
            and Path(ffmpeg.get("path") or "") == resources / "bin" / executable,
        **{name: installed is True for name, installed in packages.items()},
        "yt-dlp": status["ytdlp"].get("ready") is True,
        "设备号和激活检查": license_status.get("enforced") is True and license_status.get("reason") == "not_found",
        "听墨首页": "听墨" in page,
        "完整的随包字体": len(font) > 23_000_000 and font == font_file.read_bytes(),
    }
    if require_mlx:
        checks[f"Qwen ASR 应使用 MLX（实际为 {qwen_backend}）"] = qwen_backend == "mlx"
    if os.name == "nt":
        whisper = status["whisper"]
        checks["Whisper CPU 运行时"] = whisper.get("runtime_ready") is True
        checks[f"Whisper CUDA DLL 加载（{whisper.get('cuda_error') or '正常'}）"] = (
            whisper.get("cuda_libraries_ready") is True)
        checks[f"Windows Qwen PyTorch 后端（实际为 {qwen_backend}）"] = qwen_backend == "pytorch"
    failures = [item for item, ok in checks.items() if not ok]
    if failures:
        raise RuntimeError("验包失败：" + "、".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path, help="包含 bin 和 backend-dist 的安装资源目录")
    parser.add_argument("--port", type=int, default=18966)
    parser.add_argument("--require-mlx", action="store_true",
                        help="强制要求 Qwen 使用 MLX。有可用 Metal 设备的 Apple 芯片 Mac 默认执行此项检查。")
    args = parser.parse_args()
    resources = args.resources.resolve(strict=True)
    if os.name == "nt":
        check_windows_cuda_files(resources)
    require_mlx = prepare_mlx_check(resources, force=args.require_mlx)
    backend = resources / "backend-dist" / ("tingmo-backend.exe" if os.name == "nt" else "tingmo-backend")
    # 已有服务占着端口时直接报错，避免从另一份程序取得假阳性。
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", args.port))
        except OSError as exc:
            raise SystemExit(f"无法监听测试端口 127.0.0.1:{args.port}（{exc}）") from exc
    with tempfile.TemporaryDirectory(prefix="tingmo-smoke-") as tmp:
        env = isolated_env(resources, Path(tmp), args.port)
        if os.name == "nt":
            install = Path(tmp) / "听墨 测试安装"
            install.mkdir()
            check_uninstall_inventory(backend, install, env)
        worker = subprocess.run([backend, "--worker"], cwd=tmp, env=env, capture_output=True, timeout=120)
        if worker.returncode != 1 or b"backend.worker <config.json>" not in worker.stderr:
            raise RuntimeError(f"worker 入口异常 ({worker.returncode}): {worker.stderr.decode(errors='replace')}")
        check_sound_map(backend, resources, Path(tmp), env)
        with _start_isolated_popen(
            [backend, "--host", "127.0.0.1", "--port", str(args.port), "--no-reload"],
            cwd=tmp, env=env, stdin=subprocess.DEVNULL,
        ) as server:
            try:
                check_server(server, args.port, resources, require_mlx=require_mlx)
            finally:
                _stop_process_tree(server, env)
    print("本次执行的检查已通过，测试进程和临时用户目录已清理。")


if __name__ == "__main__":
    main()
