"""从独立的临时用户目录启动已打包的后端，通过本机 HTTP 检查实际安装资源。"""

import argparse
import http.client
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time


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
    return dict(env, HOME=str(home), USERPROFILE=str(home), CFFIXED_USER_HOME=str(home),
                TMPDIR=str(home), TEMP=str(home), TMP=str(home), LANG="en_US.UTF-8", PATH=path,
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                DO_NOT_TRACK="1", PYCRYPTODOME_DISABLE_GMP="1", VSUB_PORT=str(port),
                VSUB_BUNDLED_BIN_DIR=str(resources / "bin"))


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
        worker = subprocess.run([backend, "--worker"], cwd=tmp, env=env, capture_output=True, timeout=120)
        if worker.returncode != 1 or b"backend.worker <config.json>" not in worker.stderr:
            raise RuntimeError(f"worker 入口异常 ({worker.returncode}): {worker.stderr.decode(errors='replace')}")
        with subprocess.Popen([backend, "--host", "127.0.0.1", "--port", str(args.port), "--no-reload"],
                              cwd=tmp, env=env, stdin=subprocess.DEVNULL) as server:
            try:
                check_server(server, args.port, resources, require_mlx=require_mlx)
            finally:
                if server.poll() is None:
                    if os.name == "nt":
                        taskkill = Path(env["SystemRoot"]) / "System32" / "taskkill.exe"
                        subprocess.run([taskkill, "/PID", str(server.pid), "/T", "/F"], capture_output=True)
                    else:
                        server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
    print("本次执行的检查已通过，测试进程和临时用户目录已清理。")


if __name__ == "__main__":
    main()
