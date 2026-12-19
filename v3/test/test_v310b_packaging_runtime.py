"""听墨独立后端的路径、命令行和打包布局。使用临时素材，不下载模型或启动打包器。"""

import ast
import getpass
import importlib.metadata
import importlib.util
import json
import logging
import multiprocessing
import os
import platform
import runpy
import select
import shutil
import signal
import subprocess
import sys
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from backend.license_verify import DEFAULT_PUBLIC_KEY_B64 as EMBEDDED_PUBLIC_KEY_B64

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


V3 = Path(__file__).resolve().parents[1]
NO_WINDOW = 0x08000000
BELOW_NORMAL = 0x00004000


def test_development_paths_and_unchanged_path(monkeypatch):
    from backend import runtime_paths as paths

    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delenv("VSUB_BUNDLED_BIN_DIR", raising=False)
    assert not paths.is_frozen()
    assert paths.bundle_root() == V3
    assert paths.frontend_dir() == V3 / "frontend"
    assert paths.fonts_dir() == V3 / "frontend" / "fonts"
    assert paths.pyproject_path() == V3 / "pyproject.toml"
    assert paths.bundled_bin_dirs() == []
    env = {"PATH": os.pathsep + "original"}
    assert paths.prepend_bundled_bin_to_path(env) == {"PATH": os.pathsep + "original"}


def test_frozen_resource_roots_and_sibling_fallback(tmp_path, monkeypatch):
    from backend import runtime_paths as paths

    exe = tmp_path / "backend-dist" / "tingmo-backend"
    internal = exe.parent / "_internal"
    for root in (internal, exe.parent):
        (root / "frontend" / "fonts").mkdir(parents=True)
        (root / "pyproject.toml").touch()
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    assert paths.is_frozen() and paths.bundle_root() == internal
    assert paths.frontend_dir() == internal / "frontend"
    assert paths.fonts_dir() == internal / "frontend/fonts"
    assert paths.pyproject_path() == internal / "pyproject.toml"

    (internal / "frontend/fonts").rmdir()
    assert paths.fonts_dir() == exe.parent / "frontend/fonts"
    (internal / "frontend").rmdir()
    (internal / "pyproject.toml").unlink()
    assert paths.frontend_dir() == exe.parent / "frontend"
    assert paths.pyproject_path() == exe.parent / "pyproject.toml"
    monkeypatch.delattr(sys, "_MEIPASS")
    assert paths.bundle_root() == exe.parent


def test_bundled_bin_order_and_idempotent_path(tmp_path, monkeypatch):
    from backend import runtime_paths as paths

    dist = tmp_path / "backend-dist"
    internal = dist / "_internal"
    bins = [tmp_path / "指定 bin", internal / "bin", dist / "bin", tmp_path / "bin"]
    for directory in bins:
        directory.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(dist / "tingmo-backend"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setenv("VSUB_BUNDLED_BIN_DIR", str(bins[0]))
    assert paths.bundled_bin_dirs() == bins
    monkeypatch.setenv("PATH", "system")
    assert paths.prepend_bundled_bin_to_path()["PATH"].split(os.pathsep) == [*map(str, bins), "system"]
    assert os.environ["PATH"] == "system"
    env = {"PATH": os.pathsep.join(["system", str(bins[0]), str(bins[2])]), "other": "kept"}
    for _ in range(2):
        assert paths.prepend_bundled_bin_to_path(env) is env
        assert env["PATH"].split(os.pathsep) == [*map(str, bins), "system"]
        assert env["other"] == "kept"
    monkeypatch.setenv("VSUB_BUNDLED_BIN_DIR", str(bins[2]))
    assert paths.bundled_bin_dirs() == [bins[2], bins[1], bins[3]]
    monkeypatch.setenv("VSUB_BUNDLED_BIN_DIR", str(tmp_path / "missing"))
    bins[1].rmdir()
    assert paths.bundled_bin_dirs() == bins[2:]


def test_frozen_service_mount_version_and_ffprobe(tmp_path):
    root = tmp_path / "运行资源"
    (root / "frontend/fonts").mkdir(parents=True)
    (root / "bin").mkdir()
    probe = root / "bin" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    probe.touch(mode=0o755)
    (root / "pyproject.toml").write_text('[project]\nversion="4.2a"\n', encoding="utf-8")
    # 独立解释器走真实模块初始化，避免更改其他测试已挂载的静态目录。
    script = """
from pathlib import Path
import os, shutil, sys
root, probe = map(Path, sys.argv[1:])
sys.frozen = True
sys._MEIPASS = str(root)
from backend import main
from backend.core import subtitler
assert Path(main.app.routes[-1].app.directory) == root / 'frontend'
assert subtitler._FONTS_DIR == root / 'frontend/fonts'
assert Path(shutil.which('ffprobe')) == probe
assert main._detect_version() == '4.2a'
(root / 'pyproject.toml').unlink()
assert main._detect_version() == 'env-version'
del os.environ['VSUB_APP_VERSION']
assert main._detect_version() == 'dev'
"""
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path),
           "VSUB_APP_VERSION": "env-version", "VSUB_BUNDLED_BIN_DIR": ""}
    subprocess.run([sys.executable, "-c", script, str(root), str(probe)], cwd=V3,
                   env=env, check=True, timeout=30)


@pytest.mark.parametrize("mode", ["server", "worker"])
def test_desktop_entry_dispatch_and_freeze_support(monkeypatch, mode):
    from backend import desktop_entry

    calls = []
    monkeypatch.setattr(multiprocessing, "freeze_support", lambda: calls.append("freeze"))
    monkeypatch.setattr(sys, "argv", ["tingmo-backend"])
    if mode == "worker":
        from backend import worker
        args = ["任务 文件/config.json"]
        monkeypatch.setattr(worker, "main", lambda: calls.append(sys.argv[1:]))
        sys.argv.extend(["--worker", *args])
    else:
        from backend import main
        args = ["--host", "127.0.0.1", "--port", "18779", "--no-reload"]
        monkeypatch.setattr(main, "run", calls.append)
        sys.argv.extend(args)
    desktop_entry.main()
    assert calls == ["freeze", args]


def test_service_and_worker_read_packaged_version_without_stdlib_toml(tmp_path, monkeypatch, caplog):
    from backend import main, worker

    (tmp_path / "pyproject.toml").write_text('[project]\nversion="3.10-test"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    # 3.10 没有标准库 tomllib，使用相同接口的 tomli。
    monkeypatch.setitem(sys.modules, "tomllib", None)
    monkeypatch.setitem(sys.modules, "tomli", tomllib)
    monkeypatch.setenv("VSUB_APP_VERSION", "fallback")
    assert main._detect_version() == "3.10-test"

    config = tmp_path / "config.json"
    config.write_text('{"_export_only": true}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["tingmo-backend", str(config)])
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", "test-run")
    monkeypatch.setattr(worker, "_setup_file_log", lambda job: (tmp_path / "user.log", tmp_path / "debug.log"))
    monkeypatch.setattr(worker, "_run_pure_export", lambda *args: None)
    with caplog.at_level(logging.INFO, logger="worker"):
        worker.main()
    assert "版本: 3.10-test" in caplog.messages


@pytest.mark.parametrize("entry", [("backend.desktop_entry", "--worker"), ("backend.worker",)])
def test_desktop_worker_sound_map_check_exits_with_status(entry):
    from backend import desktop_entry
    from backend.core import sound_map

    cmd = [sys.executable, "-m", *entry, "--check-sound-map"]
    result = subprocess.run(cmd, cwd=V3, capture_output=True, timeout=20)

    assert result.returncode == 2, result.stderr.decode(errors="replace")
    assert b"--check-sound-map <media> <cache_dir>" in result.stderr
    assert "--sound-map" not in Path(desktop_entry.__file__).read_text(encoding="utf-8")
    for name in ("_watch_parent_pipe", "stop_sound_map_process", "_run_cli", "main"):
        assert not hasattr(sound_map, name)


def test_desktop_worker_sound_map_check_runs_end_to_end(tmp_path, monkeypatch):
    from backend.core import sound_map

    monkeypatch.delenv("VIDEO_SUBBER_RUN_ID", raising=False)
    media = tmp_path / "中文 空格.wav"
    cache = tmp_path / "声音地图 缓存"
    with wave.open(str(media), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", ""))
        handle.writeframes(bytes(3200))
    cmd = [sys.executable, "-m", "backend.desktop_entry", "--worker", "--check-sound-map",
           str(media), str(cache)]
    result = subprocess.run(cmd, cwd=V3, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)

    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert result.stdout == b""
    stages = [line for line in result.stderr.splitlines() if line.startswith(b"sound-map stage=")]
    assert stages == [b"sound-map stage=" + stage for stage in (
        b"worker_start", b"numpy_done", b"onnx_done", b"decode_done", b"vad_done",
    )]
    record = sound_map.validate_map_record(
        json.loads((cache / "sound_map.json").read_text(encoding="utf-8")),
    )
    assert record["map_status"] == "ok"
    assert record["total_samples"] == 1600


def test_worker_sound_map_check_rejects_empty_audio_and_restores_logging(tmp_path, capsys):
    from backend import worker

    media = tmp_path / "空音频.wav"
    with wave.open(str(media), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", ""))
        handle.writeframes(b"")
    logger = logging.getLogger("worker")
    level, handlers = logger.level, list(logger.handlers)

    assert worker._run_sound_map_check(media, tmp_path / "cache") == 4
    stderr = capsys.readouterr().err
    assert "sound-map stage=worker_start" in stderr
    assert "声音地图自检失败" in stderr
    assert logger.level == level
    assert logger.handlers == handlers


def test_frozen_sound_map_prefers_bundled_vad_asset(tmp_path, monkeypatch):
    from backend.core import sound_map

    asset_relative = Path("faster_whisper/assets/silero_vad_v6.onnx")
    internal = tmp_path / "_internal"
    bundled = internal / asset_relative
    fallback = tmp_path / "site-packages" / asset_relative
    for asset in (bundled, fallback):
        asset.parent.mkdir(parents=True)
        asset.touch()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    lookup = Mock(return_value=SimpleNamespace(origin=str(fallback.parents[1] / "__init__.py")))
    monkeypatch.setattr(sound_map, "find_spec", lookup)

    assert sound_map.bundled_vad_asset_path() == bundled
    lookup.assert_not_called()
    bundled.unlink()
    assert sound_map.bundled_vad_asset_path() == fallback
    lookup.assert_called_once_with("faster_whisper")


@pytest.mark.parametrize("target,filename", [("win32", "ffmpeg.exe"), ("darwin", "ffmpeg")])
def test_bundled_ffmpeg_first_and_platform_flags(tmp_path, monkeypatch, target, filename):
    from backend import env_check, runtime_paths
    from backend.core import subtitler

    bundled = tmp_path / "内置工具"
    system = tmp_path / "系统工具"
    bundled.mkdir()
    system.mkdir()
    binary = bundled / filename
    binary.touch(mode=0o755)
    (system / filename).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(system))
    monkeypatch.setenv("VSUB_BUNDLED_BIN_DIR", str(bundled))
    monkeypatch.setattr(sys, "platform", target)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", BELOW_NORMAL, raising=False)
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "configuration: --enable-libass", ""))
    monkeypatch.setattr(subprocess, "run", run)
    assert env_check.check_ffmpeg() == {"installed": True, "has_libass": True, "path": str(binary)}
    assert run.call_args.args[0] == [str(binary), "-version"]
    assert subtitler._find_ffmpeg() == str(binary)
    flags = {"creationflags": NO_WINDOW | BELOW_NORMAL} if target == "win32" else {}
    assert runtime_paths.subprocess_no_window_kwargs() == flags
    assert {k: v for k, v in run.call_args.kwargs.items() if k == "creationflags"} == flags


@pytest.mark.parametrize("frozen", [False, True])
def test_worker_commands_and_inherited_bin(tmp_path, monkeypatch, frozen):
    from backend import worker_manager

    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    if frozen:
        internal = tmp_path / "后端 安装目录" / "_internal"
        internal.mkdir(parents=True)
        monkeypatch.setattr(sys, "executable", str(internal.parent / "tingmo-backend.exe"))
        monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", BELOW_NORMAL, raising=False)
    monkeypatch.setenv("VSUB_BUNDLED_BIN_DIR", str(tmp_path))
    system = tmp_path / "system"
    monkeypatch.setattr(worker_manager, "check_ffmpeg", lambda: {"path": str(system / "ffmpeg.exe")})
    popen = Mock(side_effect=OSError("截取启动命令"))
    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(OSError, match="截取启动命令"):
        worker_manager.WorkerManager().start("job", tmp_path, "中文 视频.mp4", {}, run_id="run1")
    prefix = ["--worker"] if frozen else ["-m", "backend.worker"]
    assert popen.call_args.args[0] == [sys.executable, *prefix, str(tmp_path / "config.json")]
    kwargs = popen.call_args.kwargs
    assert kwargs["creationflags"] == NO_WINDOW | BELOW_NORMAL
    assert kwargs["env"]["PATH"].split(os.pathsep)[:2] == [str(tmp_path), str(system)]
    assert Path(kwargs["cwd"]) == (internal if frozen else V3)
    assert kwargs["env"]["VIDEO_SUBBER_RUN_ID"] == "run1"


@pytest.mark.parametrize("frozen", [False, True])
def test_sound_map_runs_in_process_without_spawning_python_child(tmp_path, monkeypatch, frozen):
    from backend import worker
    from backend.core import extractor, sound_map

    media = tmp_path / "中文 视频.wav"
    media.write_bytes(b"media")
    vad = tmp_path / "vad.onnx"
    vad.write_bytes(b"vad")
    monkeypatch.setattr(sound_map, "bundled_vad_asset_path", lambda: vad)
    monkeypatch.setattr(extractor, "probe_audio_track_identity", lambda p: {
        "index": 0, "codec": "pcm_s16le", "sample_rate": 16000, "channels": 1,
    })
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    cache = tmp_path / "缓存"
    popen = Mock(side_effect=AssertionError("声音地图不应启动 Python 子进程"))
    monkeypatch.setattr(subprocess, "Popen", popen)

    def compute(path, *, map_input_identity, diagnostics, timeout, stage_callback, _cancel_token=None):
        assert path == media
        assert timeout == worker._SOUND_MAP_TIMEOUT_SECONDS
        stage_callback("vad_done")
        diagnostics.update(decode_seconds=0.1, vad_seconds=0.1, total_seconds=0.3, peak_memory_bytes=None)
        return sound_map.make_map_record(map_input_identity, [], total_samples=1600)

    compute_spy = Mock(side_effect=compute)
    monkeypatch.setattr(sound_map, "compute_sound_map", compute_spy)
    record, branch = worker._acquire_task_sound_map(media, cache)

    popen.assert_not_called()
    compute_spy.assert_called_once()
    assert branch == "recomputed"
    assert record["total_samples"] == 1600


def test_windows_language_probe_starts_ffmpeg_without_console(tmp_path, monkeypatch):
    from backend.core import whisper_runner

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", NO_WINDOW, raising=False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", BELOW_NORMAL, raising=False)
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", run)
    clip = Path(whisper_runner._create_language_probe_clip(str(tmp_path / "普通话 片段.wav")))
    try:
        assert run.call_args.args[0][0] == "ffmpeg"
        assert run.call_args.kwargs["creationflags"] == NO_WINDOW | BELOW_NORMAL
        assert run.call_args.kwargs["stdin"] == subprocess.DEVNULL
    finally:
        clip.unlink()


@pytest.mark.parametrize("source", [
    "core/subtitler.py", "core/extractor.py", "output_artifacts.py", "core/qwen_asr_runner.py",
    "device_id.py",
])
def test_media_subprocesses_forward_window_flags(source):
    tree = ast.parse((V3 / "backend" / source).read_text(encoding="utf-8"))
    runs = [call for call in ast.walk(tree) if isinstance(call, ast.Call)
            and ast.unparse(call.func) == "subprocess.run"]
    assert runs
    for call in runs:
        assert any(kw.arg is None and ast.unparse(kw.value) == "subprocess_no_window_kwargs()"
                   for kw in call.keywords), f"{source}:{call.lineno}"


def test_tauri_launches_the_bundled_backend_in_a_windows_job():
    rust = (V3 / "src-tauri/src/main.rs").read_text(encoding="utf-8")
    assert "app.path().resource_dir()" in rust
    for item in ('"backend-dist"', '"tingmo-backend.exe"', '"tingmo-backend"', '"VSUB_BUNDLED_BIN_DIR"',
                 '"--host"', '"127.0.0.1"', '"--port"', '"--no-reload"', '"VSUB_PORT"'):
        assert item in rust
    assert 'windows_subsystem = "windows"' in rust
    assert "windows_backend::spawn(&mut command)" in rust
    flags = rust.partition(".creation_flags(")[2].split(")", 1)[0]
    assert {"CREATE_NO_WINDOW", "CREATE_SUSPENDED"} <= {flag.strip() for flag in flags.split("|")}


def test_windows_cleans_up_the_backend_tree_even_if_the_root_pid_has_exited():
    rust = (V3 / "src-tauri/src/main.rs").read_text(encoding="utf-8")
    assert "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE" in rust, "只按父进程 PID 结束时，父进程先退出就会漏掉后代"
    assert "ResumeThread" in rust and "TerminateJobObject" in rust
    attach = rust.split("let started =", 1)[1].split("if let Err(error)", 1)[0]
    assert attach.index("AssignProcessToJobObject") < attach.index("resume_initial_thread")
    assert "backend.job.terminate()" in rust
    assert "while self.active_processes()? != 0" in rust


def test_release_config_maps_resources_without_requiring_them_in_dev():
    scripts = json.loads((V3 / "package.json").read_text())["scripts"]
    overlay = scripts["desktop:build"].split("--config ")[1]
    config = json.loads((V3 / overlay).read_text())
    assert config["bundle"]["resources"] == {"resources/": ""}
    base = json.loads((V3 / "src-tauri/tauri.conf.json").read_text())
    assert not base["bundle"].get("resources")


def test_mlx_dependencies_select_apple_silicon_only():
    from packaging.requirements import Requirement

    project = tomllib.loads((V3 / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = {dep.name: dep for dep in map(Requirement, project["dependencies"])}
    for name in ("mlx-whisper", "mlx-qwen3-asr"):
        marker = deps[name].marker
        assert marker is not None
        assert marker.evaluate({"platform_system": "Darwin", "platform_machine": "arm64"})
        assert not marker.evaluate({"platform_system": "Darwin", "platform_machine": "x86_64"})
        assert not marker.evaluate({"platform_system": "Windows", "platform_machine": "AMD64"})


@pytest.fixture
def packaging_project(tmp_path, monkeypatch):
    # 把真实脚本移到带中文、空格的项目中，只替换外部打包器。
    from backend.core.hardware_detector import WHISPER_CUDA_DLLS

    root = tmp_path / "听墨 项目"
    script = root / "scripts/build_backend.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(V3 / "scripts/build_backend.py", script)
    (root / "frontend/fonts").mkdir(parents=True)
    for name in ("SarasaUiSC-Regular.ttf", "LICENSE"):
        (root / "frontend/fonts" / name).touch()
    (root / "frontend/index.html").touch()
    (root / "backend").mkdir()
    (root / "backend/desktop_entry.py").touch()
    (root / "pyproject.toml").touch()
    mlx_package = root / "site-packages/mlx"
    (mlx_package / "lib").mkdir(parents=True)
    (mlx_package / "lib/mlx.metallib").write_bytes(b"MTLB fixture")
    mlx_spec = SimpleNamespace(origin=None, submodule_search_locations=[str(root / "namespace/mlx"), str(mlx_package)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: mlx_spec if name == "mlx" else object())
    cuda_wheels = root / "site-packages/nvidia"
    cuda_wheels.mkdir()
    for name in WHISPER_CUDA_DLLS:
        (cuda_wheels / name).write_bytes(b"NVIDIA fixture")
    monkeypatch.setattr(importlib.metadata, "distribution", lambda package: SimpleNamespace(
        files=[Path(name) for name in (
            WHISPER_CUDA_DLLS[:1] if package == "nvidia-cuda-runtime-cu12" else WHISPER_CUDA_DLLS[1:]
        )],
        locate_file=lambda file: cuda_wheels / file,
    ))

    def create_onedir(cmd, *, cwd, check):
        assert cwd == root and check
        dist = Path(cmd[cmd.index("--distpath") + 1]) / cmd[cmd.index("--name") + 1]
        internal = dist / "_internal"
        internal.mkdir(parents=True)
        for flag, value in zip(cmd, cmd[1:]):
            if flag == "--add-data":
                src, dest = value.rsplit(os.pathsep, 1)
                if Path(src).is_dir():
                    shutil.copytree(src, internal / dest)
                else:
                    shutil.copyfile(src, internal / dest / Path(src).name)
            elif flag == "--collect-all" and value == "mlx":
                (internal / "libmlx.dylib").touch()
            elif flag == "--collect-all" and value == "faster_whisper":
                asset = internal / "faster_whisper/assets/silero_vad_v6.onnx"
                asset.parent.mkdir(parents=True)
                asset.write_bytes(b"Silero VAD fixture")
            elif flag == "--collect-all" and value == "ctranslate2" and sys.platform == "win32":
                (internal / "ctranslate2").mkdir()
                (internal / "ctranslate2/cudnn64_9.dll").write_bytes(b"cuDNN fixture")
        (internal / "library").touch()
        exe_name = "tingmo-backend.exe" if sys.platform == "win32" else "tingmo-backend"
        (dist / exe_name).touch()

    build = Mock(side_effect=create_onedir)
    monkeypatch.setattr(subprocess, "run", build)
    return root, runpy.run_path(str(script))["main"], build


@pytest.mark.parametrize("target,machine,apple", [
    ("win32", "AMD64", False), ("darwin", "arm64", True), ("darwin", "x86_64", False),
])
def test_build_script_packages_onedir_for_the_host(packaging_project, monkeypatch, target, machine, apple):
    root, entry, build = packaging_project
    monkeypatch.setattr(sys, "platform", target)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(os, "pathsep", ";" if target == "win32" else ":")
    entry()
    cmd = build.call_args.args[0]
    assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
    assert "--onedir" in cmd and "--windowed" not in cmd
    assert cmd[-1] == str(root / "backend/desktop_entry.py")
    assert cmd[cmd.index("--paths") + 1] == str(root)

    def values(option):
        return {value for flag, value in zip(cmd, cmd[1:]) if flag == option}

    expected_data = {
        f"{root / 'frontend'}{os.pathsep}frontend", f"{root / 'pyproject.toml'}{os.pathsep}.",
    }
    if apple:
        expected_data.add(f"{root / 'site-packages/mlx/lib/mlx.metallib'}{os.pathsep}.")
    assert values("--add-data") == expected_data
    collects = values("--collect-all")
    assert set("cryptography uvicorn fastapi starlette faster_whisper ctranslate2 funasr qwen_asr "
               "transformers tokenizers librosa jieba zhconv nagisa yt_dlp yt_dlp_ejs torchaudio torch "
               "onnxruntime".split()) <= collects
    mlx = {"mlx", "mlx_whisper", "mlx_qwen3_asr"}
    assert collects & mlx == (mlx if apple else set())
    assert values("--exclude-module") & mlx == (set() if apple else mlx)
    exe_name = "tingmo-backend.exe" if target == "win32" else "tingmo-backend"
    published = root / "src-tauri/resources/backend-dist"
    assert (published / exe_name).is_file()
    assert (published / "_internal/library").is_file()
    assert (published / "_internal/faster_whisper/assets/silero_vad_v6.onnx").is_file()
    metallib = published / "_internal/mlx.metallib"
    assert metallib.is_file() == apple
    if apple:
        assert metallib.read_bytes() == b"MTLB fixture"
    if target == "win32":
        from backend.core.hardware_detector import WHISPER_CUDA_DIR, WHISPER_CUDA_DLLS

        for name in WHISPER_CUDA_DLLS:
            assert (published / "_internal" / WHISPER_CUDA_DIR / name).read_bytes() == b"NVIDIA fixture"


def test_build_rejects_missing_silero_vad_before_replacing_backend(packaging_project, monkeypatch):
    root, entry, build = packaging_project
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    previous = root / "src-tauri/resources/backend-dist/tingmo-backend"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous")
    create_onedir = build.side_effect

    def omit_vad_asset(cmd, **kwargs):
        create_onedir(cmd, **kwargs)
        dist = Path(cmd[cmd.index("--distpath") + 1]) / "tingmo-backend"
        (dist / "_internal/faster_whisper/assets/silero_vad_v6.onnx").unlink()

    build.side_effect = omit_vad_asset
    with pytest.raises(FileNotFoundError, match=r"silero_vad_v6\.onnx"):
        entry()
    assert previous.read_bytes() == b"previous"


@pytest.mark.parametrize("missing_from", ["安装环境", "成品根目录"])
def test_apple_build_rejects_missing_metallib_before_replacing_backend(packaging_project, monkeypatch, missing_from):
    root, entry, build = packaging_project
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    previous = root / "src-tauri/resources/backend-dist/tingmo-backend"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous")
    source = root / "site-packages/mlx/lib/mlx.metallib"
    if missing_from == "安装环境":
        source.unlink()
    else:
        create_onedir = build.side_effect

        def leave_only_nested_library(cmd, **kwargs):
            create_onedir(cmd, **kwargs)
            internal = Path(cmd[cmd.index("--distpath") + 1]) / "tingmo-backend/_internal"
            (internal / "mlx/lib").mkdir(parents=True)
            shutil.copyfile(source, internal / "mlx/lib/mlx.metallib")
            (internal / "mlx.metallib").unlink(missing_ok=True)

        build.side_effect = leave_only_nested_library
    with pytest.raises(FileNotFoundError, match=r"mlx\.metallib"):
        entry()
    assert previous.read_bytes() == b"previous"
    assert build.call_count == (0 if missing_from == "安装环境" else 1)


def test_windows_build_rejects_missing_cublas_before_replacing_backend(packaging_project, monkeypatch):
    root, entry, build = packaging_project
    monkeypatch.setattr(sys, "platform", "win32")
    previous = root / "src-tauri/resources/backend-dist/tingmo-backend.exe"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous")
    (root / "site-packages/nvidia/cublas64_12.dll").unlink()

    with pytest.raises(FileNotFoundError, match=r"cublas64_12\.dll"):
        entry()
    assert previous.read_bytes() == b"previous"
    build.assert_not_called()


@pytest.fixture
def smoke_script(monkeypatch):
    monkeypatch.syspath_prepend(str(V3 / "scripts"))
    import check_bundled_backend
    return check_bundled_backend


def test_bundled_license_runtime_is_offline_and_does_not_print_device(monkeypatch, capsys):
    from backend import desktop_entry, license_client, license_verify, main

    monkeypatch.setattr(main, "run", lambda argv: pytest.fail("验包检查不能启动普通服务"))
    monkeypatch.setattr(license_client, "activate_license", lambda *_: pytest.fail("不能联网激活"))
    monkeypatch.setattr(license_verify, "DEFAULT_PUBLIC_KEY_B64", EMBEDDED_PUBLIC_KEY_B64)
    monkeypatch.setattr(license_client, "get_device_hash", lambda: "ab" * 32)
    assert desktop_entry.main(["--check-license-runtime"]) == 0
    assert not capsys.readouterr().out
    monkeypatch.setattr(license_verify, "DEFAULT_PUBLIC_KEY_B64", "bad-key")
    assert desktop_entry.main(["--check-license-runtime"]) != 0
    monkeypatch.setattr(license_verify, "DEFAULT_PUBLIC_KEY_B64", EMBEDDED_PUBLIC_KEY_B64)
    monkeypatch.setattr(license_client, "get_device_hash", lambda: "  ")
    assert desktop_entry.main(["--check-license-runtime"]) != 0
    monkeypatch.setattr(license_client, "get_device_hash", Mock(side_effect=license_client.DeviceIdError))
    assert desktop_entry.main(["--check-license-runtime"]) != 0


def test_windows_smoke_has_an_isolated_username_for_pytorch(smoke_script, tmp_path, monkeypatch):
    host_env = {"SystemRoot": str(tmp_path / "Windows"), "USERNAME": "build-runner"}
    monkeypatch.setattr(smoke_script, "os", SimpleNamespace(name="nt", pathsep=";", environ=host_env))
    env = smoke_script.isolated_env(tmp_path / "resources", tmp_path, 18966)

    # Windows 没有 Unix 的 pwd 模块。PyTorch 在加载千问时用 getuser() 生成缓存路径。
    monkeypatch.setitem(sys.modules, "pwd", None)
    with patch.dict(os.environ, env, clear=True):
        username = getpass.getuser()
    assert username and username != host_env["USERNAME"]
    assert env["USERPROFILE"] == str(tmp_path)
    bundled_bin = str(tmp_path / "resources/bin")
    assert env["VSUB_BUNDLED_BIN_DIR"] == bundled_bin
    assert env["PATH"].split(";")[0] == bundled_bin


@pytest.mark.parametrize(
    "outcome",
    ["ok", "nonzero", "timeout", "bad_json", "unavailable", "zero_samples", "bool_samples", "wrong_codec"],
)
def test_factory_uses_packaged_tools_and_checks_sound_map(smoke_script, tmp_path, monkeypatch, capsys, outcome):
    resources = tmp_path / "安装资源"
    bins = resources / "bin"
    bins.mkdir(parents=True)
    suffix = ".exe" if os.name == "nt" else ""
    ffmpeg = bins / ("ffmpeg" + suffix)
    backend = resources / "backend-dist" / ("tingmo-backend" + suffix)
    backend.parent.mkdir()
    for tool in (ffmpeg, backend):
        tool.touch()

    calls = []
    launch_sessions = []
    sample_paths = []
    child = Mock(pid=43210, returncode=None)
    child.poll.side_effect = lambda: child.returncode
    normal_stderr = b"Usage: python -m backend.worker <config.json>"
    sound_map_stderr = b"old diagnostics\n" * 300 + "sound-map stage=onnx_done\n解码失败\n".encode("utf-8")

    def run(command, **kwargs):
        executable = Path(command[0])
        if command == [backend, "--check-license-runtime"]:
            calls.append("license")
            return subprocess.CompletedProcess(command, 0)
        if executable == backend:
            assert command == [backend, "--worker"]
            calls.append("no_args")
            return subprocess.CompletedProcess(command, 1, b"", normal_stderr)
        if os.name == "nt" and executable.name == "taskkill.exe":
            assert command[1:] == ["/PID", str(child.pid), "/T", "/F"]
            calls.append("taskkill")
            return subprocess.CompletedProcess(command, 0)
        assert executable == ffmpeg, f"验包脚本启动了意外的工具 {executable}"
        assert kwargs["env"]["PATH"].split(os.pathsep)[0] == str(bins)
        assert kwargs["stdin"] == subprocess.DEVNULL
        media = Path(command[-1])
        assert media.name == "人声 测试 (样本 1).m4a"
        assert command[1:-1] == [
            "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.4", "-ac", "2", "-c:a", "aac",
        ]
        media.write_bytes(b"sample-aac")
        sample_paths.append(media)
        calls.append("sample")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    def popen(command, **kwargs):
        launch_sessions.append(kwargs.get("start_new_session", False))
        if command[1] == "--host":
            server = Mock()
            server.poll.return_value = 0
            calls.append("server")
            return nullcontext(server)
        media = sample_paths[-1]
        cache = media.parent / "sound-map-cache"
        assert command == [backend, "--worker", "--check-sound-map", str(media), str(cache)]
        assert media.read_bytes() == b"sample-aac"
        assert kwargs["stdin"] == kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["env"]["VSUB_BUNDLED_BIN_DIR"] == str(bins)
        kwargs["stderr"].write(sound_map_stderr)
        calls.append("sound_map")

        def wait(timeout=None):
            if timeout != 60:
                assert outcome == "timeout"
                if timeout == 5:
                    raise subprocess.TimeoutExpired(command, timeout)
                assert timeout is None
                child.returncode = 72
                return child.returncode
            if outcome == "timeout":
                raise subprocess.TimeoutExpired(command, timeout)
            if outcome == "nonzero":
                child.returncode = 4
                return child.returncode
            cache.mkdir()
            record = {
                "map_status": "unavailable" if outcome == "unavailable" else "ok",
                "total_samples": {"zero_samples": 0, "bool_samples": True}.get(outcome, 6400),
                "map_input_identity": {
                    "track_identity": {"codec": "pcm_s16le" if outcome == "wrong_codec" else "aac"},
                },
            }
            payload = "{broken" if outcome == "bad_json" else json.dumps(record)
            (cache / "sound_map.json").write_text(payload, encoding="utf-8")
            child.returncode = 0
            return child.returncode

        child.wait.side_effect = wait
        return nullcontext(child)

    monkeypatch.setattr(sys, "argv", ["check_bundled_backend.py", str(resources)])
    monkeypatch.setattr(smoke_script.socket, "socket", lambda: nullcontext(Mock()))
    waited = 60.25 if outcome == "timeout" else 0.5
    monkeypatch.setattr(smoke_script, "time", SimpleNamespace(
        monotonic=Mock(side_effect=[100.0, 100.0 + waited]),
    ))
    for name in ("prepare_mlx_check", "check_windows_cuda_files", "check_uninstall_inventory",
                 "_create_private_data", "check_document_delivery", "check_server"):
        monkeypatch.setattr(smoke_script, name, Mock())
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    killpg = Mock()
    monkeypatch.setattr(smoke_script.os, "killpg", killpg, raising=False)

    expected_calls = ["license", "no_args", "sample", "sound_map"]
    if outcome == "ok":
        smoke_script.main()
        smoke_script.check_server.assert_called_once()
        assert "包内声音地图检查通过，共 6400 个采样。" in capsys.readouterr().out
        expected_calls.append("server")
    else:
        with pytest.raises(RuntimeError, match="包内声音地图") as error:
            smoke_script.main()
        smoke_script.check_server.assert_not_called()
        if outcome in {"timeout", "nonzero"}:
            summary, detail = str(error.value).split("\n", 1)
            assert f"实际等待 {waited:.2f} 秒" in summary
            assert f"stderr 原始总字节数 {len(sound_map_stderr)}" in summary
            assert detail == sound_map_stderr[-4096:].decode("utf-8", errors="replace").strip()
            if outcome == "timeout":
                assert "等待超过 60 秒超时" in summary and "清理退出码 72" in summary
                assert "进程退出码" not in summary
            else:
                assert "运行失败，进程退出码 4" in summary
                assert "清理退出码" not in summary
                child.poll.assert_called_once()
        else:
            assert "未返回有效的结果" in str(error.value)
    if outcome == "timeout":
        assert [call.kwargs for call in child.wait.call_args_list] == [{"timeout": 60}, {"timeout": 5}, {}]
        if os.name == "nt":
            expected_calls.append("taskkill")
        else:
            child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
    else:
        child.wait.assert_called_once_with(timeout=60)
        child.kill.assert_not_called()
    assert calls == expected_calls
    assert launch_sessions == [os.name != "nt"] * (2 if outcome == "ok" else 1)
    assert getattr(child, "_tingmo_owns_process_group", False) is not True
    killpg.assert_not_called()
    assert not sample_paths[0].exists()


def test_bundled_backend_stops_windows_process_tree(smoke_script, tmp_path, monkeypatch):
    monkeypatch.setattr(smoke_script, "os", SimpleNamespace(name="nt"))
    process = Mock(pid=43210)
    process.poll.return_value = None
    process.wait.return_value = 1
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(subprocess, "run", run)
    env = {"SystemRoot": str(tmp_path / "Windows")}

    assert smoke_script._stop_process_tree(process, env) == 1

    taskkill = Path(env["SystemRoot"]) / "System32" / "taskkill.exe"
    assert run.call_args.args[0] == [taskkill, "/PID", "43210", "/T", "/F"]
    process.wait.assert_called_once()
    process.terminate.assert_not_called()
    process.kill.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="Unix 进程组清理")
def test_bundled_backend_timeout_stops_worker_and_its_child_process_group(smoke_script):
    script = """
import subprocess
import sys
import time

# 子进程继承 stdout 管道的写端，只结束父进程时读端仍不会收到 EOF。
decoder = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
print(decoder.pid, flush=True)
time.sleep(60)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, start_new_session=True,
    ) as worker_process:
        worker_process._tingmo_owns_process_group = True
        group_stopped = False
        try:
            assert select.select([worker_process.stdout], [], [], 5)[0], "模拟 FFmpeg 未启动"
            child_pid = int(worker_process.stdout.readline())
            assert os.getpgid(child_pid) == worker_process.pid
            with pytest.raises(subprocess.TimeoutExpired):
                worker_process.wait(timeout=0.05)

            assert smoke_script._stop_process_tree(worker_process, os.environ) == -signal.SIGTERM
            assert select.select([worker_process.stdout], [], [], 1)[0], "FFmpeg 子进程仍占着管道"
            assert worker_process.stdout.read(1) == b""
            group_stopped = True
        finally:
            if not group_stopped:
                try:
                    os.killpg(worker_process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker_process.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="Unix 进程组清理")
@pytest.mark.parametrize("parent_state", ["exits-on-sigterm", "already-exited"])
def test_bundled_backend_cleans_child_process_group_after_parent_exit(smoke_script, parent_state):
    script = """
import signal
import subprocess
import sys
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit(7))
decoder = subprocess.Popen([sys.executable, '-c', '''
import os
import signal
import time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(os.getpid(), flush=True)
time.sleep(60)
'''])
if sys.argv[1] == 'already-exited':
    sys.exit(7)
time.sleep(60)
"""
    with smoke_script._start_isolated_popen(
        [sys.executable, "-c", script, parent_state],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
    ) as worker_process:
        group_pid = worker_process.pid
        group_stopped = False
        try:
            # 子进程忽略 SIGTERM 后才报出 PID，此时已持有 stdout 管道写端。
            assert select.select([worker_process.stdout], [], [], 5)[0], "模拟 FFmpeg 未启动"
            child_pid = int(worker_process.stdout.readline())
            assert os.getpgid(child_pid) == group_pid
            if parent_state == "already-exited":
                assert worker_process.wait(timeout=5) == 7
            else:
                assert worker_process.poll() is None

            assert smoke_script._stop_process_tree(worker_process, os.environ) == 7
            assert select.select([worker_process.stdout], [], [], 1)[0], "FFmpeg 子进程仍占着管道"
            assert worker_process.stdout.read(1) == b""
            group_stopped = True
        finally:
            if not group_stopped:
                try:
                    os.killpg(group_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker_process.wait(timeout=5)


@pytest.mark.parametrize("target,machine,device,force,required", [
    ("darwin", "arm64", True, False, True),
    ("darwin", "arm64", False, False, False),
    ("darwin", "arm64", False, True, True),
    ("darwin", "x86_64", False, False, False),
    ("win32", "AMD64", False, False, False),
])
def test_mlx_smoke_uses_host_device_and_explicit_requirement(
        smoke_script, tmp_path, monkeypatch, capsys, target, machine, device, force, required):
    monkeypatch.setattr(sys, "platform", target)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    apple = target == "darwin" and machine == "arm64"
    if apple:
        internal = tmp_path / "backend-dist/_internal"
        internal.mkdir(parents=True)
        for name in ("libmlx.dylib", "mlx.metallib"):
            (internal / name).touch()
    probe = Mock(return_value=device)
    monkeypatch.setattr(smoke_script, "host_has_metal_device", probe)
    argv = ["check_bundled_backend.py", str(tmp_path)]
    if force:
        argv.append("--require-mlx")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(smoke_script.socket, "socket", lambda: nullcontext(Mock()))
    worker = subprocess.CompletedProcess([], 1, b"", b"Usage: python -m backend.worker <config.json>")
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=[subprocess.CompletedProcess([], 0), worker]))
    server = Mock()
    server.poll.return_value = 0
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=nullcontext(server)))
    check = Mock()
    monkeypatch.setattr(smoke_script, "check_server", check)
    monkeypatch.setattr(smoke_script, "check_sound_map", Mock(), raising=False)
    monkeypatch.setattr(smoke_script, "check_document_delivery", Mock())
    smoke_script.main()
    check.assert_called_once_with(server, 18966, tmp_path.resolve(), require_mlx=required)
    assert probe.called == (apple and not force)
    if apple and not required:
        assert "MLX 运行待真机验收" in capsys.readouterr().out


def test_mlx_smoke_rejects_old_nested_only_layout_even_without_gpu(smoke_script, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    internal = tmp_path / "backend-dist/_internal"
    (internal / "mlx/lib").mkdir(parents=True)
    (internal / "libmlx.dylib").touch()
    (internal / "mlx/lib/mlx.metallib").touch()
    with pytest.raises(FileNotFoundError, match=r"mlx\.metallib"):
        smoke_script.prepare_mlx_check(tmp_path, force=False)


@pytest.mark.parametrize("backend,require_mlx,ok", [
    ("mlx", True, True), ("pytorch", True, False), (None, True, False), ("pytorch", False, True),
])
def test_smoke_checks_reported_qwen_backend_without_weights(
        smoke_script, monkeypatch, tmp_path, capsys, backend, require_mlx, ok):
    from backend.main import license_status

    font_path = Path("frontend/fonts/SarasaUiSC-Regular.ttf")
    font = (V3 / font_path).read_bytes()
    bundled_font = tmp_path / "backend-dist/_internal" / font_path
    bundled_font.parent.mkdir(parents=True)
    bundled_font.write_bytes(font)
    status = {k: {"installed_pkg": True, "model_ready": False}
              for k in ("whisper", "qwen_asr", "qwen_aligner", "sensevoice")}
    if backend is not None:
        status["qwen_asr"]["backend"] = backend
    ffmpeg = tmp_path / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    status.update(ffmpeg={"installed": True, "has_libass": True, "path": str(ffmpeg)}, ytdlp={"ready": True})
    responses = {
        "/api/health": b'{"ok":true}', "/api/env": json.dumps(status).encode(),
        "/api/license/status": json.dumps(license_status()).encode(),
        "/": "听墨".encode(), "/fonts/SarasaUiSC-Regular.ttf": font,
    }
    monkeypatch.setattr(smoke_script, "get", lambda port, path, timeout=120: responses[path])
    server = Mock()
    server.poll.return_value = None
    if ok:
        smoke_script.check_server(server, 18966, tmp_path, require_mlx=require_mlx)
        for field, value in (("license_gate_enabled", True), ("enforced", True),
                             ("activated", False), ("reason", "not_found")):
            responses["/api/license/status"] = json.dumps({**license_status(), field: value}).encode()
            with pytest.raises(RuntimeError, match="激活"):
                smoke_script.check_server(server, 18966, tmp_path, require_mlx=require_mlx)
    else:
        with pytest.raises(RuntimeError, match="MLX"):
            smoke_script.check_server(server, 18966, tmp_path, require_mlx=require_mlx)
    assert f"Qwen ASR 后端 {backend or '未报告'}" in capsys.readouterr().out


def test_backend_rebuild_preserves_sibling_tools_and_last_good_bundle(packaging_project, monkeypatch):
    root, entry, build = packaging_project
    published = root / "src-tauri/resources/backend-dist"
    exe_name = "tingmo-backend.exe" if sys.platform == "win32" else "tingmo-backend"
    entry()
    stale = published / "_internal/obsolete"
    stale.touch()
    tools_bin = published.parent / "bin"
    tools_bin.mkdir()
    (tools_bin / "ffprobe").touch()
    entry()
    assert not stale.exists() and (tools_bin / "ffprobe").is_file()

    rename = Path.rename

    def interrupt_publish(source, destination):
        if source.name == "tingmo-backend" and destination == published:
            raise KeyboardInterrupt
        return rename(source, destination)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Path, "rename", interrupt_publish)
        with pytest.raises(KeyboardInterrupt):
            entry()
    assert (published / exe_name).is_file() and (published / "_internal/library").is_file()
    build.side_effect = subprocess.CalledProcessError(1, "PyInstaller")
    with pytest.raises(subprocess.CalledProcessError):
        entry()
    assert (published / exe_name).is_file() and (published / "_internal/library").is_file()
