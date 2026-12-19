"""块 B 安装路径的离线回归，使用小型 wheel 和隔离数据目录。"""
import builtins
from contextlib import contextmanager
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from backend import desktop_entry, main, model_manager, model_registry, prepare_manager, runtime_paths
from backend.global_logs import start_global_logging, stop_global_logging


@pytest.fixture
def cuda_files(tmp_path, monkeypatch):
    root = tmp_path / "cuda-runtime"
    tag = model_registry.CUDA_TAG
    wheel = root / ".downloads" / tag / "wheels" / model_registry.CUDA_WHEEL
    wheel.parent.mkdir(parents=True)
    with ZipFile(wheel, "w") as archive:
        archive.writestr("torch/__init__.py", "")
        archive.writestr("torch/lib/sample.dll", b"x" * (5 * 1024 ** 2))
    monkeypatch.setattr(model_registry, "cuda_runtime_roots", lambda: (root,))
    monkeypatch.setattr(desktop_entry, "cuda_runtime_roots", lambda: (root,))
    monkeypatch.setattr(model_registry, "CUDA_WHEEL_SHA256", hashlib.sha256(wheel.read_bytes()).hexdigest())
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", lambda _: None)
    monkeypatch.setattr(prepare_manager, "_download_cuda_manifest", lambda *args: None)
    return root, root / tag, wheel


def _install(state=None, stop=None):
    if state is None:
        state = {}
    prepare_manager._download_cuda_runtime(model_registry.CUDA_KEY, state, stop or Event())
    return state


def test_cuda_first_install_extracts_in_final_directory_without_rename(cuda_files, monkeypatch):
    _, target, _ = cuda_files

    def blocked_rename(*_args):
        raise PermissionError("安全软件暂时拒绝目录改名")

    monkeypatch.setattr(Path, "rename", blocked_rename)
    state = _install()
    assert state.get("error") is None
    assert json.loads((target / "manifest.json").read_text())["ready"] is True


def test_cuda_extract_reports_bytes_before_the_last_file_is_done(cuda_files, monkeypatch, tmp_path):
    _, target, _ = cuda_files
    samples = []

    class ObservedState(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if key == "progress" and self.get("cuda_phase") == "extract":
                samples.append(value)

        def update(self, **values):
            for key, value in values.items():
                self[key] = value

    state = ObservedState()

    def probe(folder):
        assert folder == target
        assert state["cuda_phase"] == "probe"
        assert "首次检查可能需要约 30～60 秒" in state["speed_text"]
        assert state["cuda_reused_wheel"] is True

    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", probe)
    logs = tmp_path / "logs"
    start_global_logging(logs)
    try:
        _install(state)
    finally:
        stop_global_logging()
    assert state.get("error") is None
    assert 0 < max(value for value in samples if value < 100) < 100
    assert samples == sorted(samples) and samples[-1] == 100
    log = next(logs.glob("*_debug.log")).read_text(encoding="utf-8")
    for label in ("本地指纹检查", "解压", "试跑", "总耗时"):
        assert label in log


def test_cuda_bad_cached_wheel_is_removed_before_fetch_and_times_network_steps(
    cuda_files, monkeypatch, caplog,
):
    _, target, wheel = cuda_files
    good = wheel.read_bytes()
    wheel.write_bytes(b"bad wheel")
    calls = []

    def manifest(*_args):
        assert not wheel.exists()
        calls.append("manifest")

    def download(*_args, **_kwargs):
        calls.append("wheel")
        wheel.write_bytes(good)

    monkeypatch.setattr(prepare_manager, "_download_cuda_manifest", manifest)
    monkeypatch.setattr(prepare_manager, "_snapshot_download", download)
    with caplog.at_level("DEBUG", logger="prepare_manager"):
        state = _install()
    assert calls == ["manifest", "wheel"]
    assert target.is_dir() and state.get("error") is None
    assert "清单耗时" in caplog.text and "下载安装包耗时" in caplog.text


def test_cuda_prepare_status_tells_the_frontend_install_phase(monkeypatch):
    key = model_registry.CUDA_KEY
    monkeypatch.setattr(prepare_manager, "_prepare", {
        **prepare_manager._prepare, "running": True, "cuda_only": True,
        "queue": [key], "current": key, "index": 0,
        "states": {key: {"state": {"downloading": True, "progress": 37,
                                   "cuda_phase": "extract", "cuda_reused_wheel": True}}},
    })
    monkeypatch.setattr(model_registry, "cuda_component_status",
                        lambda: {"available": True, "ready": False, "status": "not_installed"})
    monkeypatch.setattr(prepare_manager, "_model_runtime_status",
                        lambda *args: {"size_bytes": 1, "progress": 100})
    prepare = main.model_status()["prepare"]
    assert prepare["percent"] == 37
    assert prepare["cuda_phase"] == "extract"
    assert prepare["cuda_reused_wheel"] is True


def test_cuda_survives_failed_probe_and_reuses_the_readonly_partial_install(
    cuda_files, monkeypatch,
):
    _, target, wheel = cuda_files
    tag = target.name

    def timeout(path):
        raise subprocess.TimeoutExpired([str(path)], 60)

    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", timeout)
    failed = _install()
    assert "检查显卡用时过长" in failed["error"]
    assert "NVIDIA 驱动" not in failed["error"]
    assert wheel.is_file()
    assert json.loads((target / "manifest.json").read_text())["ready"] is False
    assert desktop_entry.find_cuda_extension(tag) is None

    dll = target / "site-packages/torch/lib/sample.dll"
    dll.chmod(stat.S_IREAD)
    real_unlink = Path.unlink
    attempts = []

    def remove(path, *args, **kwargs):
        if path == dll:
            attempts.append(path)
            assert dll.stat().st_mode & stat.S_IWRITE
            if len(attempts) == 1:
                exc = PermissionError(errno.EACCES, "暂时被锁住", str(dll))
                exc.winerror = 32
                raise exc
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", remove)
    monkeypatch.setattr(desktop_entry, "probe_cuda_runtime", lambda path: None)
    assert _install().get("error") is None
    assert len(attempts) == 2 and desktop_entry.find_cuda_extension(tag) is not None


@pytest.mark.parametrize("kind", ["personal", "linked", "busy"])
def test_cuda_does_not_replace_unknown_linked_or_busy_directories(cuda_files, monkeypatch, tmp_path, kind):
    _, target, _ = cuda_files
    target.mkdir()
    (target / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "compat_tag": target.name, "ready": False,
    }))
    if kind == "busy":
        keep = target / "site-packages/torch/lib/sample.dll"
        keep.parent.mkdir(parents=True)

        def occupied(_entries):
            exc = PermissionError(errno.EACCES, "持续被锁住", str(keep))
            exc.winerror = 33
            raise exc

        sleeps = []
        monkeypatch.setattr(prepare_manager, "_check_cuda_pack_handles", occupied)
        monkeypatch.setattr(prepare_manager.time, "sleep", sleeps.append)
        expected = "显卡组件正在使用，请重启听墨后重试"
    elif kind == "linked":
        keep = tmp_path / "成品" / "保留.mp4"
        keep.parent.mkdir()
        (target / "site-packages").symlink_to(keep.parent, target_is_directory=True)
        expected = "显卡组件安装位置"
    else:
        keep = target / "保留.mp4"
        expected = "安装位置已有其他文件"
    keep.write_bytes(b"keep")
    state = _install()
    assert expected in state["error"]
    assert keep.read_bytes() == b"keep"
    assert (target / "manifest.json").is_file()
    if kind == "busy":
        assert sleeps == [0.05, 0.15, 0.35]


@pytest.mark.parametrize("kind", ["outside_root", "invalid_tag", "mismatched_name"])
def test_cuda_removal_requires_an_owned_root_and_matching_tag(cuda_files, tmp_path, kind):
    root, _, _ = cuda_files
    tag = "other" if kind == "invalid_tag" else "py312-torch2.11-cu126"
    parent = tmp_path / "other-data" / "cuda-runtime" if kind == "outside_root" else root
    name = "py312-torch2.10-cu126" if kind == "mismatched_name" else tag
    folder = parent / name
    folder.mkdir(parents=True)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "ready": True, "compat_tag": tag}))

    with pytest.raises(prepare_manager._CudaInstallError, match="显卡组件安装位置"):
        prepare_manager._remove_cuda_pack(folder, tag)

    assert manifest.is_file()


def test_cuda_cleanup_only_removes_managed_old_and_staged_packs(cuda_files, tmp_path):
    root, target, _ = cuda_files
    tag = target.name
    legacy_stage = root / (".installing-" + tag)
    old = root / "py312-torch2.10-cu126"
    unknown = root / "py312-torch2.9-cu126"
    original = tmp_path / "成品" / "保留.mp4"
    original.parent.mkdir()
    original.write_bytes(b"keep")
    for folder in (legacy_stage, old, unknown):
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({
            "schema_version": 1, "compat_tag": folder.name.removeprefix(".installing-"), "ready": False,
        }))
    (unknown / "extra.mp4").write_bytes(b"keep")
    prepare_manager._clean_old_cuda_packs(tag)
    assert not legacy_stage.exists() and not old.exists()
    assert (unknown / "extra.mp4").read_bytes() == original.read_bytes() == b"keep"


@pytest.mark.parametrize("manifest_status", ["missing", "wrong_tag", "owned"])
def test_cuda_startup_cleans_windows_metadata_only_for_owned_packs(cuda_files, manifest_status):
    root, target, _ = cuda_files
    old = root / "py312-torch2.11-cu126"
    metadata = old / "site-packages/torch/lib/desktop.ini"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"Windows metadata")
    if manifest_status == "wrong_tag":
        (old / "manifest.json").write_text(json.dumps({
            "schema_version": 1, "ready": True, "compat_tag": target.name,
        }))
    elif manifest_status == "owned":
        _write_old_cuda_pack(old)

    prepare_manager._clean_old_cuda_packs(target.name)

    if manifest_status == "owned":
        assert not old.exists()
    else:
        assert metadata.read_bytes() == b"Windows metadata"


def _write_old_cuda_pack(folder):
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "ready": True, "compat_tag": folder.name,
    }))
    dll = folder / "site-packages/torch/lib/legacy.dll"
    dll.parent.mkdir(parents=True, exist_ok=True)
    dll.write_bytes(b"old CUDA DLL")
    return dll


def test_cuda_retry_clears_windows_metadata_and_reuses_cached_wheel(cuda_files, monkeypatch):
    _, target, wheel = cuda_files
    with monkeypatch.context() as first_run:
        def no_probe(_):
            raise RuntimeError("受控试跑失败")

        first_run.setattr(desktop_entry, "probe_cuda_runtime", no_probe)
        assert _install().get("error")
    assert wheel.is_file()
    library_dir = target / "site-packages/torch/lib"
    metadata = [library_dir / "desktop.ini", library_dir / "Thumbs.db"]
    for file in metadata:
        file.write_bytes(b"Windows metadata")

    state = _install()

    assert state.get("error") is None
    assert state["cuda_reused_wheel"] is True
    assert not wheel.exists()
    assert all(not file.exists() for file in metadata)
    assert json.loads((target / "manifest.json").read_text()) == {
        "schema_version": 1, "ready": True, "compat_tag": target.name,
    }


def test_cuda_cleanup_does_not_traverse_a_windows_directory_junction(cuda_files, monkeypatch):
    root, _, _ = cuda_files
    old = root / "py312-torch2.11-cu126"
    old.mkdir()
    dll = _write_old_cuda_pack(old)
    junction = dll.parent / "junction"
    junction.mkdir()
    personal = junction / "保留.mp4"
    personal.write_bytes(b"keep")
    native_scandir = os.scandir

    def junction_stat(*, follow_symlinks):
        assert follow_symlinks is False
        return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)

    @contextmanager
    def scandir(path):
        assert path != junction, "Windows 目录联接内的文件不应被扫描"
        with native_scandir(path) as entries:
            yield (
                SimpleNamespace(name=entry.name, path=entry.path, stat=junction_stat)
                if path == junction.parent and entry.name == junction.name else entry
                for entry in entries
            )

    monkeypatch.setattr(os, "scandir", scandir)

    with pytest.raises(prepare_manager._CudaInstallError, match="安装位置已有其他文件"):
        prepare_manager._remove_cuda_pack(old, old.name)

    assert personal.read_bytes() == b"keep"
    assert dll.is_file() and (old / "manifest.json").is_file()


@pytest.mark.parametrize("error_code", [32, 33, 5])
def test_s3_cuda_probe_classifies_windows_sharing_and_access_denied(cuda_files, monkeypatch, error_code):
    root, _, _ = cuda_files
    old = root / "py312-torch2.11-cu126"
    old.mkdir()
    dll = _write_old_cuda_pack(old)
    calls, sleeps, checked = [], [], []

    def open_file(path, *_):
        calls.append(Path(path))
        if len(calls) <= (1 if error_code == 5 else 3):
            return ctypes.c_void_p(-1).value
        return 10

    def close(_):
        pass

    def writable(path):
        checked.append(path)
        if path == dll.parent:
            raise PermissionError(errno.EACCES, "受控子目录权限拒绝")

    monkeypatch.setattr(prepare_manager.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: SimpleNamespace(
        CreateFileW=open_file, CloseHandle=close), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: error_code, raising=False)
    monkeypatch.setattr(prepare_manager.time, "sleep", sleeps.append)
    monkeypatch.setattr(runtime_paths, "check_writable_directory", writable)
    error = None
    try:
        prepare_manager._remove_cuda_pack(old, old.name)
    except (OSError, ValueError) as exc:
        error = prepare_manager._cuda_install_error_message(exc)

    if error_code == 5:
        assert not sleeps and calls == [dll]
        assert checked == [dll.parent]
        assert "没有写入权限" in error
        assert dll.is_file()
    else:
        assert error is None and calls == [dll] * 4
        assert sleeps == [0.05, 0.15, 0.35]
        assert not old.exists()


def test_s3_cuda_cleanup_probes_from_the_already_checked_file_list(cuda_files, monkeypatch):
    root, _, _ = cuda_files
    old = root / "py312-torch2.11-cu126"
    old.mkdir()
    dll = _write_old_cuda_pack(old)
    pyd = dll.with_name("sample.pyd")
    pyd.write_bytes(b"Python extension")
    dll.with_name("desktop.ini").write_bytes(b"Windows metadata")
    seen, repeated = [], []
    native_glob = Path.rglob

    def find_again(path, *args, **kwargs):
        if path == old / "site-packages":
            repeated.append(path)
        return native_glob(path, *args, **kwargs)

    def open_file(path, *_):
        seen.append(Path(path))
        return 10

    def close(_):
        pass

    monkeypatch.setattr(Path, "rglob", find_again)
    monkeypatch.setattr(prepare_manager.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_k: SimpleNamespace(
        CreateFileW=open_file, CloseHandle=close), raising=False)

    prepare_manager._remove_cuda_pack(old, old.name)

    assert not repeated and sorted(seen) == sorted([dll, pyd])
    assert not old.exists()


def test_s3_cuda_write_diagnosis_checks_the_failed_child_directory(cuda_files, monkeypatch):
    _, target, _ = cuda_files
    blocked = target / "site-packages"
    visited = []

    def extract(_wheel, path, *_args):
        error = PermissionError(errno.EACCES, "受控写入权限拒绝", str(path / "file"))
        error.winerror = 5
        raise error

    def writable(path):
        visited.append(path)
        if path == blocked:
            raise PermissionError(errno.EACCES, "受控目录权限拒绝")

    monkeypatch.setattr(prepare_manager, "_extract_cuda_wheel", extract)
    monkeypatch.setattr(runtime_paths, "check_writable_directory", writable)

    assert "没有写入权限" in _install()["error"]
    assert visited == [blocked]


def test_s3_cuda_startup_diagnoses_permissions_at_the_old_pack(cuda_files, tmp_path, monkeypatch, caplog):
    root, target, _ = cuda_files
    old_root = tmp_path / "previous" / "cuda-runtime"
    old = old_root / "py312-torch2.11-cu126"
    old.mkdir(parents=True)
    dll = _write_old_cuda_pack(old)
    visited = []

    def unreadable(_entries):
        error = PermissionError(errno.EACCES, "受控旧包目录权限拒绝", str(dll))
        error.winerror = 5
        raise error

    def unwritable(path):
        visited.append(path)
        raise PermissionError(errno.EACCES, "受控旧包目录写入权限拒绝")

    monkeypatch.setattr(model_registry, "cuda_runtime_roots", lambda: (root, old_root))
    monkeypatch.setattr(prepare_manager, "_check_cuda_pack_handles", unreadable)
    monkeypatch.setattr(runtime_paths, "check_writable_directory", unwritable)

    prepare_manager._clean_old_cuda_packs(target.name)

    assert visited == [dll.parent]
    assert dll.is_file() and "没有写入权限" in caplog.text


def test_s3_cuda_winerror_five_on_file_in_writable_directory(cuda_files, monkeypatch):
    _, target, _ = cuda_files
    visited = []

    def blocked_file(_wheel, packages, *_args):
        error = PermissionError(errno.EACCES, "受控单文件拦截", str(packages / "sample.dll"))
        error.winerror = 5
        raise error

    monkeypatch.setattr(prepare_manager, "_extract_cuda_wheel", blocked_file)
    monkeypatch.setattr(runtime_paths, "check_writable_directory", visited.append)

    message = _install()["error"]

    assert visited == [target / "site-packages"]
    assert "显卡组件被系统或安全软件临时占用" in message
    assert "没有写入权限" not in message and "可更换保存位置" not in message


@pytest.mark.parametrize("failure,root_writable,expected", [
    (PermissionError(errno.EACCES, "denied"), True, "安全软件临时占用"),
    (PermissionError(errno.EACCES, "denied"), False, "当前保存位置没有写入权限"),
    (OSError(errno.ENOSPC, "disk full"), True, "磁盘空间不足"),
])
def test_cuda_diagnoses_the_actual_write_failure(cuda_files, monkeypatch, failure, root_writable, expected):
    root, _, _ = cuda_files
    checked = []

    def extract(*args, **kwargs):
        raise failure

    def writable(path):
        checked.append(path)
        if not root_writable:
            raise PermissionError("root denied")

    monkeypatch.setattr(prepare_manager, "_extract_cuda_wheel", extract)
    monkeypatch.setattr(runtime_paths, "check_writable_directory", writable)
    assert expected in _install()["error"]
    if isinstance(failure, PermissionError):
        assert checked == [root]


def test_cuda_atomic_publish_failure_keeps_the_unready_manifest(cuda_files, monkeypatch):
    _, target, _ = cuda_files
    real_replace = os.replace

    def replace(src, dst):
        if Path(dst) == target / "manifest.json" and Path(dst).exists():
            raise PermissionError(errno.EACCES, "安全软件暂时拒绝顶替安装记录")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    assert "安全软件临时占用" in _install()["error"]
    assert json.loads((target / "manifest.json").read_text())["ready"] is False


def test_cuda_is_not_part_of_the_required_queue(monkeypatch):
    key = model_registry.CUDA_KEY
    monkeypatch.setattr(prepare_manager, "_prepare", {"running": False})
    monkeypatch.setattr(prepare_manager, "_repair_state", {})
    monkeypatch.setattr(prepare_manager, "_start_thread", lambda *_args: None)
    monkeypatch.setattr(prepare_manager, "assess_environment",
                        lambda _model: {"missing": ["qwen_fa"], "ready": [], "unfixable": []})
    monkeypatch.setattr(model_registry, "cuda_component_status",
                        lambda: {"available": True, "ready": False, "action": "upgrade"})
    assert prepare_manager.start_prepare()["queued"] == ["qwen_fa"]
    prepare_manager._prepare["running"] = False
    assert prepare_manager.start_prepare(cuda_only=True)["queued"] == [key]


def test_optional_cuda_directory_does_not_block_the_required_prepare(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(model_registry, "windows_nvidia_available", lambda: True)
    real_check = runtime_paths.check_writable_directory

    def check(path):
        if path.name == "cuda-runtime":
            raise PermissionError("只有显卡目录不可写")
        real_check(path)

    monkeypatch.setattr(runtime_paths, "check_writable_directory", check)
    monkeypatch.setattr(prepare_manager, "start_prepare",
                        lambda **kwargs: {"cuda_only": kwargs["cuda_only"]})
    assert main.api_prepare() == {"cuda_only": False}


@pytest.mark.parametrize("entry", ["manifest", "registry", "whisper"])
@pytest.mark.parametrize("existing", [None, "true"])
def test_modelscope_acceleration_is_set_before_the_first_download_import(
    tmp_path, monkeypatch, entry, existing,
):
    monkeypatch.delenv("INTRA_CLOUD_ACCELERATION", raising=False)
    if existing is not None:
        monkeypatch.setenv("INTRA_CLOUD_ACCELERATION", existing)
    seen = []
    real_import = builtins.__import__

    def record_import(name, *args, **kwargs):
        if name.startswith("modelscope."):
            seen.append(os.environ.get("INTRA_CLOUD_ACCELERATION"))
            raise ImportError("下载 SDK 已隔离")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", record_import)
    if entry == "manifest":
        with pytest.raises(ImportError):
            prepare_manager._download_cuda_manifest(tmp_path / "manifest.json", model_registry.CUDA_TAG, Event())
    elif entry == "registry":
        with pytest.raises(ImportError):
            prepare_manager._snapshot_download("unused", tmp_path)
    else:
        monkeypatch.setattr(model_manager, "MODEL_ROOT", tmp_path)
        model_manager._download_model("large-v2", {})
    assert seen == ["false"]


@pytest.mark.parametrize("entry", ["cuda_runtime", "qwen_asr", "whisper"])
def test_modelscope_acceleration_is_set_before_starting_the_download_process(monkeypatch, entry):
    monkeypatch.setenv("INTRA_CLOUD_ACCELERATION", "true")
    started = []
    manager = SimpleNamespace(dict=dict)
    process = SimpleNamespace(
        start=lambda: started.append(os.environ.get("INTRA_CLOUD_ACCELERATION")),
        is_alive=lambda: False, join=lambda: None, exitcode=0,
    )
    monkeypatch.setattr(model_manager, "_get_manager", lambda: manager)
    monkeypatch.setattr(model_manager, "_find_ready_model_dir", lambda _model: None)
    monkeypatch.setattr(model_manager, "_has_enough_disk_space", lambda *_args: True)
    monkeypatch.setattr(model_manager, "_downloads", {})
    monkeypatch.setattr(model_registry, "cuda_installation_verified", False)
    monkeypatch.setattr(prepare_manager, "_prepare", {
        "stop": False, "states": {}, "whisper_model_id": "large-v2",
    })
    monkeypatch.setattr(prepare_manager.multiprocessing, "Process", lambda **_kwargs: process)
    prepare_manager._download_one(entry)
    assert started == ["false"]
