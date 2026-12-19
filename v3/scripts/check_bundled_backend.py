"""从独立的临时用户目录检查已打包的命令行入口、HTTP 服务和随包资源。"""

import argparse
import hashlib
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
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import runtime_paths
from backend.core.hardware_detector import WHISPER_CUDA_DIR, WHISPER_CUDA_DLLS
from backend.core.safe_archive import write_json_archive
from backend.core.sound_map import canonical_json_bytes
from backend.core.whisper_runner import LanguageSample, choose_whisper_backend, resolve_language_decision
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
        if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 2:
            raise ValueError("清单版本无效")
        # 仅创建了空 App。没有同级 Data 时，读取清单不能创建资料或授权清理。
        root = install.parent / "Data"
        if (root.exists() or data["data_root"] != str(root) or data["ready"] is not False
                or data["snapshot"] != "" or data["cleanup_targets"] != []):
            raise ValueError("没有安装资料时必须保持只读")
        unresolved = data["unresolved"]
        if (not isinstance(unresolved, list) or len(unresolved) != 1
                or unresolved[0]["path"] != str(root)
                or not isinstance(unresolved[0]["reason"], str) or not unresolved[0]["reason"].strip()):
            raise ValueError("缺少对资料目录的说明")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("包内后端未输出有效的卸载清单") from exc
    print("包内后端卸载清单入口及当前用户上下文检查通过。", flush=True)


def _create_private_data(home, env):
    """仅在本轮验包的新目录中，按安装器 private_folders 的规则创建 Data。"""
    install = home / "听墨 测试安装" / "App"
    if Path(env["HOME"]) != home or Path(env["VSUB_INSTALL_DIR"]) != install:
        raise RuntimeError("验包目录不匹配")
    runtime_paths.direct_path_stat(install)
    data = install.parent / "Data"
    try:
        data.lstat()
    except FileNotFoundError:
        pass
    else:
        raise RuntimeError("验包前已存在资料目录")
    _create_windows_private_test_directory(data)
    runtime_paths.direct_path_stat(data)
    if not data.is_dir() or not runtime_paths.windows_path_is_private(data):
        raise RuntimeError("无法确认验包资料目录仅供当前账户使用")


def _create_windows_private_test_directory(data):
    """用安装器的安全描述符原子创建新测试目录，不启动外部 PowerShell。"""
    import ctypes
    from ctypes import wintypes

    security, kernel = runtime_paths._windows_security_api()
    pointer = ctypes.c_void_p

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("descriptor", pointer),
                    ("inherit_handle", wintypes.BOOL)]

    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(pointer),
                        ctypes.POINTER(wintypes.DWORD)]
    convert.restype = wintypes.BOOL
    create = kernel.CreateDirectoryW
    create.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
    create.restype = wintypes.BOOL

    account = runtime_paths._windows_account_sid()
    sddl = f"O:{account}D:P(A;OICI;FA;;;{account})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"
    descriptor = pointer()
    if not convert(sddl, 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)
        if not create(str(data), ctypes.byref(attributes)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.LocalFree(descriptor)


def _use_current_user_as_windows_smoke_owner():
    """让隔离验包模拟按用户安装：只调整本测试进程及其子进程的新建对象归属。"""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    security, kernel = runtime_paths._windows_security_api()
    pointer = ctypes.c_void_p
    security.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(pointer)]
    security.ConvertStringSidToSidW.restype = wintypes.BOOL
    security.SetTokenInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, pointer, wintypes.DWORD,
    ]
    security.SetTokenInformation.restype = wintypes.BOOL

    token, sid = pointer(), pointer()
    token_adjust_default = 0x0080
    token_owner = 4
    if not security.OpenProcessToken(kernel.GetCurrentProcess(), token_adjust_default, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not security.ConvertStringSidToSidW(runtime_paths._windows_account_sid(), ctypes.byref(sid)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            # TOKEN_OWNER 只有一个 SID 指针。不给进程添加任何权限，也不修改现有 ACL。
            if not security.SetTokenInformation(token, token_owner, ctypes.byref(sid), ctypes.sizeof(sid)):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.LocalFree(sid)
    finally:
        kernel.CloseHandle(token)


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
    return media


_DOCUMENT_TEXT = "听墨保存检查。"


def _synthetic_transcript(cache_key):
    """验包机没有模型。只预置一份识别记录，定稿、成品和完成记录均由包内程序生成。"""
    engine = choose_whisper_backend()
    decision = resolve_language_decision(
        [LanguageSample(0., "zh", {"zh": 1.})], expected_count=1, backend=engine)
    word = {"text": _DOCUMENT_TEXT, "start": 0., "end": .4}
    segments = [dict(word, id=0, words=[word], uncertain=False, sensevoice_tag=None, whisper_text=None)]
    source = dict(routed_primary="qwen", actual_primary="qwen", word_source="qwen_word_timestamps",
                  source_text=_DOCUMENT_TEXT, source_words=[word])
    # 独立 Python 环境不能导入整套 worker 依赖。离线测试会用真实读取器验证这份夹具。
    request = dict(audio_identity=cache_key, model="large-v2", transcription_tier="standard",
                   skip_vad=True, vad_threshold=0., backend=engine,
                   sampling_strategy_version=1, contract_version=3)
    receipt = dict(
        **source, source_fingerprint=hashlib.sha256(canonical_json_bytes(source)).hexdigest(),
        segments_fingerprint=hashlib.sha256(canonical_json_bytes(segments)).hexdigest(),
        reference_text="", reference_usable=False, language_decision=decision.as_payload(),
        engine_received_language={"qwen": "zh"}, engines_in_text_chain=["qwen"],
        artifact_language_check="ok", observation_evidence={},
        transcription_request_fingerprint=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
    )
    return dict(version=2, segments=segments, receipt=receipt)


def _run_document_worker(backend, env, job, meta, config):
    config_path = job / "config.json"
    install = Path(env["VSUB_INSTALL_DIR"])
    data = install.parent / "Data"
    if (install.name != "App" or not install.parent.is_relative_to(Path(env["HOME"]))
            or job.parent != data / "jobs"):
        raise RuntimeError("文稿任务不在验包资料目录中")
    runtime_paths.direct_path_stat(job)
    # 验包直接启动 worker，宿主只在模拟父进程写任务时指向本轮安装位置。
    previous = os.environ.get("VSUB_INSTALL_DIR")
    try:
        os.environ["VSUB_INSTALL_DIR"] = str(install)
        installed = runtime_paths.installed_data_dir()
        if (os.name == "nt" or installed is not None) and installed != data:
            raise RuntimeError("验包资料目录与安装位置不符")
        for path, payload in ((config_path, config), (job / "meta.json", meta)):
            if not write_json_archive(path, payload, chmod=0o600, raise_oserror=True):
                raise RuntimeError(f"无法保存验包任务文件 {path.name}")
            # 归属登记失败时写档仍可能成功，启动前须按正式覆盖规则复验。
            runtime_paths.check_private_file(path, writing=True)
    finally:
        if previous is None:
            os.environ.pop("VSUB_INSTALL_DIR", None)
        else:
            os.environ["VSUB_INSTALL_DIR"] = previous
    child_env = dict(env, VIDEO_SUBBER_RUN_ID=meta["run_id"], VIDEO_SUBBER_RUN_KIND=meta["run_kind"],
                     PYTHONIOENCODING="utf-8")
    with _start_isolated_popen(
        [backend, "--worker", str(config_path)], cwd=job, env=child_env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, **subprocess_no_window_kwargs(),
    ) as child:
        try:
            stdout, stderr = child.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            _stop_process_tree(child, child_env)
            raise RuntimeError("包内文稿检查超时") from None
    events = [json.loads(line) for line in stdout.splitlines() if line.lstrip().startswith(b"{")]
    terminal = [e for e in events if e.get("type") in {"done", "error", "partial"}]
    if child.returncode or len(terminal) != 1 or terminal[0] is not events[-1]:
        # 只使用此轮隔离验包的合成输入，记录去除密钥后的末尾诊断。
        from backend.key_manager import scrub_logs
        detail = scrub_logs(stderr.decode("utf-8", errors="replace").strip())[-3500:]
        raise RuntimeError(f"包内文稿检查未正常结束，退出码 {child.returncode}，"
                           f"错误输出共 {len(stderr)} 字节；{_document_event_summary(events)}"
                           f"\n{detail}")
    if any(e.get("percent") == 100
           or (e.get("stage") == "copy" and e.get("detail") == "100%") for e in events):
        raise RuntimeError("包内程序在任务确认完成前报告了 100%")
    if any(e.get("type") in {"transcription_progress", "token_usage"} for e in events):
        raise RuntimeError("包内文稿检查意外启动了识别或翻译")
    if meta["run_kind"] == "save" and any(
            e.get("stage") in {"extract", "transcribe", "translate"} for e in events):
        raise RuntimeError("包内续存重复处理了原素材")
    return terminal[0]


def _document_event_summary(events):
    from backend.key_manager import scrub_logs

    fields = ("type", "stage", "failure_kind", "message")
    recent = [{key: item[key] for key in fields if key in item} for item in events[-3:]]
    return scrub_logs(json.dumps(recent, ensure_ascii=False))[-1200:]


def _check_document_records(home, job, meta, result, target, draft):
    if (result.get("type") != "done" or result.get("delivery_status") != "delivered"
            or result.get("export_id") != draft.parent.name
            or result.get("output_ready") is not True or result.get("actual_output_mode") != "txt"):
        raise RuntimeError(f"包内文稿交付未成功，{result.get('failure_kind')}")
    if target.read_bytes() != draft.read_bytes() or list(target.parent.glob("*.part")):
        raise RuntimeError("包内文稿交付内容不符或临时文件未清理")
    info = target.lstat()
    receipt = json.loads((job / "delivered-output.json").read_text(encoding="utf-8"))
    expected = dict(path=str(target), device=info.st_dev, file_id=info.st_ino, size=info.st_size,
                    mtime_ns=info.st_mtime_ns, sha256=hashlib.sha256(draft.read_bytes()).hexdigest())
    item = receipt["files"]["txt"]
    fields = {
        "job_id": (receipt.get("job_id"), job.name),
        "run_id": (receipt.get("run_id"), meta["run_id"]),
        "output_mode": (receipt.get("output_mode"), "txt"),
        "folder": (Path(receipt["folder"]), target.parent),
        **{key: (item.get(key), value) for key, value in expected.items()},
    }
    differences = [f"{key}: 实际 {actual!s}, 期望 {want!s}"
                   for key, (actual, want) in fields.items() if actual != want]
    if item.get("created") is not True:
        differences.append(f"created: 实际 {item.get('created')!r}, 期望 True")
    if runtime_paths.is_link_or_reparse_point(info) or info.st_nlink != 1:
        differences.append("交付文件包含链接或不是独占文件")
    if differences:
        raise RuntimeError(f"包内文稿逐文件凭据与真实落地文件不符（{meta['run_kind']}）："
                           + "\n" + "\n".join(differences))
    cache = job / "cache" / meta["file_hash"][:12]
    checkpoint = json.loads((cache / "checkpoint.json").read_text(encoding="utf-8"))
    local = draft if meta["run_kind"] == "save" else job / draft.name
    if (checkpoint["stage"] != "done" or checkpoint["run_id"] != meta["run_id"]
            or checkpoint["output_mode"] != "txt" or checkpoint["result_txt"] != result["result_txt"]
            or Path(result["result_txt"]) != local or local.read_bytes() != target.read_bytes()):
        raise RuntimeError("包内文稿完成断点与成品不符")
    projects = list(home.rglob(f"projects/{job.name}.json"))
    if len(projects) != 1 or (os.name == "nt" and projects[0] != job.parent.parent / "projects" / f"{job.name}.json"):
        raise RuntimeError("包内文稿项目档未写入隔离目录")
    project = json.loads(projects[0].read_text(encoding="utf-8"))
    if (project["run_id"] != meta["run_id"] or project["source_sha256"] != meta["file_hash"]
            or project["sentences"][0]["text"] != _DOCUMENT_TEXT):
        raise RuntimeError("包内文稿项目档内容不符")


def check_document_delivery(backend, home, env, media):
    """先正常成稿并交付，再用独立任务验证失败和换目录续存。"""
    install = Path(env["VSUB_INSTALL_DIR"])
    if (Path(env["HOME"]) != home or install.name != "App"
            or not install.parent.is_relative_to(home)):
        raise RuntimeError("文稿检查需要隔离的 App 目录")
    runtime_paths.direct_path_stat(install)
    data = install.parent / "Data"
    if os.name != "nt":
        data.mkdir(exist_ok=True)
    runtime_paths.direct_path_stat(data)
    jobs = data / "jobs"
    jobs.mkdir(exist_ok=True)
    runtime_paths.direct_path_stat(jobs)
    digest = hashlib.sha256(media.read_bytes()).hexdigest()
    for blocked in (False, True):
        job = jobs / uuid.uuid4().hex[:10]
        job.mkdir()
        cache = job / "cache" / digest[:12]
        cache.mkdir(parents=True)
        transcript = cache / "transcript.json"
        transcript.write_text(json.dumps(_synthetic_transcript(cache.name)), encoding="utf-8")
        source = job / media.name
        source.write_bytes(media.read_bytes())
        folder = home / "不可作为文件夹" if blocked else data / "成品"
        existing = folder / source.with_suffix(".txt").name
        if blocked:
            folder.write_bytes(b"keep")
        else:
            folder.mkdir()
            existing.write_bytes(b"keep")
        config = dict(video_path=str(source), model="large-v2", transcriptionTier="standard",
                      outputMode="txt", savePath=str(folder) if blocked or os.name != "nt" else "", apiKeys=[])
        first_run = uuid.uuid4().hex
        meta = dict(job_id=job.name, run_id=first_run, run_kind="normal", revision=1,
                    status="running", config=config, file_hash=digest, source_path=str(source))
        result = _run_document_worker(backend, env, job, meta, config)
        draft = job / ".exports" / first_run / existing.name
        if not draft.is_file():
            raise RuntimeError("包内文稿检查未生成定稿：" + _document_event_summary([result]))
        if (draft.read_text(encoding="utf-8") != _DOCUMENT_TEXT + "\n"
                or draft.read_bytes() != (job / existing.name).read_bytes()):
            raise RuntimeError("包内首次处理未生成可验证的文稿定稿")
        if blocked:
            if (result.get("type") != "error" or result.get("failure_kind") != "product_delivery_failed"
                    or result.get("delivery_status") != "none" or result.get("resume_action") != "save"
                    or result.get("output_ready") is not False
                    or result.get("export_id") != first_run or folder.read_bytes() != b"keep"):
                raise RuntimeError("包内文稿保存失败后未保留正确的续存状态")
            # 只移开隔离目录内新生成的两份输入，续存必须只用上轮定稿。
            source.rename(job / "已移开的样本.m4a")
            transcript.rename(cache / "已移开的识别记录.json")
            folder = home / "文稿 续存"
            meta.update(run_id=uuid.uuid4().hex, run_kind="save", revision=2, actual_output_mode="txt",
                        export_id=first_run, resume_action="save", export_save_path=str(folder))
            retry = dict(config, _export_only=True, _resume_export_delivery=True, _export_id=first_run,
                         _export_source_run_id=first_run, _export_target_dir=str(folder))
            result = _run_document_worker(backend, env, job, meta, retry)
            target = folder / existing.name
        else:
            target = folder / f"{existing.stem} (2).txt"
            if existing.read_bytes() != b"keep":
                raise RuntimeError("包内文稿覆盖了原有同名文件")
        _check_document_records(home, job, meta, result, target, draft)
    if os.name == "nt":
        owners = list((data / ".output-owners").glob("*.json"))
        if (len(owners) != 1 or Path(json.loads(owners[0].read_text(encoding="utf-8"))["file"]["path"])
                != data / "成品" / f"{media.stem} (2).txt"):
            raise RuntimeError("包内程序应仅登记自己新建的默认成品")
    print("包内文稿首次生成、同名保护、保存失败和换目录续存通过。使用合成识别记录，未测真实听写。", flush=True)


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
        "激活门控": (license_status.get("license_gate_enabled") is False
                     and license_status.get("enforced") is False
                     and license_status.get("activated") is True
                     and license_status.get("reason") == "not_enforced"),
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
        # Windows TEMP 可以使用 8.3 短目录名；用户选取的交付目录会被解析为实际路径。
        # 从起点固定同一个绝对路径，仍对文件、目录和逐字段凭据做严格核对。
        home = Path(tmp).resolve(strict=True)
        env = isolated_env(resources, home, args.port)
        if os.name == "nt":
            install = home / "听墨 测试安装" / "App"
            install.mkdir(parents=True)
            env["VSUB_INSTALL_DIR"] = str(install)
            check_uninstall_inventory(backend, install, env)
            _create_private_data(home, env)
            # 在启动任何包内进程之前模拟普通用户拥有新资料，避免早期预检
            # 留下管理员组拥有的目录，干扰后面的完整文稿测试。
            _use_current_user_as_windows_smoke_owner()
        probe = subprocess.run([backend, "--check-license-runtime"], cwd=home, env=env,
                               capture_output=True, timeout=30)
        if probe.returncode != 0:
            raise RuntimeError("包内设备号或离线激活验证检查失败")
        worker = subprocess.run([backend, "--worker"], cwd=home, env=env, capture_output=True, timeout=120)
        if worker.returncode != 1 or b"backend.worker <config.json>" not in worker.stderr:
            raise RuntimeError(f"worker 入口异常 ({worker.returncode}): {worker.stderr.decode(errors='replace')}")
        media = check_sound_map(backend, resources, home, env)
        if os.name == "nt":
            check_document_delivery(backend, home, env, media)
        with _start_isolated_popen(
            [backend, "--host", "127.0.0.1", "--port", str(args.port), "--no-reload"],
            cwd=home, env=env, stdin=subprocess.DEVNULL,
        ) as server:
            try:
                check_server(server, args.port, resources, require_mlx=require_mlx)
            finally:
                _stop_process_tree(server, env)
    print("本次执行的检查已通过，测试进程和临时用户目录已清理。")


if __name__ == "__main__":
    main()
