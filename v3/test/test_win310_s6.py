"""Windows 计时边界。使用合成音频和模拟设备，不读取模型或真实任务。"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


def _timings(lines):
    records = []
    for line in lines:
        if line.startswith("tm_perf "):
            match = re.fullmatch(
                r"tm_perf ([a-z._]+) start_ms=(\d+) duration_us=(\d+) device=(\d+) call=(\d+) ok=([01])",
                line,
            )
            assert match, line
            records.append((match[1], *map(int, match.groups()[1:])))
    return records


@pytest.fixture
def timings(caplog):
    caplog.set_level(logging.DEBUG, logger="tingmo.timing")
    return lambda: _timings(record.getMessage() for record in caplog.records
                           if record.name == "tingmo.timing")


def test_timing_uses_monotonic_duration_and_never_overrides_error(monkeypatch, timings):
    from backend.core import stage_timing

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(stage_timing, "time_ns", lambda: 9000000)
    clock = iter([500, 2500, 3000, 5000])
    monkeypatch.setattr(stage_timing, "perf_counter_ns", lambda: next(clock))
    with pytest.raises(OSError, match="私有"):
        with stage_timing.measure("worker.read_config"):
            raise OSError("私有路径")
    assert timings() == [("worker.read_config", 9, 2, 0, 0, 0)]
    monkeypatch.setattr(sys, "stderr", NS(write=Mock(side_effect=BrokenPipeError())))
    with stage_timing.measure("worker.read_config", early=True):
        pass


def test_missing_stderr_must_not_send_measurements_to_json_stdout(monkeypatch, capsys):
    from backend.core.stage_timing import measure

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stderr", None)
    with measure("worker.read_config", early=True):
        pass
    assert not capsys.readouterr().out


def test_parent_separates_environment_from_process_launch(monkeypatch, tmp_path, timings):
    from backend import worker_manager as manager

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(manager, "write_json_archive", lambda *_: True)
    monkeypatch.setattr(manager, "_worker_env", lambda *_: {})
    monkeypatch.setattr(manager, "subprocess_no_window_kwargs", lambda: {})
    monkeypatch.setattr(manager.subprocess, "Popen", Mock(side_effect=OSError("模拟失败")))
    with pytest.raises(OSError, match="模拟失败"):
        manager.WorkerManager().start("私有任务", tmp_path, "私有素材", {"_export_only": True})
    assert [(r[0], r[-1]) for r in timings()] == [
        ("parent.write_config", 1), ("parent.environment", 1), ("parent.spawn", 0)]


def test_worker_early_times_probe_and_import_without_polluting_protocol(monkeypatch, capsys):
    import backend
    from backend import desktop_entry as entry

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", ["tingmo-backend", "--worker", "私有配置"])
    monkeypatch.setattr(entry, "is_frozen", lambda: True)
    monkeypatch.setattr(entry.multiprocessing, "freeze_support", lambda: None)
    monkeypatch.setattr(entry, "_cuda_startup_result", {})
    monkeypatch.setattr(entry.importlib.metadata, "version", lambda _: "2.12.0+cpu")
    monkeypatch.setattr(entry, "find_cuda_extension", lambda *a, **k: "私有目录")
    monkeypatch.setattr(entry, "probe_cuda_runtime", lambda: None)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(entry, "_load_external_torch", lambda *a, **k: None)
    monkeypatch.setattr(backend, "worker", NS(main=lambda: 17), raising=False)
    assert entry.main() == 17
    captured = capsys.readouterr()
    assert captured.out == "" and "私有" not in captured.err
    assert [r[0] for r in _timings(captured.err.splitlines())] == [
        "startup.extension", "startup.probe", "startup.torch", "startup.cuda_check",
        "startup.worker_imports"]


def test_pure_save_startup_uses_only_debug_channel(monkeypatch, capsys, caplog, tmp_path):
    from backend import worker, worker_manager

    config = tmp_path / "私有设置.json"
    config.write_text('{"_export_only":true}', encoding="utf-8")
    events = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", ["worker", str(config)])
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", "私有运行编号")
    monkeypatch.setattr(worker, "_acquire_job_lock", lambda *_: object())
    monkeypatch.setattr(worker, "_release_job_lock", lambda *_: events.append("release"))
    monkeypatch.setattr(worker, "_setup_file_log", lambda *_: ("a", "b"))
    monkeypatch.setattr(worker, "_cleanup_recorded_delivery_part", lambda *_: None)
    monkeypatch.setattr(worker, "_run_pure_export", lambda *_: events.append("save"))
    monkeypatch.setattr(worker, "current_step", "start")
    worker.main()
    assert events == ["save", "release"]
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = [s for s in captured.err.splitlines() if s.startswith("tm_perf ")]
    assert [r[0] for r in _timings(lines)] == [
        "worker.read_config", "worker.acquire_lock", "worker.setup_log"]
    caplog.clear()
    caplog.set_level(logging.DEBUG, logger=worker_manager.__name__)
    worker_manager.WorkerManager()._read_stderr(
        "私有任务", NS(stderr=[*lines, "tm_perf 私有未知内容"]))
    assert capsys.readouterr().out == ""
    assert caplog.messages == lines


def test_fallback_separates_actual_failed_device_from_retry(monkeypatch, timings):
    from backend.core import qwen_asr_runner as runner

    def load(*args, **kwargs):
        inner = NS(device="cpu")
        inner.to = lambda device: setattr(inner, "device", device)

        def compute(audio):
            if inner.device == "cuda":
                raise RuntimeError("私有内容")
            return audio

        return NS(model=inner, transcribe=compute)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(runner, "torch_cuda_available", lambda: True)
    monkeypatch.setattr(runner, "empty_cuda_cache", lambda: None)
    monkeypatch.setitem(sys.modules, "qwen_asr", NS(Qwen3ASRModel=NS(from_pretrained=load)))
    model = runner._TorchQwenRecognizer("私有模型")
    assert model.transcribe("第一段") == "第一段"
    assert model.transcribe("第二段") == "第二段"
    assert [r[3:] for r in timings() if r[0] == "qwen.infer"] == [
        (2, 1, 0), (1, 1, 1), (1, 2, 1)]


def test_whisper_one_load_three_clips_three_actual_probes(monkeypatch, tmp_path, timings):
    from backend.core import whisper_runner as whisper

    positions = []

    def cut(audio, duration, *, start_s):
        positions.append((start_s, duration))
        clip = tmp_path / "合成片段.wav"
        clip.touch()
        return clip

    def transcribe(*args, **kwargs):
        return (), NS(language="zh", language_probability=1)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=lambda *a, **k: NS(transcribe=transcribe)))
    monkeypatch.setattr(whisper, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(whisper, "resolve_whisper_model_path", lambda *_: "私有目录")
    monkeypatch.setattr(whisper, "faster_whisper_device", lambda: "cuda")
    monkeypatch.setattr(whisper, "_cuda_memory_bytes", lambda **kw: 6 * 1024**3)
    monkeypatch.setattr(whisper, "empty_cuda_cache", lambda: None)
    monkeypatch.setattr(whisper, "_create_language_probe_clip", cut)
    decision = whisper.sample_language_multipoint("私有素材", "large-v2", 120)
    assert decision.language == "zh" and decision.valid_count == 3
    assert positions == [(0, 30), (45, 30), (90, 30)]
    stages = [r[0] for r in timings()]
    assert stages.count("whisper.read_build_place") == 1
    assert stages.count("whisper.cut") == 3
    assert [r[4] for r in timings() if r[0] == "whisper.probe"] == [1, 2, 3]
    assert "whisper.probe_release" in stages


def test_whisper_first_result_includes_lazy_decode_before_progress(monkeypatch, timings):
    from backend.core import whisper_runner as whisper

    def segments():
        assert "whisper.first_result" not in [r[0] for r in timings()]
        yield {"text": "甲", "start": 0, "end": 1}
        assert "whisper.first_result" in [r[0] for r in timings()]
        yield {"text": "乙", "start": 1, "end": 2}

    model = NS(transcribe=lambda *a, **k: (segments(), NS(language="zh", duration=2)))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(whisper, "resolve_whisper_model_path", lambda *_: "私有目录")
    monkeypatch.setattr(whisper, "faster_whisper_device", lambda: "cpu")
    monkeypatch.setattr(whisper, "_load_faster_model", lambda *a: model)
    progress = []
    result, _ = whisper.transcribe_with_faster_whisper(
        "私有素材", "large-v2", "zh", progress_callback=progress.append)
    assert [s.text for s in result] == ["甲", "乙"]
    assert [p.get("completed_segments") for p in progress] == [None, 1, 2]
    assert len([r for r in timings() if r[0] == "whisper.first_result"]) == 1


def test_qwen_then_aligner_then_sensevoice_keep_windows_serial_order(monkeypatch, timings):
    from backend import model_registry, transcriber_v2 as transcriber
    from backend.core import qwen_asr_runner as qwen, qwen_aligner as fa, sensevoice_runner as sv
    from backend.core import whisper_runner as whisper

    operations = []

    def build(path, **kwargs):
        operations.append(path)
        return NS(model=NS(to=operations.append, device="cuda"),
                  transcribe=lambda *a, **k: [NS(text="听墨")],
                  align=lambda **k: [NS(items=[NS(text="听墨", start_time=0, end_time=1)])])

    def classify(**kwargs):
        operations.append(kwargs["model"])
        return NS(generate=lambda **k: [{"text": "<|zh|><|NEUTRAL|><|Speech|>听墨"}])

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(model_registry, "resolve_model_path", lambda name: name)
    monkeypatch.setattr(fa, "is_qwen_aligner_available", lambda: True)
    monkeypatch.setattr(qwen, "_USE_PYTORCH", True)
    monkeypatch.setattr(qwen, "_USE_MLX", False)
    monkeypatch.setattr(qwen, "_get_audio_duration", lambda _: 2)
    monkeypatch.setattr(whisper, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(whisper, "_cuda_memory_bytes", lambda: 6 * 1024**3)
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(is_available=lambda: True, empty_cache=lambda: None)))
    factory = NS(from_pretrained=build)
    monkeypatch.setitem(sys.modules, "qwen_asr", NS(Qwen3ASRModel=factory, Qwen3ForcedAligner=factory))
    monkeypatch.setitem(sys.modules, "qwen_asr.inference.utils", NS(MAX_FORCE_ALIGN_INPUT_SECONDS=180))
    monkeypatch.setitem(sys.modules, "funasr", NS(AutoModel=classify))
    monkeypatch.setitem(sys.modules, "librosa", NS(load=lambda *a, **k: (bytes(32000), 16000)))
    monkeypatch.setitem(sys.modules, "soundfile", NS(write=lambda *a: None))
    assert not whisper.should_parallel_asr()
    holder = {}
    decision = NS(language="zh", samples=[], expected_count=3, valid_count=3)
    assert transcriber._run_standard_language_router(
        "私有素材", decision, True, True, None, None, holder) == "qwen"
    assert holder["route"].source_words == [{"text": "听墨", "start": 0, "end": 1}]
    assert sv.run_sensevoice("私有素材")[0]["event"] == "Speech"
    assert operations == ["qwen_asr", "cuda", "qwen_fa", "cuda", "sensevoice"]
    stages = [r[0] for r in timings()]
    wanted = [
        "qwen.resolve", "qwen.read_build", "qwen.place", "qwen.infer", "qwen.release",
        "qwen.route", "aligner.resolve", "aligner.read_build", "aligner.place",
        "aligner.audio_imports", "aligner.audio_read", "aligner.slice", "aligner.write",
        "aligner.infer", "aligner.release", "sensevoice.resolve",
        "sensevoice.read_build_place", "sensevoice.infer", "sensevoice.release"]
    assert [s for s in stages if s in wanted] == wanted
    assert [(r[3], r[4]) for r in timings() if r[0].endswith(".infer")] == [(2, 1)] * 3


def test_windows_collection_is_separate_bounded_and_numeric():
    script = Path(__file__).resolve().parents[1] / "scripts" / "measure_windows.ps1"
    assert script.is_file()
    code = script.read_text(encoding="utf-8-sig")
    for expected in ("PerfOS_Processor", "PerfOS_Memory", "PerfDisk_LogicalDisk",
                     "CurrentDiskQueueLength", "DiskReadBytesPersec", "DiskWriteBytesPersec",
                     "GPUAdapterMemory", "DedicatedUsage", "SharedUsage", "GPUEngine",
                     "AdapterLuid", "MsMpEng", "ValidateRange", "ToUnixTimeMilliseconds"):
        assert expected.lower() in code.lower()
    for forbidden in ("GetAsyncKeyState", "ReadKey", "Invoke-WebRequest", "Set-ExecutionPolicy",
                      "Start-Process", "Get-Clipboard", "AdapterRAM"):
        assert forbidden.lower() not in code.lower()
    assert "ConvertTo-Json -Compress" in code


def test_powershell_uses_synthetic_counters_and_separates_cards():
    # 只用脚本内的模拟值。覆盖真实脚本语法和计算，不能替代真机性能验证。
    shell = (Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
             if sys.platform == "win32" else shutil.which("pwsh"))
    if not shell:
        pytest.skip("没有 PowerShell，采集脚本只做静态核对")
    script = Path(__file__).resolve().parents[1] / "scripts" / "measure_windows.ps1"
    fixture = r"""
function Get-ItemProperty {
    [pscustomobject]@{AdapterLuid=1;DriverDesc='GTX 1660 SUPER';MatchingDeviceId='PCI\VEN_10DE'}
    [pscustomobject]@{AdapterLuid=2;DriverDesc='Private Virtual Display'}
}
function Get-CimInstance {
    param($ClassName, $Filter, $OperationTimeoutSec, $ErrorAction)
    switch -Wildcard ($ClassName) {
        '*GPUAdapterMemory' {
            foreach ($id in 2,1,3) {
                [pscustomobject]@{Name="luid_0x00000000_0x0000000$($id)_phys_0"; DedicatedUsage=$id; SharedUsage=7}
            }
        }
        '*GPUEngine' {
            foreach ($busy in 20,35) {
                [pscustomobject]@{Name='pid_9_luid_0x00000000_0x00000001_phys_0_eng_2_engtype_Compute_0';UtilizationPercentage=$busy}
            }
        }
        '*LogicalDisk' {
            $global:n += 1
            [pscustomobject]@{Name='D:';Frequency_PerfTime=1000;Timestamp_PerfTime=$global:n*1000;
                DiskReadBytesPersec=$global:n*50;DiskWriteBytesPersec=$global:n*60;CurrentDiskQueueLength=2;
                AvgDisksecPerTransfer_Base=$global:n*2;AvgDisksecPerTransfer=$global:n*8}
        }
        '*Processor' { [pscustomobject]@{Name='0'; PercentProcessorTime=30} }
        '*Memory' { [pscustomobject]@{AvailableMBytes=1234} }
    }
}
$global:n = 0
$ErrorActionPreference = 'Stop'
& $env:TM_TEST_SCRIPT -Seconds 2
"""
    output = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", fixture],
        env={**os.environ, "TM_TEST_SCRIPT": str(script)}, capture_output=True, text=True,
        timeout=20, check=True).stdout
    assert "Private" not in output and "luid" not in output
    samples = [json.loads(line) for line in output.splitlines()]
    result = samples[-1]
    assert samples[0]["disks"][0]["read_bps"] is None
    assert result["disks"] == [dict(drive=2, queue=2, read_bps=50, write_bps=60, transfer_ms=4)]
    assert result["cores"] == [dict(id=0, pct=30)] and result["free_mb"] == 1234
    cards = {row["kind"]: row for row in result["gpu"]}
    assert cards[1]["compute_pct"] == cards[1]["busy_pct"] == 55
    assert cards[3]["dedicated_bytes"] == 2 and cards[3]["busy_pct"] is None
    assert cards[0]["dedicated_bytes"] == 3
