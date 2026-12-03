"""V3.10-B 第 2 步。识别和付费服务用替身，真实运行缓存、排版、交付、恢复与任务卡。"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend import main, output_artifacts, worker
from backend.core import extractor, subtitler
from backend.project_archive import project_path
from backend.translation import orchestrator
from test import OFFLINE_API_KEYS, transcription_envelope_from_segments
from test.test_d1b_frontend import HTML, _error_card_js, _function_source, _run_node
from test.test_d1c_batch2_frontend import _gate_js


NO_KEY_MESSAGE = (
    "检测到外语视频，翻译需要填写你自己的 API Key。"
    "语音识别结果已保存，填好 Key 后点继续即可接着翻译。"
)


def _forbidden(*args, **kwargs):
    pytest.fail("这条路径不应调用模型或视频输出工具")


def _segment(index, start, end, text, zh=""):
    segment = worker.Segment(index, start, end, text)
    segment.zh = zh
    segment.words = [{"text": text, "start": start, "end": end}]
    return segment


@pytest.fixture
def job(tmp_path, monkeypatch, request):
    folder = tmp_path / "jobs" / "clipjob"
    folder.mkdir(parents=True)
    media = getattr(request, "param", None)
    source = folder / ("訪談.m4a" if media == "audio" else "訪談.mp4")
    if media:
        ffmpeg = shutil.which(subtitler._find_ffmpeg())
        if not ffmpeg:
            pytest.skip("需要本地 FFmpeg 生成媒体夹具")
        video = ["-f", "lavfi", "-i", "color=black:s=320x180:r=10"] if media == "video" else []
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", *video,
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "3", str(source)], check=True)
    else:
        source.write_bytes(b"offline media")
    source_hash = worker.get_file_hash(source)
    cfg = {"video_path": str(source), "outputMode": "srt", "model": "large-v2",
           "savePath": str(tmp_path / "saved"), "apiKeys": []}
    run_id = "c" * 32
    events = []
    recognitions = []

    def recognize(*args, **kwargs):
        recognitions.append(source)
        segment = _segment(0, 0., 3., setup.speech)
        return transcription_envelope_from_segments(worker, [segment], language=setup.language)

    def run(**changes):
        cfg.update(changes)
        events.clear()
        monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run_id)
        config_path.write_text(json.dumps(cfg), encoding="utf-8")
        meta = {"config": cfg, "run_id": run_id, "file_hash": source_hash,
                "source_path": str(source), "status": "running"}
        main._write_json_atomic(folder / "meta.json", meta)
        worker.main()
        return [(kind, msg) for kind, msg in events if kind in {"done", "partial", "error"}][-1]

    config_path = folder / "config.json"
    monkeypatch.setattr(sys, "argv", ["worker", str(config_path)])
    monkeypatch.setattr(worker, "_real_stdout", sys.stdout)
    monkeypatch.setattr(worker, "_setup_file_log", lambda _: ("user.log", "debug.log"))
    monkeypatch.setattr(worker, "emit", lambda kind, **msg: events.append((kind, msg)))
    if not media:
        monkeypatch.setattr(worker, "probe_media_streams", lambda _: {"has_audio": True, "has_video": False})
        monkeypatch.setattr(worker, "_step_extract_audio", lambda *args: (0, 0, "has_audio"))
        monkeypatch.setattr(extractor, "get_video_duration", lambda _: 3.)
        monkeypatch.setattr(extractor, "has_audio_stream", _forbidden)
    monkeypatch.setattr(worker, "transcribe_v2", recognize)
    monkeypatch.setattr(worker, "_acquire_task_sound_map", lambda *a, **kw: (
        {"map_status": "ok", "map_input_identity": {}, "sampling_rate": 16000,
         "intervals": [{"start_sample": 0, "end_sample": 48000}]}, "cache"))
    if media != "video":
        monkeypatch.setattr(worker, "burn_subtitles", _forbidden)
        monkeypatch.setattr(worker, "mux_subtitles", _forbidden)
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", _forbidden)
    monkeypatch.setattr(main, "JOBS_DIR", folder.parent)
    monkeypatch.setattr(main, "JOBS", {})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {})
    setup = SimpleNamespace(run=run, events=events, language="zh", speech="廣東話講咗兩句。",
                            folder=folder, cache=folder / "cache" / source_hash[:12],
                            saved=Path(cfg["savePath"]), recognitions=recognitions, run_id=run_id)
    return setup


@pytest.mark.parametrize(("job", "mode"), [("video", "burn"), ("video", "mux"), ("audio", "txt")],
                         indirect=["job"])
def test_chinese_outputs_from_local_media(job, mode, monkeypatch):
    monkeypatch.setattr(orchestrator, "_build_llm_backends", _forbidden)
    if mode in ("burn", "mux"):
        # 旧版任务目录里可能有 ffprobe 合格、却没有本轮中文原文字幕的视频。
        name = "訪談_zh.mp4" if mode == "burn" else "訪談_zh_sub.mp4"
        shutil.copyfile(job.folder / "訪談.mp4", job.folder / name)
    kind, msg = job.run(outputMode=mode, apiKeys=OFFLINE_API_KEYS)
    assert kind == "done", msg
    files = sorted(p.name for p in job.saved.iterdir())
    ffmpeg = subtitler._find_ffmpeg()
    if mode == "txt":
        assert files == ["訪談.txt"]
        assert (job.saved / files[0]).read_text().strip() == "广东话讲咗两句。"
    elif mode == "burn":
        assert files == ["訪談_zh.mp4"]
        assert "Sarasa UI SC" in (job.cache / "訪談.ass").read_text()
        pixels = subprocess.check_output([ffmpeg, "-v", "error", "-ss", "1", "-i", str(job.saved / files[0]),
                                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        assert max(pixels) - min(pixels) > 50  # 黑底上真的烧进了字幕
    else:
        assert files == ["訪談.srt", "訪談_zh_sub.mp4"]
        track = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(job.saved / files[1]),
                                         "-map", "0:s:0", "-f", "srt", "-"]).decode()
        assert "广东话讲咗两句" in track and "广东话讲咗两句" in (job.saved / files[0]).read_text()


@pytest.mark.parametrize("language,mode,keys", [
    ("zh", "srt", []), ("zh-Hant-TW", "txt", OFFLINE_API_KEYS), ("yue", "txt", []),
    ("YUE_HK", "srt", OFFLINE_API_KEYS), ("cmn", "srt", []), ("cmn-Hans", "txt", []),
])
def test_chinese_keeps_the_recognized_words_without_any_llm(job, monkeypatch, language, mode, keys):
    job.language = language
    monkeypatch.setattr(worker, "_collect_llm_primary_breaks", _forbidden)
    monkeypatch.setattr(worker, "_run_transcript_refiner", _forbidden)
    monkeypatch.setattr(worker, "_step_translate", _forbidden)
    monkeypatch.setattr(worker, "llm_split_segments", _forbidden)
    monkeypatch.setattr(orchestrator, "_build_llm_backends", _forbidden)
    timeline = Mock(wraps=worker.build_display_timeline)
    monkeypatch.setattr(worker, "build_display_timeline", timeline)
    kind, msg = job.run(outputMode=mode, apiKeys=keys, aiTranslateOnly=True)
    assert kind == "done", msg
    assert not (msg.get("translation_summary") or {}).get("ai_unused")
    assert not any(kind == "token_usage" for kind, _ in job.events)
    assert [p.name for p in job.saved.iterdir()] == [f"訪談.{mode}"]
    text = (job.saved / f"訪談.{mode}").read_text(encoding="utf-8")
    assert "广东话讲咗两句" in text
    if mode == "srt":
        timeline.assert_called_once()
        assert " --> " in text
    else:
        assert text.strip() == "广东话讲咗两句。"
        assert msg["result_txt"] and not msg.get("result_srt") and not msg.get("result_video")
    assert json.loads((job.cache / "transcript.json").read_text())["segments"][0]["text"] == job.speech


def test_txt_keeps_punctuation_joins_fragments_and_breaks_at_a_long_pause(tmp_path):
    segments = [
        _segment(0, 0, 1, "first", "這裡是香港，"),
        _segment(1, 1.1, 2, "next", "歡迎！還好嗎？"),
        _segment(2, 3.49, 7.2, "third", "還有下半句。"),  # 停了 1.49 秒
        _segment(3, 8.7, 9.6, "after pause", "聽清了嗎?"),  # 恰好停 1.5 秒
        _segment(4, 9.7, 10.5, "answer", "請繼續。"),
        _segment(5, 12.5, 13.5, "last", "下次再見！"),
    ]
    target = tmp_path / "稿.txt"
    subtitler.build_txt(segments, target)
    assert target.read_text(encoding="utf-8") == (
        "这里是香港，欢迎！还好吗？还有下半句。\n\n听清了吗?请继续。\n\n下次再见！\n"
    )


def test_txt_keeps_spaces_between_chinese_and_english_fragments(tmp_path):
    parts = ["請用", "Whisper", "large", "模型。", "Ready?", "Go!"]
    segments = [_segment(i, i, i + 1, part, part) for i, part in enumerate(parts)]
    target = tmp_path / "稿.txt"
    subtitler.build_txt(segments, target)
    assert target.read_text(encoding="utf-8") == "请用 Whisper large 模型。Ready? Go!\n"


def test_chinese_preserves_segment_punctuation_and_uses_corrected_qwen_word_times(job, monkeypatch):
    first = _segment(0, 0., 1., "你好。")
    second = _segment(1, 1., 4.2, "廣東。")
    second.words[0]["text"] = "廣東"  # 段上有句号，词时间里没有。
    envelope = transcription_envelope_from_segments(worker, [first, second], engine="qwen", language="yue")
    monkeypatch.setattr(worker, "transcribe_v2", lambda *a, **kw: envelope)
    monkeypatch.setattr(worker, "_acquire_task_sound_map", lambda *a, **kw: (
        {"map_status": "ok", "map_input_identity": {}, "sampling_rate": 16000,
         "intervals": [{"start_sample": 0, "end_sample": 16000},
                       {"start_sample": 64000, "end_sample": 67200}]}, "cache"))
    kind, msg = job.run(outputMode="srt")
    assert kind == "done", msg
    corrected = json.loads((job.cache / worker._SOURCE_CHECK_RECORD_NAME).read_text())["changes"]
    assert len(corrected) == 1 and corrected[0]["new"][0] > 3.5
    last = json.loads(project_path(job.folder.name).read_text())["sentences"][-1]
    assert (last["text"], last["translation"], last["start"]) == ("廣東。", "广东。", corrected[0]["new"][0])


@pytest.mark.parametrize("cache_kind", ["absent", "incomplete", "wrong_source", "malformed"])
@pytest.mark.parametrize("retry", [False, True])
def test_foreign_without_key_stops_with_reusable_recognition(job, cache_kind, retry):
    job.language, job.speech = "en", "Hello."
    job.cache.mkdir(parents=True)
    path = job.cache / "translated.json"
    if cache_kind in {"incomplete", "wrong_source"}:
        row = {"id": -1, "text": "Hello.", "zh": "[翻译失败]", "start": 0., "end": 3.}
        if cache_kind == "wrong_source":
            row.update(text="Different.", zh="旧译文")
        path.write_text(json.dumps([row]), encoding="utf-8")
    elif cache_kind == "malformed":
        path.write_text("{", encoding="utf-8")
    kind, msg = job.run(_partial_retry=retry)
    assert (kind, msg.get("stage"), msg.get("failure_kind"), msg.get("message")) == (
        "error", "translate", "no_key", NO_KEY_MESSAGE)
    assert not job.saved.exists()
    assert (job.cache / "transcript.json").is_file()
    assert json.loads((job.cache / "checkpoint.json").read_text())["stage"] == "transcribe"


def test_unusable_key_entries_stop_before_translation(job, monkeypatch):
    job.language, job.speech = "ja", "こんにちは。"
    monkeypatch.setattr(worker, "_step_translate", _forbidden)
    kind, msg = job.run(apiKeys=[{"platform": "deepseek", "key": ""}])
    assert (kind, msg.get("failure_kind")) == ("error", "no_key")
    assert (job.cache / "transcript.json").is_file()


def _run_card_action(job, monkeypatch, event, action, body):
    """真实卡片接口选定本轮配置，进程启动用同一解释器里的 worker.main 代替。"""
    kind, msg = event
    jid = job.folder.name
    meta = json.loads((job.folder / "meta.json").read_text())
    main._sync_current_job_message(jid, meta, {"type": kind, **msg})
    monkeypatch.setattr(main, "_require_license", lambda: None)
    monkeypatch.setattr("backend.model_manager.is_model_loadable", lambda _: True)
    start = Mock()
    monkeypatch.setattr(main.worker_manager, "start", start)
    response = action(jid, body)
    assert response["ok"]
    (_, _, source, config), run = start.call_args
    disk_config = {key: value for key, value in config.items() if key != "apiKeys"}
    (job.folder / "config.json").write_text(json.dumps({**disk_config, "video_path": source}))
    monkeypatch.setenv("VIDEO_SUBBER_RUN_ID", run["run_id"])
    job.events.clear()
    worker.main()
    return job.events[-1]


def _replay_worker_progress(job):
    meta = json.loads((job.folder / "meta.json").read_text())
    for kind, msg in job.events:
        if kind in main._RUNNING_MESSAGE_TYPES:
            main._sync_current_job_message(job.folder.name, meta, {"type": kind, **msg})
    return meta


def test_add_key_resume_then_reexport_complete_foreign_cache_without_key(job, monkeypatch):
    job.language, job.speech = "en", "Hello."
    event = job.run(outputMode="txt")
    assert event[1].get("failure_kind") == "no_key"
    cached = (job.cache / "transcript.json").read_bytes()
    translate = Mock(return_value=(["歡迎回來。"], [], None, {}))
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", translate)
    monkeypatch.setattr("backend.config_manager.load_config", lambda: {"apiKeys": OFFLINE_API_KEYS})
    kind, msg = _run_card_action(job, monkeypatch, event, main.resume_job, {"aiTranslateOnly": True})
    assert kind == "done", msg
    assert translate.call_count == 1
    assert (job.saved / "訪談.txt").read_text(encoding="utf-8").strip() == "欢迎回来。"
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", _forbidden)
    kind, msg = job.run(apiKeys=[])
    assert kind == "done", msg
    assert len(job.recognitions) == 1
    assert (job.cache / "transcript.json").read_bytes() == cached
    assert [p.name for p in job.saved.iterdir()] == ["訪談.txt"]


@pytest.mark.parametrize("matching", [True, False])
def test_foreign_snapshot_must_match_all_current_sentences(job, monkeypatch, matching):
    job.language, job.speech = "en", "Hello."

    def translate(**kwargs):
        kwargs["item_result_callback"](0, "歡迎。", True, False)
        return ["歡迎。"], [], None, {}

    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", translate)
    assert job.run(outputMode="txt", apiKeys=OFFLINE_API_KEYS, aiTranslateOnly=True)[0] == "done"
    (job.cache / "translated.json").unlink()
    if not matching:
        path = job.cache / ".snapshot.json"
        snapshot = json.loads(path.read_text())
        snapshot["refined_fingerprint"] = "different-source"
        path.write_text(json.dumps(snapshot))
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", _forbidden)
    kind, msg = job.run(apiKeys=[])
    if matching:
        assert kind == "done", msg
        assert Path(msg["result_txt"]).read_text().strip() == "欢迎。"
    else:
        assert kind == "error" and msg["failure_kind"] == "no_key"
    assert len(job.recognitions) == 1


def test_foreign_partial_txt_exports_original_only_after_accept(job, monkeypatch):
    job.language, job.speech = "en", "Hello."
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator",
                        Mock(return_value=(["[翻译失败]"], [0], None, {}, {0: "timeout"})))
    event = job.run(outputMode="txt", apiKeys=OFFLINE_API_KEYS, aiTranslateOnly=True)
    assert event[0] == "partial" and not event[1]["output_ready"] and not job.saved.exists()
    (job.folder / "訪談.mp4").unlink()
    monkeypatch.setattr(worker, "transcribe_v2", _forbidden)
    monkeypatch.setattr(orchestrator, "translate_with_orchestrator", _forbidden)
    kind, msg = _run_card_action(job, monkeypatch, event, main.partial_action, {"action": "accept"})
    assert kind == "partial" and msg["output_ready"] and msg["result_txt"].endswith(".txt")
    assert [p.name for p in job.saved.iterdir()] == ["訪談.txt"]
    assert (job.saved / "訪談.txt").read_text().strip() == "【未翻译】Hello."


def test_txt_completion_survives_lost_event_and_reveal_uses_only_its_folder(job, monkeypatch):
    job.saved.mkdir()
    (job.saved / "訪談.txt").write_text("用户原有的文稿", encoding="utf-8")
    kind, msg = job.run(outputMode="txt")
    assert kind == "done", msg
    meta = json.loads((job.folder / "meta.json").read_text())
    assert main._reconcile_job_status_on_disk(job.folder, meta) == "done"
    assert meta["result_txt"] == msg["result_txt"] and not meta.get("result_srt")
    state = main._public_job_response(job.folder.name, meta, job.folder)["state"]
    assert state["result"]["can_show_output_folder"] and str(job.folder) not in json.dumps(state)
    assert main._has_valid_final_outputs(job.folder, meta)
    opened = []
    monkeypatch.setattr(main, "_reveal_in_file_manager", opened.append)
    request = SimpleNamespace(headers={"host": "localhost", "x-video-subber-action": "reveal-output"})
    assert main.reveal_job_output(job.folder.name, request) == {"ok": True}
    assert opened == [job.saved]
    assert (job.saved / "訪談.txt").read_text() == "用户原有的文稿"
    assert (job.saved / "訪談 (2).txt").read_text().strip() == "广东话讲咗两句。"
    meta["status"] = "running"
    meta["run_id"] = "another-run"
    assert main._reconcile_job_status_on_disk(job.folder, meta) == "interrupted"
    assert not meta.get("result_txt") and not meta["output_ready"]


@pytest.mark.parametrize("mode", ["srt", "txt"])
def test_interrupted_before_chinese_document_is_frozen_resumes_recognition_cache(job, monkeypatch, mode):
    class PowerLoss(BaseException):
        pass

    with monkeypatch.context() as interrupted:
        interrupted.setattr(worker, "_step_subtitle", Mock(side_effect=PowerLoss))
        with pytest.raises(PowerLoss):
            job.run(outputMode=mode)
    path = job.folder / "meta.json"
    meta = _replay_worker_progress(job)
    meta.update(status="interrupted", stage="subtitle")
    path.write_text(json.dumps(meta), encoding="utf-8")
    # 仅转录存档可用，不能把这次继续送进只读已定稿件的出口。
    assert main._public_job_response(job.folder.name, meta, job.folder)["state"]["actions"]["resume_action"] != "save"
    assert main._resume_problem(job.folder)[0] is None
    kind, msg = job.run(_resume=True)
    assert kind == "done", msg
    assert len(job.recognitions) == 1


def test_chinese_done_event_clears_previous_unused_ai_note(job):
    kind, msg = job.run(outputMode="txt")
    assert kind == "done", msg
    state = json.loads((job.folder / "meta.json").read_text())
    state["translation_summary"] = {"ai_unused": [{"step": "refine", "reason": "format"}]}
    main._sync_current_job_message(job.folder.name, state, {"type": "done", **msg})
    public = main._public_job_response(job.folder.name, state)["state"]
    assert not (public["result"]["quality"]["translation_summary"] or {}).get("ai_unused")


def test_retry_txt_delivery_uses_frozen_text_even_if_original_video_is_gone(job, monkeypatch):
    with monkeypatch.context() as blocked:
        blocked.setattr(worker, "_ensure_save_dir", Mock(side_effect=worker.DeliveryError("只读目录")))
        kind, msg = job.run(outputMode="txt")
    assert kind == "error" and msg.get("resume_action") == "save", msg
    export_id = msg["export_id"]
    meta_path = job.folder / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta.update(status="error", **msg)
    assert main._is_pure_export(meta)
    original = Path(meta["source_path"])
    original.unlink()
    meta.update(status="running", run_id="d" * 32, export_id=export_id)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    cfg = {**meta["config"], "_export_only": True, "_export_id": export_id}
    worker._run_pure_export(job.folder, cfg, meta["run_id"])
    kind, msg = job.events[-1]
    assert kind == "done" and msg["result_txt"].endswith(".txt")
    assert (job.saved / "訪談.txt").read_text(encoding="utf-8").strip() == "广东话讲咗两句。"
    assert main._reconcile_job_status_on_disk(job.folder, meta) == "done"
    assert len(job.recognitions) == 1


def test_chinese_can_continue_from_recognition_if_freezing_and_delivery_both_fail(job, monkeypatch):
    with monkeypatch.context() as blocked:
        blocked.setattr(worker, "_remember_export_material", Mock(side_effect=OSError("磁盘空间不足")))
        blocked.setattr(worker, "_ensure_save_dir", Mock(side_effect=worker.DeliveryError("磁盘空间不足")))
        kind, msg = job.run(outputMode="txt")
    assert kind == "error"
    meta = _replay_worker_progress(job)
    main._sync_current_job_message(job.folder.name, meta, {"type": kind, **msg})
    assert main.get_job(job.folder.name)["state"]["actions"]["resume_action"] != "save"
    assert main._resume_problem(job.folder)[0] is None
    assert job.run(_resume=True)[0] == "done" and len(job.recognitions) == 1


def test_txt_validation_and_delivery_reject_wrong_files(tmp_path):
    root = tmp_path / "job"
    root.mkdir()
    artifacts = output_artifacts.output_paths(root, {}, "訪談.mov")
    assert artifacts.get("txt") == root / "訪談.txt"
    dest = output_artifacts.saved_output_paths({"savePath": str(tmp_path)}, artifacts, "txt",
                                               source_path=None, job_dir=root)
    assert dest == {"txt": tmp_path / "訪談.txt"}
    target = artifacts["txt"]
    for content in (b"", b" \n\t", b"\xff", b"binary\x00data"):
        target.write_bytes(content)
        assert not output_artifacts.is_valid_txt_file(target, root)
    outside = tmp_path / "other.txt"
    outside.write_text("别人的文稿", encoding="utf-8")
    target.unlink()
    target.symlink_to(outside)
    assert not output_artifacts.is_valid_txt_file(target, root)
    assert not output_artifacts.is_valid_txt_file(outside, root)


@pytest.mark.parametrize("kind", ["no_key", "invalid_key", "auth", "insufficient_balance",
                                  "model_retired", "unknown", "translate_only"])
def test_start_gate_only_allows_missing_key_through_automatically(kind):
    reply = json.dumps({"ok": False, "kind": kind, "translate_only": kind == "translate_only"})
    script = _gate_js(
        "startGate(sbtn).then(r=>console.log(JSON.stringify({r,panels:panels.length})));", reply)
    data = _run_node(script)
    if kind == "no_key":
        assert data == {"r": {}, "panels": 0}
    elif kind == "translate_only":
        assert data["r"] == {"aiTranslateOnly": True}  # 原有人工选择，替身选「继续」
    else:
        assert data == {"r": None, "panels": 1}


def test_no_key_public_event_and_restored_error_card_can_open_guide_and_resume():
    job = {"id": "J", "status": "error", "stage": "translate", "failure_kind": "no_key",
           "transcription_phase": "completed", "error": NO_KEY_MESSAGE}
    state = main._public_job_response("J", job)["state"]
    view = _run_node(_function_source("taskStateView")
                     + f"\nconsole.log(JSON.stringify(taskStateView({json.dumps(state)})));")
    assert view.get("failure_kind") == "no_key" and view["stage"] == "translate"
    data = _run_node(_error_card_js(view, """
const opened=[];function openSettingsDrawer(tab){opened.push(tab)}function openKeyGuide(){opened.push('guide')}
const buttons=allButtons(els['err-J']);
buttons.find(b=>b.textContent==='去填写 API Key')?.onclick();
const resume=buttons.find(b=>['继续','重新开始'].includes(b.textContent));
Promise.resolve(resume?.onclick()).then(()=>console.log(JSON.stringify({opened,urls:fetched.map(f=>f.url)})));
"""))
    assert data == {"opened": ["api", "guide"], "urls": ["/api/jobs/J/resume"]}


def test_audio_can_select_txt_after_drop_and_change_back_to_srt():
    assert '<option value="txt">仅导出纯文稿 (.txt)</option>' in HTML
    js = """
const opts=['burn','mux','srt','txt'].map(value=>({value,disabled:false}));
const els={};const $=id=>els[id] ||= {style:{},options:opts};
const window={}; const sbtn={};const State={videoFile:{name:'訪談.mp3'},settings:{outputMode:'burn'}};
function inputIsAudioOnly(){return !!State.videoFile?.name.endsWith('.mp3')}function syncMainModelSummary(){}
""" + "\n".join(_function_source(f) for f in ("effectiveOutputMode", "syncOutputModeUI", "refreshStartBtn")) + """
function snapshot(){refreshStartBtn();return {value:$('outputModeSelect').value,disabled:!!$('outputModeSelect').disabled,
  label:sbtn.textContent,hidden:['burnWarn','muxHint','styleSubSection'].every(id=>$(id).style.display==='none')}}
const first=snapshot();State.settings.outputMode='txt';const txt=snapshot();
State.videoFile.name='訪談.mp4';const video=snapshot();
State.videoFile=null;const empty=snapshot();
console.log(JSON.stringify([first,txt,video,empty]));
"""
    first, audio, video, empty = _run_node(js)
    assert first["value"] == "srt" and not first["disabled"]
    assert first["label"] == "开始生成字幕"
    assert audio == video == {"value": "txt", "disabled": False, "label": "开始导出纯文稿", "hidden": True}
    assert empty["label"] == audio["label"]
    assert extractor.resolve_output_mode("txt", False) == "txt"
