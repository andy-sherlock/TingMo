import json


# 只在识别后的付费步骤已被替换或禁用的离线测试中使用。
OFFLINE_API_KEYS = [{"platform": "deepseek", "key": "offline-test-key"}]


def locked_decision(language="en", count=3):
    """G11：测试用的已锁定语言决定。

    断句要求收据带一份已锁定的决定——缺了就报错，不许悄悄退回通用规则。
    公共构造器默认带上它，免得每个测试各造一份（那正是本项目 6 份 _Receipt
    替身各自复制的老毛病）。
    """
    from backend.core.whisper_runner import LanguageDecision, LanguageSample
    return LanguageDecision(
        language=language, locked=True, split=False,
        expected_count=count, valid_count=count,
        samples=tuple(
            LanguageSample(float(i * 300), language, {language: 0.9})
            for i in range(count)),
    )


def transcription_receipt_from_raw(worker, raw_path, language="en"):
    """把旧测试夹具升级成正式转录收据，不让生产代码再读诊断文件选源。"""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    words = payload.get("word_timestamps") or []
    return worker.TranscriptionReceipt(
        routed_primary="qwen",
        actual_primary="qwen",
        word_source="qwen_word_timestamps",
        source_text=payload.get("full_text") or "",
        source_words=words,
        language_decision=locked_decision(language),
        engine_received_language={"qwen": language},
        artifact_language_check="ok",
    )


def transcription_envelope_from_raw(worker, raw_path, segments=None, language="en"):
    return worker.TranscriptionEnvelope(
        list(segments or []),
        transcription_receipt_from_raw(worker, raw_path, language),
    )


def transcription_envelope_from_segments(worker, segments, *, engine="whisper", language="en"):
    segments = list(segments)
    words = [
        dict(word)
        for segment in segments
        for word in getattr(segment, "words", [])
    ]
    text = " ".join(str(word.get("text") or word.get("word") or "") for word in words)
    receipt = worker.TranscriptionReceipt(
        routed_primary=engine,
        actual_primary=engine,
        word_source=f"{engine}_word_timestamps",
        source_text=text,
        source_words=words,
        language_decision=locked_decision(language),
        engine_received_language={engine: language},
        artifact_language_check="ok",
    )
    return worker.TranscriptionEnvelope(segments, receipt)


def stamp_request_fingerprint(worker, envelope, *, cache, model="large-v2",
                              transcription_tier="standard"):
    """给存档盖上「本次请求」的指纹，让它对指定请求可复用。

    G11：`_step_transcribe` 会用同样的输入算一次指纹并与存档比对——
    对不上就重新转录。测试若想验证「复用」，必须盖上匹配的指纹。
    """
    from pathlib import Path as _Path
    from backend.core.whisper_runner import choose_whisper_backend

    envelope.receipt.transcription_request_fingerprint = (
        worker.transcription_request_fingerprint(
            audio_identity=_Path(cache).name,
            model=model,
            transcription_tier=transcription_tier,

            skip_vad=True,
            vad_threshold=0.0,
            backend=choose_whisper_backend(),
        ))
    return envelope


def record_test_delivery(job, run_id, document, *, folder=None, video=None, mode="srt"):
    """给模拟崩溃恢复的临时任务放入真正的交付副本和同轮文件身份。"""
    import shutil
    from backend.output_artifacts import output_file_receipt, record_output_folder
    folder = folder or job.parent / ("saved-" + job.name)
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {mode: video} if mode in ("burn", "mux") else {}
    if mode != "burn":
        outputs["txt" if mode == "txt" else "srt"] = document
    files = {}
    for key, path in outputs.items():
        target = folder / path.name
        created = not target.exists()
        if created:
            shutil.copyfile(path, target)
        assert target.read_bytes() == path.read_bytes()
        files[key] = output_file_receipt(target, created=created)
    assert record_output_folder(job, run_id, folder, files=files, output_mode=mode)


def completed_test_job(job, *, run_id="test-run", document=None, video=None, mode="srt",
                       partial=False, folder=None):
    """为原来只写了 done 字样的场景准备真实的文件、完成断点、交付凭据。"""
    import hashlib
    from backend.core.checkpoint import Checkpoint
    path = job / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if document is None:
        document = job / "verified.srt"
        document.write_text("1\n00:00:00,000 --> 00:00:01,000\n测试字幕\n", encoding="utf-8")
    if len(meta.get("file_hash") or "") != 64:
        meta["file_hash"] = hashlib.sha256(b"test-source").hexdigest()
    digest = meta["file_hash"]
    meta["run_id"] = run_id
    path.write_text(json.dumps(meta), encoding="utf-8")
    ck = job / "cache" / digest[:12] / "checkpoint.json"
    counts = (dict(segment_count=2, success_count=1, failed_count=1,
                   failed_keys=[[2, 1.0, 2.0]]) if partial else None)
    Checkpoint(str(ck), meta.get("source_path", ""), input_hash=digest).save(
        "done", meta=meta["config"], run_id=run_id, result_srt=str(document),
        result_video=str(video) if video else None, output_mode=mode, partial_result=counts)
    record_test_delivery(job, run_id, document, folder=folder, video=video, mode=mode)
    return meta


def isolated_worker_import(monkeypatch):
    """导入替身时同时隔离模块表和父包属性，避免后续真实入口拿到旧替身。"""
    import importlib
    import sys
    import backend
    monkeypatch.setitem(sys.modules, "backend.worker", sys.modules.get("backend.worker"))
    monkeypatch.setattr(backend, "worker", getattr(backend, "worker", None), raising=False)
    sys.modules.pop("backend.worker")
    return importlib.import_module("backend.worker")
