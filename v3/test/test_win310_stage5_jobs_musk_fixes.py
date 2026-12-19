"""阶段五双视角终审。使用本机语言校验器、临时安装目录、合成识别词和离线首页。"""
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config_manager, env_check, job_state, main, model_registry, output_artifacts
from backend import prepare_manager as prepare, project_archive, runtime_paths, transcriber_v2, worker
from backend.core import qwen_asr_runner as qwen
from test import transcription_envelope_from_segments
from test.test_d1b_frontend import _function_source, _run_node
from test.test_v310b_zh_direct_and_txt import _segment, job
from test.test_win310_stage2_3a_prepare_config import bit_rot, gpu_pack, installed, put_models, run_repair
from test.test_win310_stage4_frontend_ui import V3, browser_backend


def test_all_100_language_choices_pass_qwen_validation(monkeypatch):
    from qwen_asr.inference.utils import SUPPORTED_LANGUAGES, normalize_language_name, validate_language

    codes = config_manager.SUPPORTED_SOURCE_LANGUAGES
    assert len(set(codes)) == len(codes) == 100
    official = dict(zip(
        "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs tl fa el ro hu mk".split(),
        "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean Russian "
        "Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish Czech Filipino Persian "
        "Greek Romanian Hungarian Macedonian".split(), strict=True))
    assert set(official.values()) == set(SUPPORTED_LANGUAGES)
    received = []

    def recognize(audio, *, language):
        if language is not None:
            validate_language(normalize_language_name(language))
        received.append(language)
        return [SimpleNamespace(text="offline", language=language)]

    monkeypatch.setattr(qwen, "_USE_MLX", False)
    model = SimpleNamespace(transcribe=recognize)
    samples = np.zeros(160, dtype=np.float32)
    for code in (*codes, "auto"):
        assert qwen._qwen_transcribe(model, (samples, 16000), code, precise=True) == ("offline", []), code
        chunk = qwen._transcribe_chunk(model, "offline.wav", 0, .01, code, precise=True, audio_16k=samples)
        assert chunk["text"] == "offline" and received[-2:] == [official.get(code)] * 2, code


def test_gpu_repair_inherits_windows_account_access(gpu_pack, monkeypatch):
    """在创建目录的系统调用处模拟 Windows 的 Owner Rights，覆盖真正的解压和发布。"""
    data = runtime_paths.installed_data_dir()
    owner_rights = set()
    mkdir = os.mkdir

    def track(path, mode=0o777, **kwargs):
        mkdir(path, mode, **kwargs)
        if mode == 0o700 and Path(path).is_relative_to(data):
            owner_rights.add(Path(path))

    monkeypatch.setattr(os, "mkdir", track)
    monkeypatch.setattr(runtime_paths, "windows_path_is_private",
                        lambda path: path not in owner_rights and not owner_rights.intersection(path.parents))
    target = gpu_pack / "site-packages/torch/lib/second.dll"
    target.unlink()
    state = run_repair()
    assert state["phase"] == "ready", state["failures"]
    assert target.read_bytes() == b"second" and not owner_rights
    assert not list(gpu_pack.parent.rglob(".repair-*"))


@pytest.mark.parametrize("shared_damage", [False, True])
def test_switch_to_installed_whisper_rechecks_only_its_failure(installed, monkeypatch, shared_damage):
    config_manager.save_config({"model": "large-v3"})
    folders = put_models()
    if shared_damage:
        bit_rot(folders["qwen_asr"] / "weights.bin")
    config_manager.save_config({"model": "large-v2"})
    monkeypatch.setattr(prepare, "_repair_model_files", Mock(side_effect=OSError("离线下载失败")))
    old = run_repair()
    assert old["lamps"]["speech_recognition"]["state"] == "failed"
    config_manager.save_config({"model": "large-v3"})
    selected = prepare.get_prepare_status()
    assert selected["models"]["whisper"]["ready"]
    assert selected["lamps"]["speech_recognition"]["state"] == "ready"
    assert selected["required_ready"] is (not shared_damage)
    assert {issue["key"] for issue in selected["issues"]} == ({"qwen_asr"} if shared_damage else set())
    environment = env_check.check_all()
    expected = "repair" if shared_damage else None
    assert prepare.get_prepare_action(environment) == expected
    environment["whisper"].update(models=["large-v3"], model_ready=False, installed=False, ready=False)
    assert prepare.get_prepare_action(environment) == expected
    # 刚切换时，首页仍可能拿着旧型号的状态，以及列有新型号的上次开机检查结果。
    script = _function_source("envNeedsPrepare") + """
const State={settings:{model:'large-v3'}};
const latestEnvStatus={whisper:{installed:false,model_ready:false,installed_pkg:true,
  runtime_ready:true,models:['large-v3']},ffmpeg:{installed:true}};
const modelDownloads={prepare:OLD,'large-v3':{downloaded:true}};
console.log(JSON.stringify(envNeedsPrepare()));
"""
    assert _run_node(script.replace("OLD", json.dumps(old))) is shared_damage
    config_manager.save_config({"model": "large-v2"})
    assert prepare.get_prepare_status()["lamps"]["speech_recognition"]["state"] == "failed"


@pytest.fixture
def failed_save(job, monkeypatch):
    job.language, job.speech = "en", "A recorded sentence."
    with monkeypatch.context() as fail:
        fail.setattr(worker, "_step_subtitle", Mock(side_effect=OSError(errno.ENOSPC, "disk full")))
        kind, event = job.run(outputMode="txt", source_language="auto")
    assert kind == "error" and event["recovery_actions"] == ["rebuild"]
    meta_file = job.folder / "meta.json"
    meta = json.loads(meta_file.read_text())
    main._sync_current_job_message(job.folder.name, meta, {"type": kind, **event})
    monkeypatch.setattr(main, "_require_license", lambda: None)
    started = Mock()
    monkeypatch.setattr(main.worker_manager, "start", started)
    client = TestClient(main.app, base_url="http://localhost")
    route = "/api/jobs/" + job.folder.name
    return SimpleNamespace(job=job, meta=json.loads(meta_file.read_text()), meta_file=meta_file,
                           transcript=job.cache / "transcript.json", route=route, client=client, started=started)


def _actions(case):
    response = case.client.get(case.route)
    assert response.is_success, response.text
    return response.json()["state"]["actions"]["recovery_actions"]


@pytest.mark.parametrize(("operation", "error"), [("read", PermissionError(errno.EACCES, "denied")),
                                                  ("stat", OSError(errno.EBUSY, "in use")),
                                                  ("parent", PermissionError(errno.EACCES, "denied"))])
def test_unreadable_transcript_cannot_authorize_retranscription(failed_save, monkeypatch, operation, error):
    case = failed_save
    original = case.transcript.read_bytes()
    obj, name = {"read": (Path, "read_text"), "stat": (os, "lstat"), "parent": (Path, "is_symlink")}[operation]
    target = case.transcript.parent if operation == "parent" else case.transcript
    real = getattr(obj, name)

    def blocked(path, *args, **kwargs):
        if Path(path) == target:
            raise error
        return real(path, *args, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(obj, name, blocked)
        assert _actions(case) == ["inspect_files"]
        rejected = case.client.post(case.route + "/resume", json={"action": "retranscribe"})
        assert rejected.status_code == 409
    assert _actions(case) == ["rebuild"]
    case.started.assert_not_called()
    assert case.transcript.read_bytes() == original


def test_no_transcript_and_no_source_asks_to_locate_source(failed_save):
    case = failed_save
    case.transcript.unlink()
    assert _actions(case) == ["retranscribe"]
    Path(case.meta["source_path"]).unlink()
    assert _actions(case) == ["locate_source"]
    assert case.client.post(case.route + "/resume", json={"action": "retranscribe"}).status_code == 409
    case.started.assert_not_called()


@pytest.mark.parametrize("binding", ["download", "run", "record"])
def test_link_job_project_uses_content_or_same_run_after_download(failed_save, binding):
    case = failed_save
    data = case.meta
    url = "https://example.invalid/material"
    content_hash = data["file_hash"]
    data["file_hash"] = hashlib.sha256(url.encode()).hexdigest()
    data["config"]["source_url"] = url
    if binding == "record":
        data["record_project_source"] = content_hash
    case.meta_file.write_text(json.dumps(data))
    main.JOBS.clear()
    case.transcript.unlink()
    run = data["run_id"] if binding == "run" else "d" * 32
    assert project_archive.save_project(case.job.folder.name, run, content_hash,
                                        [_segment(0, 0., 1., "Recorded.")], lambda: True)
    if binding != "download":
        Path(data["source_path"]).unlink()
    assert _actions(case) == ["inspect_files"]
    assert case.client.post(case.route + "/resume", json={"action": "retranscribe"}).status_code == 409
    case.started.assert_not_called()
    if binding == "download":
        archive = project_archive.project_path(case.job.folder.name)
        changed = dict(json.loads(archive.read_text()), source_sha256="0" * 64)
        archive.write_text(json.dumps(changed))
        assert _actions(case) == ["retranscribe"]


@pytest.mark.parametrize("partial", [False, True])
def test_replaced_local_source_blocks_rebuild_until_original_returns(failed_save, partial):
    case = failed_save
    source = Path(case.meta["source_path"])
    original = source.read_bytes()
    before = source.stat()
    source.write_bytes(b"x" * len(original))
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    if partial:
        fields = output_artifacts.save_recovery_fields(case.job.folder, case.meta, "mux", None, {"mux": {}})
        assert fields["recovery_actions"] == ["locate_source"]
        assert fields["missing_outputs"] == ["srt"]
    else:
        assert _actions(case) == ["locate_source"]
        rejected = case.client.post(case.route + "/resume", json={"action": "rebuild"})
        assert rejected.status_code == 409 and "原片" in rejected.json()["error"]
        case.started.assert_not_called()
    source.write_bytes(original)
    assert _actions(case) == ["rebuild"]


def _timed_words(tokens):
    return [dict(text=word, start=i / 20, end=(i + 1) / 20) for i, word in enumerate(tokens)]


def test_filtered_words_stay_out_of_delivered_txt_and_project(job, monkeypatch):
    words = _timed_words(["Hello,"] + ["Sam"] * 30 + ["world!"])
    groups = [words[:12], words[12:27], words[27:]]
    parts = [transcriber_v2._words_to_segment(group, i, " ") for i, group in enumerate(groups)]
    parts.append(_segment(3, 1.7, 2., "Thanks."))
    parts[-1].words[0]["text"] = "Thanks"  # 未受影响的识别段保留段上的标点。
    # Whisper 边界兜底可留下无词段，也可把它的段文字并入相邻有词段。
    parts.append(worker.Segment(4, 2., 2.2, "Sam Sam"))
    ending = _segment(5, 2.2, 2.5, "Bye.")
    ending.text = "Sam Sam Bye."
    parts.append(ending)
    receipt = transcription_envelope_from_segments(worker, parts, language="en")
    monkeypatch.setattr(worker, "transcribe_v2", lambda *a, **kw: receipt)
    kind, event = job.run(outputMode="txt")
    assert kind == "done", event
    # 摘除卡住的整串后留下 1.5 秒空隙，沿用 TXT 的自然分段。
    assert (job.saved / "訪談.txt").read_text() == "Hello,\n\nworld! Thanks. Bye.\n"
    rows = json.loads(project_archive.project_path(job.folder.name).read_text())["sentences"]
    assert [row["text"] for row in rows] == ["Hello,", "world!", "Thanks.", "Bye."]
    assert rows[1]["start"] == words[-1]["start"]
    raw = json.loads((job.cache / "transcript.json").read_text())
    assert sum(w["text"] == "Sam" for w in raw["receipt"]["source_words"]) == 30


def test_korean_spaces_survive_assembly_source_check_and_txt(job, monkeypatch):
    words = _timed_words("문을 닫고 먼저 나가요.".split())
    words[2]["start"], words[2]["end"] = .7, .8
    words[3]["start"], words[3]["end"] = .8, .9
    segments = transcriber_v2._assemble_qwen_primary(words, [], "ko")
    speech = "문을 닫고 먼저 나가요."
    assert [seg.text for seg in segments] == ["문을 닫고", "먼저 나가요."]
    assert transcriber_v2._delivery_source_text(segments, "ko") == speech
    assert qwen._join_segment_texts(words, "ko") == speech
    envelope = transcription_envelope_from_segments(worker, segments, engine="qwen", language="ko")
    monkeypatch.setattr(worker, "transcribe_v2", lambda *a, **kw: envelope)
    kind, event = job.run(outputMode="txt")
    assert kind == "done", event
    assert (job.saved / "訪談.txt").read_text() == speech + "\n"


def test_korean_txt_from_old_qwen_segments_keeps_timed_word_boundaries(job, monkeypatch):
    words = _timed_words("문을 닫고 먼저 나가요.".split())
    old = transcriber_v2._words_to_segment(words, 0, "")
    envelope = transcription_envelope_from_segments(worker, [old], engine="qwen", language="ko")
    monkeypatch.setattr(worker, "transcribe_v2", lambda *a, **kw: envelope)
    assert job.run(outputMode="txt")[0] == "done"
    cached = json.loads((job.cache / "transcript.json").read_text())
    assert cached["segments"][0]["text"] == "문을닫고먼저나가요."
    monkeypatch.setattr(worker, "transcribe_v2", lambda *a, **kw: pytest.fail("应复用原听写稿"))
    kind, event = job.run(outputMode="txt")
    assert kind == "done", event
    assert Path(event["result_txt"]).read_text() == "문을 닫고 먼저 나가요.\n"


def test_txt_late_progress_stays_on_organizing(job):
    kind, event = job.run(outputMode="txt")
    assert kind == "done", event
    indices = []
    for kind, message in job.events:
        if kind == "progress" and message.get("stage") == "transcribe" and message.get("percent") in (33, 34, 35):
            fields = main._running_fields_from_message(message)
            state = job_state.build_public_task_state(dict(fields, status="running", config={"outputMode": "txt"}))
            indices.append((message["percent"], state["stage_index"]))
    assert indices == [(33, 2), (34, 2), (35, 2)]


_HOME = r"""
const assert=require('node:assert/strict'), {chromium}=require('playwright');
const [base,scenario,chrome,original]=process.argv.slice(2);
(async()=>{
  const browser=await chromium.launch({headless:true,...(chrome?{executablePath:chrome}:{})});
  try{
    const ctx=await browser.newContext(), errors=[];
    const newPage=async()=>{
      const tab=await ctx.newPage();
      tab.on('pageerror',e=>errors.push(e.message));tab.setDefaultTimeout(6000);
      return tab;
    };
    let page=await newPage();
    await ctx.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
    const config=async()=>(await ctx.request.get(base+'/api/config')).json();
    const prefs=async values=>assert.ok((await ctx.request.post(base+'/api/preferences',{data:values})).ok());
    const choose=async(button,value)=>{
      await page.locator(button).click();
      await page.locator('#homeOptions [data-value="'+value+'"]').click();
    };
    if(scenario.startsWith('cold')){
      await prefs({source_language:'ja',outputMode:'burn'});
      await ctx.addInitScript(port=>{
        window.connected=false;
        window.__TAURI_INTERNALS__={invoke:async cmd=>cmd==='desktop_backend_status'?
          [window.connected?port:0,'stage-four-offline','','']:{phase:'disabled'}};
      },Number(new URL(base).port));
      await page.goto(base);
      const selectFile=()=>page.locator('#fileInput').setInputFiles({
        name:'offline.mp4',mimeType:'video/mp4',buffer:Buffer.from('offline')});
      await selectFile();
      if(scenario==='cold-inflight'){
        await page.evaluate(()=>window.connected=true);
        await page.waitForFunction(()=>startupPhase==='ready');
        // 写入请求已离开页面，但还没有到达后台，就像此时关闭窗口。
        await page.route('**/api/preferences',r=>{});
      }
      const writing=scenario==='cold-inflight'?page.waitForRequest('**/api/preferences'):null;
      await choose('#langBtn','ko');await choose('#outputBtn','txt');
      if(writing)await writing;
      await page.locator('#autoBtn').click();
      assert.equal((await config()).source_language,'ja');
      if(scenario==='cold-reopen'){
        await page.close();page=await newPage();await page.goto(base);
      }else{
        await page.reload();await page.unroute('**/api/preferences');
      }
      await selectFile();
      assert.equal(await page.locator('#languageName').innerText(),'韩语');
      assert.match(await page.locator('#startBtn').innerText(),/TXT/);
      const synced=page.waitForResponse(r=>r.url().endsWith('/api/preferences')&&r.ok());
      await page.evaluate(()=>window.connected=true);await synced;
      assert.deepEqual([(await config()).source_language,(await config()).outputMode],['ko','txt']);
      // 已落盘的队列必须清掉。下次打开要接受磁盘上随后手选的新值。
      await page.waitForFunction(()=>!State.pendingPreferences);
      await prefs({source_language:'fr',outputMode:'srt'});
      await page.reload();await page.evaluate(()=>window.connected=true);
      await page.waitForFunction(()=>startupPhase==='ready');
      assert.deepEqual(await page.evaluate(()=>[selectedLanguage(),effectiveOutputMode()]),['fr','srt']);
    }else if(scenario==='recovery'){
      await page.addInitScript(()=>localStorage.setItem('activeJobs','["rebuild"]'));
      await page.route('**/api/active-jobs',r=>r.fulfill({json:{jobs:[]}}));
      await page.goto(base);await page.waitForFunction(()=>startupPhase==='ready');
      const card=page.locator('#err-rebuild'), rebuild=card.getByRole('button',{name:'继续整理文稿'});
      await rebuild.waitFor();
      require('node:fs').writeFileSync(original,'same name, different content');
      const rejected=page.waitForResponse(r=>r.url().endsWith('/jobs/rebuild/resume'));
      await rebuild.click();assert.equal((await rejected).status(),409);
      await card.getByText(/请重新选择原片/).first().waitFor();
      assert.equal(await rebuild.count(),0);
    }else{
      await page.route('**/api/active-jobs',r=>r.fulfill({json:{jobs:[]}}));
      await page.route('**/api/llm-models',r=>r.fulfill({json:{models:[{id:'offline'}]}}));
      await page.route('**/api/llm-test',r=>r.fulfill({json:{ok:true}}));
      await page.goto(base);await page.waitForFunction(()=>startupPhase==='ready');
      const live={job_id:'fill_key',status:'running',revision:1,run_id:'a'.repeat(32),phase:'transcribe',
        output_mode:'srt',recognized_language:'ko',result:{},actions:{}};
      await page.evaluate(state=>{
        addJobCard(state.job_id,'现场.mp4',{outputMode:'srt'});
        setScene('processing');lockUI();settingsLocked=true;applyTaskState(state.job_id,state);
      },live);
      await page.locator('#key-fill_key button').click();
      let resumes=[];
      page.on('request',r=>{if(r.url().endsWith('/resume'))resumes.push([new URL(r.url()).pathname,r.postDataJSON()])});
      if(scenario==='waiting'){
        const current=await (await ctx.request.get(base+'/api/jobs/fill_key')).json();
        assert.equal(current.state.result.failure_kind,'no_key');
        await page.evaluate(state=>applyTaskState(state.job_id,state),current.state);
      }else{
        await page.route('**/api/jobs/fill_key*',r=>r.fulfill({json:{state:live}}));
      }
      await page.locator('#apiPlatform').selectOption('deepseek');
      await page.locator('#apiKeyInput').fill('offline-key');await page.locator('#apiKeyInput').press('Tab');
      await page.locator('#apiModel').waitFor({state:'visible'});
      const completed=page.waitForResponse(r=>scenario==='waiting'?r.url().endsWith('/fill_key/resume'):
        r.request().method()==='GET'&&new URL(r.url()).pathname.endsWith('/jobs/fill_key'));
      await page.locator('#apiAddBtn').click();
      const reply=await completed;
      assert.ok(reply.ok(),await reply.text());
      await page.waitForFunction(()=>pendingKeyResume===null);
      assert.equal(await page.locator('#settingsDrawer').evaluate(el=>el.classList.contains('open')),
                   scenario==='running');
      assert.deepEqual((await config()).apiKeys.map(k=>k.key),['offline-key']);
      assert.deepEqual(resumes,scenario==='waiting'?[['/api/jobs/fill_key/resume',{action:'fill_key'}]]:[]);
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


@pytest.mark.parametrize("scenario", ["cold-reopen", "cold-inflight", "waiting", "running", "recovery"])
def test_home_reload_and_key_drawer(browser_backend, scenario):
    home, port = browser_backend
    original = ""
    if scenario == "recovery":
        original = str(next(home.rglob("jobs/rebuild/原片<文字>.mp4")))
    chrome = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium")
    if not chrome and sys.platform == "darwin":
        app = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        chrome = str(app) if app.is_file() else None
    node_path = os.pathsep.join(filter(None, [os.environ.get("NODE_PATH"),
                                str(Path.home() / ".agents/skills/gstack/node_modules")]))
    process = subprocess.run(["node", "-", f"http://127.0.0.1:{port}", scenario, chrome or "", original],
                             input=_HOME, cwd=V3, env={**os.environ, "NODE_PATH": node_path},
                             text=True, capture_output=True, timeout=45)
    assert process.returncode == 0, process.stdout + process.stderr
