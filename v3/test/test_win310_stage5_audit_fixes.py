"""阶段五终审。用合成素材、隔离配置和正式首页复现七条用户路径。"""
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import config_manager, job_state, main, runtime_paths, transcriber_v2, worker
from backend.core import extractor, hardware_detector, whisper_runner
from test import OFFLINE_API_KEYS
from test.test_d1b_frontend import _function_source, _run_node
from test.test_p562_export import _finish_started_worker, _job_with_bound_rows
from test.test_win310_s2 import draft, read, resume, write
from test.test_win310_stage4_frontend_ui import V3, browser_backend


@pytest.mark.parametrize("old_error", ["invalid_export_material", "unconfirmed_output"])
def test_legacy_card_can_save_verified_translations_to_another_folder(tmp_path, monkeypatch, old_error):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False, translated=True)
    meta = read(job / "meta.json")
    meta.update(failure_kind=old_error, partial_resume_action=None)
    write(job / "meta.json", meta)
    monkeypatch.setattr(main, "_require_license", lambda: None)
    client = TestClient(main.app, base_url="http://localhost")
    route = f"/api/jobs/{job.name}"
    actions = client.get(route).json()["state"]["actions"]
    assert actions["recovery_actions"] == ["change_save_location"]
    payload = {"action": "change_save_location", "savePath": str(tmp_path / "新位置")}
    response = client.post(route + "/resume", json=payload)
    assert response.status_code == 200, response.text
    assert actions["can_resume"] and started[-1][3]["_export_only"]
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "done"
    saved = (tmp_path / "新位置/clip.srt").read_text()
    assert "你好。" in saved and "再见。" in saved


def test_changed_legacy_rows_cannot_reuse_the_card_action(tmp_path, monkeypatch):
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, source_exists=False, translated=True)
    meta = read(job / "meta.json")
    write(job / "meta.json", dict(meta, failure_kind="unconfirmed_output", partial_resume_action=None,
                                  resume_action="save", assets=["translated_rows"]))
    snapshot = job / "cache" / meta["file_hash"][:12] / ".snapshot.json"
    data = read(snapshot)
    data["items"]["1"] = "已修改"
    write(snapshot, data)
    monkeypatch.setattr(main, "_require_license", lambda: None)
    client = TestClient(main.app, base_url="http://localhost")
    response = client.post(f"/api/jobs/{job.name}/resume", json={"action": "change_save_location"})
    assert response.status_code == 409 and not started


def test_keyless_redrop_matches_real_finished_srt_by_material_and_settings(tmp_path, monkeypatch):
    load_disk_config = config_manager.load_config
    job, started = _job_with_bound_rows(tmp_path, monkeypatch, translated=True)
    monkeypatch.setattr(config_manager, "load_config", load_disk_config)
    client = TestClient(main.app, base_url="http://localhost")
    assert client.post("/api/config", json={"apiKeys": OFFLINE_API_KEYS}).is_success
    assert client.get("/api/config").json()["apiKeys"] == OFFLINE_API_KEYS
    meta = read(job / "meta.json")
    cfg = dict(meta["config"], source_language="en")
    write(job / "meta.json", dict(meta, config=cfg))
    checkpoint = job / "cache" / meta["file_hash"][:12] / "checkpoint.json"
    write(checkpoint, dict(read(checkpoint), meta=cfg))
    monkeypatch.setattr(main, "_require_license", lambda: None)
    assert main.resume_job(job.name, {})["ok"]
    assert _finish_started_worker(job, started, monkeypatch)["type"] == "done"
    assert client.post("/api/config", json={"apiKeys": []}).is_success
    assert client.get("/api/config").json()["apiKeys"] == []
    source = Path(meta["source_path"])
    original = (tmp_path / "out/clip.srt").read_bytes()
    before = set(tmp_path.iterdir())
    for same, upload in ((True, False), (True, True), (False, False), (False, True)):
        settings = dict(cfg, source_language="en" if same else "ja")
        if upload:
            response = client.post("/api/match-job", data={"config": json.dumps(settings)},
                                   files={"file": ("重拖.mp4", source.read_bytes(), "video/mp4")})
        else:
            response = client.post("/api/match-job", json={"local_path": str(source), "config": settings})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["found"] is same
        if same:
            assert result["job_id"] == job.name and result["state"]["status"] == "done"
    assert len(started) == 1 and set(tmp_path.iterdir()) == before
    assert (tmp_path / "out/clip.srt").read_bytes() == original


def test_unmatched_upload_leaves_no_installation_job_or_media(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: tmp_path)
    monkeypatch.setattr(runtime_paths, "windows_path_is_private", lambda _: True)
    monkeypatch.setattr(main, "JOBS_DIR", jobs)
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {})
    monkeypatch.setattr(main, "_require_license", lambda: None)
    client = TestClient(main.app, base_url="http://localhost")
    response = client.post("/api/match-job", data={"config": '{"outputMode":"srt","source_language":"en"}'},
                           files={"file": ("离线素材.mp4", b"offline", "video/mp4")})
    assert response.json() == {"found": False}
    assert list(jobs.iterdir()) == []


@pytest.mark.parametrize("failure_site", ["project", "meta"])
def test_failed_record_repair_logs_the_same_verified_delivery(draft, monkeypatch, failure_site):
    d = draft
    with monkeypatch.context() as failed:
        failed.setattr(worker, "save_project", Mock(side_effect=PermissionError(13, "offline")))
        assert resume(d, failed)["type"] == "error"
    (d.job / ".exports" / d.run / d.txt.name).unlink()
    d.txt.unlink()
    main.JOBS.clear()
    client = TestClient(main.app, base_url="http://localhost")
    route = f"/api/jobs/{d.job.name}"
    state = client.get(route).json()["state"]
    assert state["actions"]["recovery_actions"] == ["repair_record"]
    saved = d.output / d.txt.name
    original = saved.read_bytes(), saved.stat().st_mtime_ns
    target = "backend.project_archive.save_project" if failure_site == "project" else "backend.main._write_json_atomic"
    monkeypatch.setattr(target, Mock(side_effect=OSError(28, "disk full")))
    response = client.post(route + "/resume", json={"action": "repair_record"})
    assert response.status_code == 500 and "成品仍在" in response.json()["error"]
    facts = [json.loads(line.split("save_failure ", 1)[1]) for line in (d.logs / "debug.log").read_text().splitlines()
             if "save_failure {" in line]
    fact, = [item for item in facts if item["step"] == "补写交付记录"]
    assert fact["run_id"] == state["run_id"] == read(d.job / "meta.json")["run_id"]
    assert fact["recovery_actions"] == ["repair_record"] and fact["missing_outputs"] == []
    assert "txt" in fact["assets"] and fact["errno"] == 28
    assert response.json()["error"] == fact["message"]
    assert fact["message"] in (d.logs / "user.log").read_text().splitlines()[-1]
    assert (saved.read_bytes(), saved.stat().st_mtime_ns) == original


def test_locked_language_is_public_before_the_first_recognition_model_loads(tmp_path, monkeypatch):
    decision = whisper_runner.resolve_language_decision(
        [whisper_runner.LanguageSample(0, "de", {"de": 0.9})], backend="faster")
    monkeypatch.setattr(hardware_detector, "detect_hardware", lambda: {"ram_gb": 16})
    monkeypatch.setattr(extractor, "get_video_duration", lambda _: 9.)
    monkeypatch.setattr(transcriber_v2, "sample_language_multipoint", lambda *a: decision)
    events = []
    monkeypatch.setattr(worker, "emit", lambda kind, **fields: events.append({"type": kind, **fields}))

    class ModelLoadBoundary(Exception):
        pass

    def at_model_load(_audio, locked, *_args):
        assert locked == decision
        assert events[0]["transcription_phase"] == "detecting_language"
        state = job_state.build_public_task_state(dict(
            main._running_fields_from_message(events[-1]), status="running",
            config={"outputMode": "srt", "source_language": "auto"}))
        assert state["recognized_language"] == "de"
        assert state["current_action"] == "正在加载听写模型"
        hint = _run_node(_function_source("setJobProgress") + """
const span={},button={},key={hidden:true,querySelector:s=>s==='button'?button:span};
const $=id=>id==='key-test'?key:null, hasTranslationKey=()=>false, languageName=()=>'德语';
const updateMilestones=()=>{},opened=[],openSettingsDrawer=s=>opened.push(s),openKeyGuide=()=>opened.push('guide');
setJobProgress('test',""" + json.dumps(state) + """);
if(!key.hidden)button.onclick();
console.log(JSON.stringify({visible:!key.hidden,opened}));
""")
        assert hint == {"visible": True, "opened": ["api", "guide"]}
        raise ModelLoadBoundary

    monkeypatch.setattr(transcriber_v2, "_run_standard_language_router", at_model_load)
    with pytest.raises(ModelLoadBoundary):
        worker._step_transcribe("start", "合成.wav", tmp_path / "transcript.json", "large-v2", "standard",
                                tmp_path, {"source_language": "auto", "outputMode": "srt"}, None)


def test_material_selection_log_accepts_only_an_event_type_and_timestamp(caplog):
    client = TestClient(main.app, base_url="http://localhost")
    with caplog.at_level(logging.INFO, logger=main._log.name):
        endpoint = "/api/timing/material-selected"
        assert client.post(endpoint, json={"kind": "drop", "time_ms": 123456789}).status_code == 200
        assert client.post(endpoint, json={"kind": "/private/私人片名.mp4", "time_ms": 1}).status_code == 400
    lines = [r.getMessage() for r in caplog.records if r.name == main._log.name]
    assert lines == ["tm_perf material.selected kind=drop time_ms=123456789"]


_BROWSER = r"""
const assert=require('node:assert/strict'), {chromium}=require('playwright');
const {base,scenario,chrome}=JSON.parse(process.env.AUDIT_UI);
(async()=>{
  const browser=await chromium.launch({headless:true,...(chrome?{executablePath:chrome}:{})});
  try{
    const ctx=await browser.newContext();
    await ctx.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
    const page=await ctx.newPage(), requests=[], errors=[];
    page.setDefaultTimeout(6000);
    page.on('pageerror',error=>errors.push(error.message));
    page.on('request',r=>{if(r.method()==='POST')requests.push(new URL(r.url()).pathname)});
    await page.route('**/api/llm-models',r=>r.fulfill({json:{models:[{id:'offline'}]}}));
    await page.route('**/api/llm-test',r=>r.fulfill({json:{ok:true}}));
    const config=async()=>(await ctx.request.get(base+'/api/config')).json();
    const post=async(path,json)=>assert.ok((await ctx.request.post(base+path,{data:json})).ok());
    const ready=()=>page.waitForFunction(()=>startupPhase==='ready');
    const selectFile=()=>page.locator('#fileInput').setInputFiles({
      name:'私人片名.mp4',mimeType:'video/mp4',buffer:Buffer.from('stage-five')});

    if(scenario==='redrop'){
      const hits=[];
      // 本项测首页从真实文件控件出发选择的请求和卡片。磁盘匹配另由同文件的 HTTP 测试验证。
      await page.route('**/api/match-job',r=>{hits.push(r.request().method());return r.fulfill({json:{
        found:true,job_id:'old',state:{job_id:'old',status:'done',run_id:'old-run',revision:3,
          result:{output_ready:true,delivery_status:'delivered'},actions:{}},details:{config:{outputMode:'srt'}}
      }})});
      await post('/api/preferences',{source_language:'en',outputMode:'srt'});
      await page.goto(base);await ready();await selectFile();
      await page.locator('#startBtn').click();
      await page.waitForFunction(()=>document.querySelector('#card-old')||document.querySelector('#infoModalOverlay.active'));
      assert.deepEqual(hits,['POST']);assert.equal(await page.locator('#card-old').count(),1);
      assert.ok(!requests.includes('/api/jobs')&&!requests.some(p=>p.includes('llm-')));
    }
    if(scenario==='cold'||scenario==='cold-retry'){
      await post('/api/preferences',{source_language:'ja',outputMode:'burn'});
      let rejectWrite=scenario==='cold-retry';
      await page.route('**/api/preferences',r=>rejectWrite?r.fulfill({status:503,json:{}}):r.continue());
      await page.addInitScript(port=>{
        window.connected=false;
        window.__TAURI_INTERNALS__={invoke:async cmd=>cmd==='desktop_backend_status'?
          [window.connected?port:0,'stage-four-offline','','']:{phase:'disabled'}};
      },Number(new URL(base).port));
      await page.goto(base);await selectFile();
      const choose=async(button,value)=>{
        await page.locator(button).click();await page.locator('#homeOptions [data-value="'+value+'"]').click();
      };
      await choose('#langBtn','ru');await choose('#langBtn','en');await choose('#outputBtn','txt');
      assert.equal((await config()).source_language,'ja');
      assert.equal(await page.locator('#languageName').innerText(),'英语');
      const written=page.waitForResponse(r=>r.url().endsWith('/api/preferences')&&r.ok());
      const rejected=rejectWrite?page.waitForResponse(r=>r.url().endsWith('/api/preferences')&&r.status()===503):null;
      await page.evaluate(()=>window.connected=true);await ready();
      if(rejected){
        await rejected;
        assert.equal((await config()).source_language,'ja');
        rejectWrite=false;
      }
      await written;
      const saved=await config();
      assert.equal(saved.source_language,'en');assert.equal(saved.outputMode,'txt');
      assert.ok(requests.includes('/api/preferences'));
      await page.reload();await page.evaluate(()=>window.connected=true);await ready();await selectFile();
      assert.deepEqual(await page.evaluate(()=>[selectedLanguage(),effectiveOutputMode()]),['en','txt']);
    }
    if(scenario==='locked'){
      const account={platform:'deepseek',key:'offline-existing',model:'original-model',name:'原账号'};
      await post('/api/config',{...(await config()),apiKeys:[account]});
      await page.goto(base);await ready();await selectFile();
      await page.evaluate(()=>{openSettingsDrawer('api');editKey(0);closeSettingsDrawer()});
      await page.locator('#startBtn').click();await page.waitForFunction(()=>settingsLocked);
      await page.evaluate(()=>openSettingsDrawer('api'));
      assert.ok(await page.locator('#apiKeyList').evaluate(el=>el.inert));
      const outcome=await page.evaluate(()=>{
        editKey(0);
        const index=_editingKeyIdx;
        document.getElementById('apiPlatform').value='deepseek';
        document.getElementById('apiKeyInput').value='offline-existing';
        document.getElementById('apiModelName').value='覆盖原型号';
        document.getElementById('apiAddBtn').dispatchEvent(new Event('click'));
        return {index,keys:State.settings.apiKeys};
      });
      assert.equal(outcome.index,-1);assert.deepEqual(outcome.keys,[account]);
      assert.deepEqual((await config()).apiKeys,[account]);assert.ok(!requests.includes('/api/config'));
    }
    if(scenario==='fill'){
      await page.goto(base);await ready();await selectFile();
      await page.locator('#autoBtn').click();await page.locator('#startBtn').click();
      await page.waitForFunction(()=>settingsLocked);
      await page.evaluate(()=>openSettingsDrawer('api'));
      assert.equal(await page.locator('#apiRow').evaluate(el=>el.inert),false);
      await page.locator('#apiPlatform').selectOption('deepseek');
      await page.locator('#apiKeyInput').fill('stage-five-offline');
      await page.locator('#apiKeyInput').press('Tab');await page.locator('#apiModel').waitFor({state:'visible'});
      const saved=page.waitForResponse(r=>r.url().endsWith('/api/config')&&r.request().method()==='POST'&&r.ok());
      await page.locator('#apiAddBtn').click();await saved;
      await page.waitForFunction(()=>document.getElementById('apiRow').inert);
      assert.deepEqual((await config()).apiKeys.map(k=>k.key),['stage-five-offline']);
    }
    if(scenario==='native-selection'){
      await page.addInitScript(()=>{
        window.marks=[];window.nextFile=null;
        window.__TAURI_INTERNALS__={invoke:async(cmd,args)=>{
          if(cmd==='desktop_backend_status')return [0,'','',''];
          if(cmd==='desktop_pick_video')return window.nextFile;
          if(cmd==='desktop_material_selected')window.marks.push(args);
          return {phase:'disabled'};
        }};
        window.__TAURI__={event:{listen:async(name,fn)=>{if(name==='tauri://drag-drop')window.dropMedia=fn}}};
      });
      await page.goto(base);
      const from=Date.now();
      await page.locator('#dz').click(); // 取消选择。
      await page.evaluate(()=>window.nextFile='/private/私人片名.mp4');
      await page.locator('#dz').click();
      await page.locator('#videoBox').waitFor({state:'visible'});
      await page.locator('#videoBox').evaluate(el=>{
        const box=el.getBoundingClientRect(), x=box.x+box.width/2, y=box.y+box.height/2;
        if(!el.contains(document.elementFromPoint(x,y)))throw new Error('落点不在视频框内');
        const scale=/Macintosh/i.test(navigator.userAgent)?1:window.devicePixelRatio;
        window.dropMedia({payload:{position:{x:x*scale,y:y*scale},paths:['/private/另一份.mp4']}});
      });
      await page.locator('#videoChangeBtn').click();
      await page.locator('#urlInput').fill('https://example.invalid/不要记录');
      await page.locator('#urlInput').press('Enter');
      const marks=await page.evaluate(()=>window.marks);
      assert.deepEqual(marks.map(e=>e.kind),['file','drop','link']);
      for(const e of marks){
        assert.deepEqual(Object.keys(e).sort(),['kind','timeMs']);
        assert.ok(e.timeMs>=from&&e.timeMs<=Date.now());
      }
      assert.ok(!requests.includes('/api/jobs'));
    }
    if(scenario==='selection'){
      const events=[];
      await page.route('**/api/timing/material-selected',async r=>{
        events.push(r.request().postDataJSON());await r.continue();
      });
      await page.goto(base);await ready();
      const from=Date.now();
      const recorded=Promise.all(['file','drop','link'].map(kind=>page.waitForResponse(
        r=>r.url().endsWith('/api/timing/material-selected')&&r.ok()&&r.request().postDataJSON().kind===kind)));
      await page.locator('#fileInput').setInputFiles({name:'忽略.srt',mimeType:'text/plain',buffer:Buffer.from('x')});
      await selectFile();
      await page.locator('#videoBox').evaluate(el=>{
        const dataTransfer=new DataTransfer();dataTransfer.items.add(new File(['x'],'机密.wav'));
        el.dispatchEvent(new DragEvent('drop',{dataTransfer,bubbles:true,cancelable:true}));
      });
      await page.locator('#videoChangeBtn').click();
      await page.locator('#urlInput').fill('https://example.invalid/私人链接');
      await page.locator('#urlInput').press('Tab');
      await recorded;
      assert.deepEqual(events.map(e=>e.kind),['file','drop','link']);
      for(const e of events){
        assert.deepEqual(Object.keys(e).sort(),['kind','time_ms']);
        assert.ok(Number.isInteger(e.time_ms)&&e.time_ms>=from&&e.time_ms<=Date.now());
      }
      assert.ok(!requests.includes('/api/jobs'));
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
"""


@pytest.mark.parametrize("scenario", ["redrop", "cold", "cold-retry", "locked", "fill", "selection", "native-selection"])
def test_home_user_actions_offline(browser_backend, scenario):
    _, port = browser_backend
    chrome = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium")
    installed = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not chrome and sys.platform == "darwin" and installed.is_file():
        chrome = str(installed)
    node_path = os.pathsep.join(filter(None, [os.environ.get("NODE_PATH"),
                                str(Path.home() / ".agents/skills/gstack/node_modules")]))
    env = dict(os.environ, NODE_PATH=node_path, AUDIT_UI=json.dumps({
        "base": f"http://127.0.0.1:{port}", "scenario": scenario, "chrome": chrome}))
    proc = subprocess.run(["node", "-"], input=_BROWSER, cwd=V3, env=env,
                          capture_output=True, text=True, timeout=50)
    assert proc.returncode == 0, proc.stdout + proc.stderr
