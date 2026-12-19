"""桌面首屏、启动自检和失联恢复的本地回归。"""
import json
import subprocess
import threading
from pathlib import Path

from fastapi.testclient import TestClient
from test.test_d1b_frontend import _function_source

_CHECKING = 'const envCheckingMarkup="检查中";\n' + _function_source("showEnvChecking") + "\n"
ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "frontend/index.html").read_text()
RUST = (ROOT / "src-tauri/src/main.rs").read_text()


def test_desktop_creates_one_local_window_before_spawning_backend():
    assert RUST.index("match claim_instance(") < RUST.index("tauri::Builder::default()")
    setup = RUST.rsplit(".setup(", 1)[1]
    assert 'WebviewUrl::App("index.html".into())' in setup
    assert setup.index(".build()?") < setup.index("launch_backend(")
    assert "wait_for_health" not in setup
    assert '"startup-error"' not in setup
    assert "window.unminimize()" in RUST and "window.set_focus()" in RUST


def test_health_responds_during_checks_and_reports_missing_components(monkeypatch, tmp_path):
    from backend import main

    checking = threading.Event()
    release = threading.Event()
    done = threading.Event()
    original = getattr(main, "_run_startup_checks", None)

    def checker():
        checking.set()
        if not release.wait(3):
            raise RuntimeError("检查超时")
        return {"ffmpeg": {"installed": False}, "ytdlp": {"ready": True}}

    def checks():
        try:
            original()
        finally:
            done.set()

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".video-subber").mkdir()
    monkeypatch.setattr(main, "LOG_DIR", tmp_path)
    monkeypatch.setattr(main, "check_all", checker)
    monkeypatch.setattr(main, "_scan_jobs_into_index", lambda: None)
    monkeypatch.setattr(main, "_cleanup_old_cache", lambda: None)
    monkeypatch.setattr(main.model_cache, "refresh_catalog", lambda: None)
    monkeypatch.setattr(main, "_run_startup_checks", checks, raising=False)
    with TestClient(main.app) as client:
        try:
            assert checking.wait(1)
            assert not release.is_set()
            assert client.get("/api/health").json()["startup"] == "checking"
        finally:
            release.set()
        assert done.wait(1)
        ready = client.get("/api/health?include_environment=true").json()
        assert ready["startup"] == "complete"
        assert ready["environment"]["ffmpeg"]["installed"] is False


def test_failed_local_gate_request_is_not_a_translation_failure():
    start = HTML.index("async function testGate()")
    end = HTML.index("function _gateMinShown", start)
    script = HTML[start:end] + """
const fetch=async()=>{throw new TypeError('Failed to fetch')};
const renderBackendUnreachable=()=>{};
testGate().then(value=>console.log(JSON.stringify(value)));
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["kind"] == "backend_unreachable"


def test_windows_drawer_uses_system_bold_and_preview_keeps_sarasa():
    assert '.windows-ui .settings-drawer' in HTML
    assert '"Microsoft YaHei UI"' in HTML
    assert '.style-preview-sub{' in HTML and 'font-family:"Sarasa UI SC",sans-serif' in HTML


def test_bounded_backend_log_uses_pipes_and_reports_exit():
    assert "backend-startup.log" in RUST and "STARTUP_LOG_LIMIT" in RUST
    assert ".stdout(Stdio::piped())" in RUST and ".stderr(Stdio::piped())" in RUST
    assert "后台已退出" in RUST


def test_restart_request_invalidates_old_desktop_credentials_synchronously():
    command = RUST.split("async fn restart_desktop_backend(", 1)[1].split("\n}", 1)[0]
    assert "process.request_restart();" in command


def test_desktop_health_bridge_does_not_open_local_config_to_null_origin(monkeypatch):
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from backend import main

    monkeypatch.setattr(main, "_DESKTOP_TOKEN", "session-token")
    app = FastAPI()
    app.add_api_route("/api/health", main.health)
    app.add_middleware(main._DesktopOriginGuard)
    app.add_middleware(CORSMiddleware, allow_origins=list(main._DESKTOP_ORIGINS),
                       allow_methods=["*"], allow_headers=["*"])
    client = TestClient(app)

    for origin in main._DESKTOP_ORIGINS:
        preflight = client.options("/api/health", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "x-tingmo-desktop",
        })
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == origin
        assert client.get("/api/health", headers={"Origin": origin}).status_code == 403
        response = client.get("/api/health", headers={
            "Origin": origin, "X-TingMo-Desktop": "session-token",
        })
        assert response.status_code == 200 and response.json()["desktop"] is True
    assert client.get("/api/health", headers={"X-TingMo-Desktop": "old-session"}).status_code == 403


def test_failed_self_check_still_has_online_health_and_keeps_traceback(monkeypatch, caplog):
    from backend import main

    def check():
        raise RuntimeError("自检异常样本")

    monkeypatch.setattr(main, "check_all", check)
    monkeypatch.setattr(main, "_startup_status", ("checking", None))
    main._run_startup_checks()
    health = main.health(include_environment=True)
    assert health["ok"] is True
    assert health["startup"] == "failed"
    assert "environment" not in health
    assert "Traceback" in caplog.text and "自检异常样本" in caplog.text


def test_startup_failure_retry_keeps_video_and_edits():
    wiring = HTML.split("// ============ Init ============", 1)[1].split("</script>", 1)[0]
    config = HTML.split("// ============ Config Persistence ============", 1)[1]
    config = config.split("// ============ Job ============", 1)[0]
    click = HTML.split("sbtn.addEventListener('click',", 1)[1].split("\n});", 1)[0] + "\n});"
    harness = r"""
const assert = require('node:assert/strict');
const entered = [], api = [], nodes = {}, toasts = [], timers = new Map();
let health = 'checking', failure = '', keyStore = '', n = 0;
const preexisting = {platform:'deepseek', key:'existing'};
const State = {videoFile:{name:'原片.mp4'}, settings:{model:'large-v2', apiKeys:[], outputMode:'burn', style:{size:72}}};
const localStorage = {getItem:()=>null,setItem:(k,v)=>{ keyStore=v; }};
const DEFAULT_SUBTITLE_FONT = 'Sarasa UI SC';
const $ = id => nodes[id] ||= {
  hidden:false, open:false, textContent:'', classList:{add(){}},
  addEventListener(){}, showModal(){this.open=true;}, close(){this.open=false;}
};
let click, _backendReachable;
const sbtn = {
  addEventListener:(e,h)=>{click=h;},
  toggleAttribute:(name,on)=>{sbtn.gray=on;},
  setAttribute:(name,value)=>{sbtn[name]=value;}
};
let desktopPort, desktopToken, desktopLogPath;
const desktopInvoke = async cmd => {
  if(cmd==='restart_desktop_backend'){health='checking';failure='';return;}
  return [8766, 'token', failure, '/Users/test/.video-subber/logs/backend-startup.log'];
};
const fetchWithTimeout = async (url,opts) => {
  api.push(url);
  if(url.startsWith('/api/health'))return {ok:true,json:async()=>({ok:true,desktop:true,version:'3.10',startup:health,environment:{}})};
  if(url==='/api/config'&&!opts.method)return {ok:true,json:async()=>({model:'large-v2',outputMode:'burn',apiKeys:[preexisting],style:{size:68,color:'white'}})};
  if(url==='/api/config')entered.push(JSON.parse(opts.body));
  return {ok:true,json:async()=>null};
};
const document={addEventListener(){}};
const startJob=()=>api.push('startJob');
const showToast=message=>toasts.push(message);
const setTimeout=fn=>{timers.set(++n,fn);return n;};
const clearTimeout=id=>timers.delete(id);
const syncUI=()=>{}, updateSavePathDisplay=()=>{}, loadActualOutputDirectory=()=>{}, renderEnv=()=>{};
const getSimulateParam=()=>'', envNeedsPrepare=()=>false, envRuntimeBlocked=()=>false;
const checkLicenseStatus=async()=>{}, fetchModelStatus=async()=>{}, restoreActiveJobsAtStartup=()=>{}, updateBackendLists=()=>{};
"""
    case = r"""
(async()=>{
  loadLocalConfig();
  setStartupPhase('starting');
  backendDeadline=Date.now()+30000;
  assert.equal(sbtn.gray,true);
  click();
  assert.match(toasts.at(-1), /听墨正在启动，可以先选视频/);
  State.settings.outputMode='srt';
  State.settings.style.size=48;
  await saveConfig();
  assert.equal(entered.length,0);
  assert.ok(!keyStore.includes('existing'));
  await pollStartup();
  click();
  assert.match(toasts.at(-1), /正在检查字幕功能/);
  assert.ok(!api.includes('startJob'));
  health='complete';
  await pollStartup();
  assert.equal(sbtn.gray,false);
  assert.equal(State.videoFile.name,'原片.mp4');
  assert.equal(State.settings.outputMode,'srt');
  assert.deepEqual(entered[0].style,{size:48,color:'white',font:'Sarasa UI SC'});
  assert.deepEqual(entered[0].apiKeys,[preexisting]);
  click();
  assert.equal(api.at(-1),'startJob');

  failure='后台已退出：exit status: 7';
  await pollStartup();
  assert.equal(sbtn.gray,true);
  assert.equal($('backendFailure').open,true);
  assert.equal($('backendFailureTitle').textContent,'处理服务已停止');
  assert.match($('backendFailureReason').textContent,/exit status: 7/);
  assert.match($('backendLogPath').textContent,/backend-startup.log$/);
  await retryBackend();
  health='complete';
  await pollStartup();
  assert.equal($('backendFailure').open,false);
  assert.equal(sbtn.gray,false);
  assert.equal(State.videoFile.name,'原片.mp4');
  assert.equal(State.settings.outputMode,'srt');
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    script = harness + _CHECKING + config + wiring + "sbtn.addEventListener('click'," + click + case
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_cuda_completion_waits_for_idle_and_only_checks_health_on_the_new_backend():
    bridge = HTML[HTML.index("const desktopInvoke="):HTML.index("// ============ State ============")]
    startup = HTML.split("// ============ Init ============", 1)[1].split(
        "document.addEventListener('DOMContentLoaded'", 1,
    )[0]
    harness = """
const assert=require('node:assert/strict');
const calls=[], healthRequests=[], modals=[], toasts=[], cleared=[];
const timers=new Map(), nodes={};
let timerId=0, busy=true, statuses=[], preparing=true, modalOpen=false, configNeedsSave=false;
let startupSettingsBaseline=null, _prepareBannerActive=false, _prepareFailure=null, _backendReachable=true;
let modelStatusRequest=0,modelDownloads={}, latestEnvStatus=null;
const env={cuda_component:{available:true,status:'restart_required',ready:true}};
const $=id=>nodes[id]??={textContent:'',style:{},classList:{add(){}},close(){modalOpen=false},showModal(){modalOpen=true}};
const sbtn={disabled:false,toggleAttribute(){},setAttribute(){}};
const setTimeout=fn=>{timers.set(++timerId,fn);return timerId};
const clearTimeout=id=>{timers.delete(id);cleared.push(id)};
const showToast=msg=>toasts.push(msg), setInfoModal=(...args)=>modals.push(args);
const findRunningJob=()=>undefined, envNeedsPrepare=()=>false, envRuntimeBlocked=()=>false;
const refreshStartBtn=()=>{sbtn.disabled=false};
const renderEnv=value=>{latestEnvStatus=value}, reloadEnv=async()=>renderEnv(env);
const getSimulateParam=()=>'', checkLicenseStatus=async()=>{}, loadActualOutputDirectory=async()=>{};
const updateBackendLists=()=>{}, fetchModelStatus=async()=>{}, restoreActiveJobsAtStartup=()=>{};
const document={documentElement:{classList:{add(){}}}};
const navigator={userAgent:'Windows'};
const window={
  __TAURI_INTERNALS__:{invoke:async cmd=>{
    calls.push(cmd);
    if(cmd==='desktop_read_busy')return busy;
    if(cmd==='desktop_backend_status')return statuses.shift()||[0,'','',''];
    if(cmd==='restart_desktop_backend'){
      assert.equal(desktopPort,0);
      assert.equal(desktopToken,'');
      assert.equal(startupPhase,'checking');
      assert.equal(sbtn.disabled,true);
    }
  }},
  fetch:async(url,options)=>{
    if(url.endsWith('/api/models/status'))return {ok:true,json:async()=>({prepare:{
      running:preparing,cuda_only:true,cuda_queued:true,failures:[],
      models:{cuda_runtime:{ready:!preparing,status:'restart_required'}}
    }})};
    if(url.includes('/api/health')){
      healthRequests.push([url,options.headers.get('x-tingmo-desktop')]);
      return {ok:true,json:async()=>({ok:true,desktop:true,version:'3.10',startup:'complete',
        environment:{cuda_component:{available:true,status:'enabled'}}})};
    }
    return {ok:true,json:async()=>({})};
  }
};
const fetchWithTimeout=(url,options)=>fetch(url,options);
"""
    case = """
(async()=>{
  desktopPort=8766;
  desktopToken='old-token';
  setStartupPhase('ready');
  backendPollTimer=setTimeout(()=>{});
  const oldTimer=backendPollTimer;
  const oldGeneration=backendPollGeneration;
  pollPrepareUntilDone('prepare',true);
  await new Promise(r=>setImmediate(r));
  const tick=[...timers.values()].at(-1);
  await tick();
  assert.equal(calls.length,0);
  preparing=false;
  await tick();
  assert.deepEqual(modals,[]);
  assert.deepEqual(calls,['desktop_read_busy']);
  assert.equal(startupPhase,'ready');
  assert.equal(desktopPort,8766);
  assert.equal(latestEnvStatus.cuda_component.status,'restart_required');

  let resolveIdle;
  busy=new Promise(resolve=>{resolveIdle=resolve});
  statuses.push([8766,'old-token','',''],[0,'','',''],[9130,'new-token','','']);
  const restart=restartCudaIfIdle(true);
  await assert.rejects(fetch('/api/jobs/old/resume',{method:'POST'}));
  await assert.rejects(fetch('/api/jobs',{method:'POST'}));
  resolveIdle(false);
  await restart;
  assert.ok(cleared.includes(oldTimer));
  assert.ok(backendPollGeneration>oldGeneration);
  assert.ok(calls.includes('restart_desktop_backend'));
  assert.equal(startupPhase,'checking');
  assert.deepEqual(healthRequests,[]);
  await pollStartup();
  assert.deepEqual(healthRequests,[]);
  await pollStartup();
  assert.deepEqual(healthRequests,[['http://127.0.0.1:9130/api/health?include_environment=true','new-token']]);
  assert.equal(startupPhase,'ready');
  assert.equal(sbtn.disabled,false);
  assert.equal(latestEnvStatus.cuda_component.status,'enabled');
  assert.equal(toasts.at(-1),'显卡加速已自动启用');
  assert.equal(modalOpen,false);
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    source = "\n".join(_function_source(name) for name in (
        "renderPrepareBanner", "pollPrepareUntilDone",
    ))
    script = harness + _CHECKING + bridge + startup + source + case
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
