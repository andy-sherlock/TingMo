"""用 Node 跑听墨页面里的实际代码，浏览器和网络接口用离线替身。"""

import json
import re
import subprocess

import pytest

from test.test_d1b_frontend import _STUB, _error_card_js
from test.test_p571_job_card_filename_xss import _extract_fn, _read_index_html


HTML = _read_index_html()


def _node(script):
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def _functions(*names):
    return "\n".join(_extract_fn(HTML, name) for name in names)


_STARTUP = HTML.split("// ============ Init ============", 1)[1].split(
    "document.addEventListener('DOMContentLoaded'", 1,
)[0]
_STARTUP_HARNESS = _functions("showEnvChecking") + r"""
const envCheckingMarkup="检查中";
const assert = require('node:assert/strict');
let failure='', healthy=true, startup='complete', healthCalls=0, restoreCalls=0, _backendReachable;
let now=1000, restarts=0, reportedPort=8766, reportedToken='session';
Date.now=()=>now;
const timers=new Map(), nodes={};
const $=id=>nodes[id]||=( {hidden:true,open:false,classList:{add(){}},showModal(){this.open=true},close(){this.open=false}} );
$('backendReconnect').textContent='暂时连不上听墨的处理服务，正在重新连接…';
const setTimeout=(fn,ms)=>{const id=Symbol();timers.set(id,{fn,due:now+ms});return id};
const clearTimeout=id=>timers.delete(id);
let desktopPort=8766,desktopToken='session',desktopLogPath='';
let queryStatus=()=>[reportedPort,reportedToken,failure,''];
const desktopInvoke=async command=>{
  if(command==='restart_desktop_backend'){restarts++;return}
  assert.equal(command,'desktop_backend_status');
  return queryStatus();
};
const sbtn={toggleAttribute(){},setAttribute(){}};
const startupSettingsBaseline=null,configNeedsSave=false;
const envNeedsPrepare=()=>false,envRuntimeBlocked=()=>false;
const getSimulateParam=()=>'',renderEnv=()=>{},updateBackendLists=()=>{},loadActualOutputDirectory=()=>{};
const checkLicenseStatus=async()=>{},fetchModelStatus=async()=>{},restoreActiveJobsAtStartup=async()=>{restoreCalls++};
const showToast=()=>{},refreshStartBtn=()=>{sbtn.disabled=false};
async function fetchWithTimeout(path){
  if(!path.startsWith('/api/health'))return {ok:true,json:async()=>({})};
  healthCalls++;
  if(!healthy)throw new Error('mock health timeout');
  return {ok:true,json:async()=>({ok:true,desktop:true,version:'3.10',startup,environment:{}})};
}
async function tick(){
  const callback=timers.get(backendPollTimer);
  assert.ok(callback,'轮询须保持');
  timers.delete(backendPollTimer);
  await callback.fn();
}
const flush=()=>new Promise(resolve=>setImmediate(resolve));
async function advanceTime(ms){
  now+=ms;
  for(const [id,{fn,due}] of [...timers]){
    if(due<=now&&timers.delete(id))void fn();
  }
  await flush();
}
"""


def test_desktop_keeps_polling_during_temporary_outages_and_reports_process_exit():
    _node(_STARTUP_HARNESS + _STARTUP + r"""
(async()=>{
  backendDeadline=now+SERVICE_START_LIMIT;
  startup='checking';
  healthy=false;
  await pollStartup();
  assert.equal(startupPhase,'starting');
  assert.equal($('backendReconnect').hidden,true);
  assert.equal($('backendFailure').open,false);
  healthy=true;
  await tick();
  assert.equal(startupPhase,'checking');
  assert.equal($('backendReconnect').hidden,true);
  healthy=false;
  await tick();
  assert.equal(startupPhase,'checking');
  assert.equal($('backendFailure').open,false);
  assert.equal($('backendReconnect').hidden,true,'自检中一次失败不应弹出断连提示');
  healthy=true;
  startup='complete';
  await tick();
  assert.equal(startupPhase,'ready');
  assert.equal($('backendReconnect').hidden,true);
  assert.equal(restoreCalls,1);
  assert.equal(healthCalls,4);

  failure='后台已退出';
  await tick();
  assert.equal(startupPhase,'failed');
  assert.equal($('backendFailure').open,true);
  assert.equal($('backendFailureReason').textContent,failure);

})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_cold_start_waits_twenty_seconds_before_showing_reconnect():
    _node(_STARTUP_HARNESS + _STARTUP + _functions('renderBackendUnreachable') + r"""
(async()=>{
  backendDeadline=now+SERVICE_START_LIMIT;
  healthy=false;
  await pollStartup();
  assert.ok(healthCalls>0,'已有端口才会触发这次冷启动回归');
  assert.equal($('backendReconnect').hidden,true,'冷启动刚分配端口，不应报掉线');
  await advanceTime(19999);
  renderBackendUnreachable();
  assert.equal($('backendReconnect').hidden,true,'其他接口失败也不能提前显示横幅');
  await advanceTime(1);
  await tick();
  assert.equal($('backendReconnect').hidden,false,'冷启动超时应提示正在重连');
  assert.equal($('backendFailure').open,false);
  healthy=true;
  await tick();
  assert.equal(startupPhase,'ready');
  assert.equal($('backendReconnect').hidden,true);
  healthy=false;
  await tick();
  await tick();
  assert.equal($('backendReconnect').hidden,true,'就绪后等待第三次连续失败');
  await tick();
  assert.equal($('backendReconnect').hidden,false);
  assert.equal($('backendReconnect').textContent,'暂时连不上听墨的处理服务，正在重新连接…');
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_confirmed_startup_self_check_failure_opens_restart_dialog():
    assert re.search(r'id="backendRestartBtn">重新启动</button>', HTML)
    assert "$('backendRestartBtn').addEventListener('click',retryBackend)" in HTML
    _node(_STARTUP_HARNESS + _STARTUP + r"""
(async()=>{
  startup='failed';
  await pollStartup();
  assert.equal(startupPhase,'failed');
  assert.equal($('backendFailure').open,true);
  assert.equal($('backendReconnect').hidden,true);
  assert.match($('backendFailureReason').textContent,/字幕功能检查没完成/);
  assert.equal(timers.has(backendPollTimer),false);

  reportedToken='restarted-session';
  startup='complete';
  await retryBackend();
  await flush();
  assert.equal(restarts,1);
  assert.equal(startupPhase,'ready');
  assert.equal($('backendFailure').open,false);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_cuda_restart_stops_waiting_for_health_and_retries_against_a_new_backend():
    _node(_STARTUP_HARNESS + _STARTUP + r"""
(async()=>{
  setStartupPhase('ready');
  await restartCudaBackend();
  await flush();
  assert.equal(healthCalls,0,'显卡启用期间不能查询重启前的后台');
  reportedToken='first-restart';
  reportedPort=9130;
  healthy=false;
  await tick();
  assert.equal(startupPhase,'checking');
  assert.match($('envBanner').innerHTML,/正在启用显卡加速/);
  await advanceTime(STARTUP_CHECK_LIMIT+1);
  assert.equal(startupPhase,'failed');
  assert.equal(timers.has(backendPollTimer),false);
  assert.equal($('backendFailure').open,false);
  assert.match($('envBanner').innerHTML,/重启启用/);
  assert.match($('cudaActivationError').textContent,/用时过长/);

  const beforeRetry=healthCalls;
  healthy=true;
  await $('cudaActivationRetry').onclick();
  await flush();
  assert.equal(restarts,2);
  assert.equal(startupPhase,'checking');
  assert.equal(healthCalls,beforeRetry,'重试时仍应等到更新的后台凭证');
  reportedToken='second-restart';
  reportedPort=9131;
  await tick();
  assert.equal(startupPhase,'ready');
  assert.equal(sbtn.disabled,false);
  assert.equal(healthCalls,beforeRetry+1);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_cuda_restart_offers_retry_when_desktop_status_never_returns():
    _node(_STARTUP_HARNESS + _STARTUP + r"""
(async()=>{
  let releaseStatus,queries=0;
  const pendingStatus=new Promise(resolve=>{releaseStatus=resolve});
  queryStatus=()=>{queries++;return pendingStatus};
  setStartupPhase('ready');
  await restartCudaBackend();
  await flush();
  assert.equal(queries,1);
  await advanceTime(119999);
  assert.match($('envBanner').innerHTML,/正在启用显卡加速/);

  await advanceTime(1);
  assert.match($('envBanner').innerHTML,/重启启用/);
  assert.match($('cudaActivationError').textContent,/用时过长/);
  assert.equal(typeof $('cudaActivationRetry').onclick,'function');
  assert.equal($('backendFailure').open,false);

  releaseStatus([9130,'late-session','','']);
  await flush();
  assert.equal(healthCalls,0,'超时后迟到的查询不能继续自检');
  assert.equal(startupPhase,'failed');
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_confirmed_startup_failure_during_cuda_restart_offers_retry_in_yellow_banner():
    _node(_STARTUP_HARNESS + _STARTUP + r"""
(async()=>{
  startup='failed';
  reportedToken='new-backend';
  await restartCudaBackend();
  await flush();
  assert.equal(startupPhase,'failed');
  assert.equal($('backendFailure').open,false);
  assert.equal($('backendReconnect').hidden,true);
  assert.match($('envBanner').innerHTML,/重启启用/);
  assert.match($('cudaActivationError').textContent,/字幕功能检查没完成/);
  assert.equal(timers.has(backendPollTimer),false);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


@pytest.mark.parametrize("busy_result", ["true", "null"], ids=["busy", "unknown"])
def test_start_button_recovers_when_cuda_idle_recheck_blocks_submission(busy_result):
    stub = _STUB.replace("async function startGate(", "async function unusedGate(")
    stub = stub.replace("const refreshStartBtn=()=>{};", "")
    _node(stub + r"""
const assert=require('node:assert/strict');
State.settings.outputMode='srt';
let cudaRestartChecking=false,cudaEnabling=false,desktopWrites=0;
let gateReply,busyReply;
const startupPhase='ready',modelDownloads={},_prepareBannerActive=false;
const desktopInvoke=command=>{
  assert.equal(command,'desktop_read_busy');
  return new Promise(resolve=>{busyReply=resolve});
};
const closeGatePanel=()=>{},gateMark=()=>{},_gateMinShown=async()=>{};
// 暂停本机设置核对，模拟显卡启用与提交交错。
const startGate=async btn=>{btn.disabled=true;await new Promise(resolve=>{gateReply=resolve});return {}};
const openGatePanel=(_,actions)=>actions.find(action=>action.text==='继续生成').onclick();
const testGate=()=>new Promise(resolve=>{gateReply=resolve});
const syncMainModelSummary=()=>{},syncOutputModeUI=()=>{},OUTPUT_CHOICES={srt:['SRT','开始导出字幕文件（SRT）']};
""" + _functions("refreshStartBtn", "gatePanelFor", "startJob",
                  "readDesktopBusy", "restartCudaIfIdle") + r"""
(async()=>{
  const draft='https://example.test/video';
  State.sourceUrl=draft;
  refreshStartBtn();
  const submitting=startJob();
  assert.equal(sbtn.disabled,true);
  const rechecking=restartCudaIfIdle();
  assert.equal(cudaRestartChecking,true);
  gateReply({kind:'no_key'});
  await submitting;
  assert.deepEqual(fetched,[]);
  busyReply(BUSY_RESULT);
  assert.equal(await rechecking,false);
  assert.equal(State.sourceUrl,draft);
  assert.equal(sbtn.disabled,false,'复查结束后同一份草稿仍可开始');
  assert.equal(sbtn.textContent,'开始导出字幕文件（SRT）');
  const again=startJob();
  gateReply({kind:'no_key'});
  await again;
  assert.equal(fetched[0].body.url,draft);
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("BUSY_RESULT", busy_result))


def test_initial_env_lights_and_only_locked_processing_hide_the_video_box():
    env = HTML.split('id="envPill"', 1)[1].split('id="envBanner"', 1)[0]
    assert env.count('class="env-dot checking"') == 5
    assert "显卡组件" in env
    assert re.search(r'<div class="env-status-line show" id="envPill">', HTML)
    assert re.search(r"\.windows-ui \.env-startup-cuda\s*\{\s*display:inline-flex", HTML)
    assert re.search(r"\.app\.scene-processing\.scene-locked #mainInputCard\s*\{\s*grid-template-rows:0fr", HTML)
    assert re.search(r"\.app\.scene-processing #videoBox[^{}]*\{\s*display:flex", HTML)
    assert re.search(r"\.app\.scene-done #videoBox[^{}]*\{\s*display:flex", HTML)
    assert "queue-drop-strip" not in HTML


def test_environment_lights_match_the_demo_before_and_after_checking():
    expected = ['语音识别', '识别增强', '声音分类', '视频处理', '显卡组件']
    env = HTML.split('id="envPill"', 1)[1].split('id="envBanner"', 1)[0]
    assert re.findall(r'class="env-dot checking"></span>([^<]+)</span>', env) == expected
    copy = HTML.split('const _COMP_COPY=', 1)[1].split('\n};', 1)[0]
    _node('const _COMP_COPY=' + copy + '\n};\n' + _functions('_envComponents') + r"""
const assert=require('node:assert/strict');
assert.deepEqual(_envComponents({ffmpeg:{installed:true}}).map(item=>item.name),
  ['语音识别','识别增强','声音分类','视频处理']);
""")
    assert "name:'显卡组件'" in _functions('renderEnv')


def test_checking_light_pulses_blue_without_a_halo():
    checking = re.search(r'\.env-dot\.checking\s*\{([^}]+)\}', HTML)[1]
    assert re.search(r'background:\s*var\(--check\)', checking)
    assert re.search(r'box-shadow:\s*none\b', checking)
    assert re.search(r'animation:\s*pulseDot 1\.1s ease-in-out infinite', checking)


def test_clicking_resume_enters_processing_and_locks_the_input_card():
    assert re.search(r'\.app\.scene-processing\.scene-locked #mainInputCard\s*\{\s*grid-template-rows:0fr', HTML)
    _node(r"""
const assert=require('node:assert/strict');
function element(){
  const classes=new Set();
  return {style:{},children:[], value:'',classList:{add:c=>classes.add(c),remove:c=>classes.delete(c),contains:c=>classes.has(c)},
    querySelectorAll:()=>[],appendChild(button){this.children.push(button)}};
}
const app=element(),nodes={},$=id=>nodes[id]??=element();
const document={createElement:element,querySelector:()=>app,querySelectorAll:()=>[],getElementById:$};
const sbtn=$('startBtn'),uri=$('urlInput'),lpi=$('localPathInput'),df=$('dzFile');
const draft='https://www.bilibili.com/video/BV1test';
uri.value=draft;
const State={settings:{},sourceUrl:draft},activeJobs={old:{filename:'中断影片.mp4'}},requests=[];
let settingsLocked=false;
const fetch=async(url,opts)=>{requests.push([url,opts.method]);return{ok:true,json:async()=>({ok:true,status:'running'})}};
const closeHomeMenu=()=>{},startGate=async()=>({}),saveActiveJobs=()=>{},connectCard=()=>{};
const showToast=message=>assert.fail(message);
""" + _functions('clearCardProgress', 'updateMilestones', 'renderInterruptedCard', 'resumeInterruptedJob', 'setScene', 'showVideoBox', 'lockUI') + r"""
(async()=>{
  setScene('selected');
  renderInterruptedCard('old');
  const resume=$('err-old').children[0];
  assert.match(resume.textContent,/继续/);
  document.activeElement=uri;
  let keepsFocus=false;
  resume.onmousedown?.({preventDefault(){keepsFocus=true}});
  assert.equal(keepsFocus,true,'点继续时不能先让草稿框失焦并移走按钮');
  assert.equal(await resume.onclick(),true);
  assert.deepEqual(requests,[['/api/jobs/old/resume','POST']]);
  assert.equal(app.classList.contains('scene-processing'),true);
  assert.equal(app.classList.contains('scene-locked'),true,'恢复任务时也要隐藏上方输入卡');
  assert.equal(settingsLocked,true);
  assert.equal(uri.value,'');
})().catch(error=>{console.error(error);process.exitCode=1});
""")


@pytest.mark.parametrize('removed', [
    'job-card-meta', '处理期间可随时关闭听墨，下次打开可从已保存进度继续', 'job-card-close',
])
def test_running_card_keeps_one_delete_and_removes_obsolete_elements(removed):
    _node(r"""
const assert=require('node:assert/strict');
const activeJobs={},State={settings:{}},_MILESTONES=[];
const title={},card={querySelector:s=>s==='.job-card-name'?title:null};
const document={createElement:()=>card},$=()=>({appendChild(){}});
""" + _functions('addJobCard') + f"\nconst removed={json.dumps(removed)};\n" + r"""
addJobCard('running','测试影片.mp4');
assert.equal(title.textContent,'测试影片.mp4');
assert.equal(card.innerHTML.includes(removed),false,`任务卡仍含 ${removed}`);
assert.deepEqual(Array.from(card.innerHTML.matchAll(/<button[^>]*>(.*?)<\/button>/g),m=>m[1]),['删除任务','立即填写']);
""")


def test_online_job_state_labels_queue_and_connection_before_real_download():
    from backend.job_state import build_public_task_state

    online = {"config": {"source_url": "https://example.test/video"}}
    expected = "正在解析并连接视频，请稍候…"
    queued = build_public_task_state({**online, "status": "queued", "progress": 0})
    connecting = build_public_task_state({**online, "status": "running", "stage": "download",
                                         "progress": 0, "message": "正在下载视频…"})
    downloading = build_public_task_state({**online, "status": "running", "stage": "download",
                                          "progress": 1, "message": "正在下载视频 5%"})
    assert queued["display_message"] == connecting["display_message"] == expected
    assert downloading["display_message"] == "正在下载视频 5%"
    assert build_public_task_state({"status": "queued"})["display_message"] == "等待开始处理"


def test_running_card_opens_one_delete_confirmation():
    _node(r"""
const assert=require('node:assert/strict');
const activeJobs={run:{filename:'片名.mp4'}}, dialogs=[], deletes=[];
const $=()=>({classList:{contains:()=>false}});
const setInfoModal=(...args)=>dialogs.push(args);
const requestCancelCard=id=>deletes.push(id);
""" + _functions("cancelCard") + r"""
cancelCard('run');
assert.equal(dialogs.length,1);
const [title,body,actions]=dialogs[0];
assert.match(title,/删除/);
assert.match(body,/已下载的视频.*当前进度/);
assert.match(body,/已导出的成品.*原视频/);
assert.deepEqual(actions.map(a=>[a.label,!!a.primary,!!a.danger]),[
  ['继续处理',true,false], ['删除任务',false,true]
]);
assert.deepEqual(deletes,[]);
actions[1].onClick();
assert.deepEqual(deletes,['run']);
assert.equal(dialogs.length,1);
""")


_CARD_DIALOG_HARNESS = r"""
const assert=require('node:assert/strict');
function element(){
  const classes=new Set();
  return {
    children:[],textContent:'',hidden:false,style:{},dataset:{},
    classList:{add(...names){names.forEach(n=>classes.add(n))},
      remove(...names){names.forEach(n=>classes.delete(n))},contains:n=>classes.has(n)},
    addEventListener(type,handler){if(type==='click')this.onclick=handler},
    appendChild(child){this.children.push(child)},
    set innerHTML(value){this.children.length=0},
    querySelector(){return null}
  };
}
const nodes={},activeJobs={},removed=[],calls=[],deleteTimeouts=[],toasts=[],storage=new Map();
const $=id=>nodes[id]||(id.startsWith('card-')?null:nodes[id]=element());
const document={createElement:element,querySelectorAll:()=>[]};
const localStorage={getItem:key=>storage.get(key)??null,setItem:(key,val)=>storage.set(key,val)};
let _partialPromptCurrent=null;
const _partialPromptQueue=[],_partialPromptKeys=new Set();
const showToast=msg=>toasts.push(msg),refreshStartBtn=()=>{},requestPartialAction=()=>{};
const removeCard=jid=>{removed.push(jid);delete nodes['card-'+jid]};
const makeCard=(...classes)=>{
  const card=nodes['card-J']=element();
  card.classList.add(...classes);
  card.querySelector=selector=>selector==='.job-card-name'?{textContent:'<片名>.mp4'}:null;
  return card;
};
let reply;
const fetchWithTimeout=(path,opts,timeoutMs)=>{
  calls.push([path,opts.method]);
  if(opts.method==='DELETE')deleteTimeouts.push(timeoutMs);
  return new Promise(resolve=>{reply=resolve});
};
const fetch=fetchWithTimeout;
const flush=()=>new Promise(resolve=>setImmediate(resolve));
const button=label=>$('infoModalActions').children.find(b=>b.textContent===label);
"""


def _card_dialog(script):
    _node(_CARD_DIALOG_HARNESS + _functions(
        "openInfoModal", "setInfoModal", "closeInfoModal", "cancelCard", "requestCancelCard",
        "dismissRestoredCard", "dismissTerminalCard", "discardInterruptedCard",
        "refreshShortfallBanner", "partialIgnores", "isPartialIgnored",
        "partialReason", "partialCopy", "enqueuePartialPrompt", "showNextPartialPrompt",
    ) + script)


@pytest.mark.parametrize(("classes", "active", "retain"), [
    (["job-card-error-terminal", "job-card-download-failed"], None, "保留"),
    (["job-card-error-terminal"], None, "保留"),
    (["job-card-error-terminal", "job-card-restored"], "error", "保留"),
    (["job-card-interrupted"], None, "保留"),
    ([], "running", "继续处理"),
], ids=["download-failed", "live-error", "restored-save-error", "interrupted", "running"])
def test_delete_requires_confirmation_and_backend_acknowledgement(classes, active, retain):
    setup = json.dumps([classes, active, retain], ensure_ascii=False)
    _card_dialog("const [classes,status,keep] = " + setup + ";\n" + r"""
(async()=>{
  const card=makeCard(...classes);
  if(status)activeJobs.J={filename:'<片名>.mp4',restoredStatus:status==='running'?undefined:status};
  cancelCard('J');
  assert.deepEqual(calls,[],'打开确认框时不能删除任务');
  assert.equal($('infoModalTitle').textContent,'确定删除这个任务？');
  assert.match($('infoModalBody').textContent,/已下载的视频.*进度/);
  assert.match($('infoModalBody').textContent,/已导出的成品.*原视频/);
  button(keep).onclick();
  assert.equal($('card-J'),card);
  assert.deepEqual(calls,[]);

  for(const [ok,result] of [[false,{error:'任务还在停止'}],[true,{}],[true,{ok:true}]]){
    cancelCard('J');
    assert.ok(button('删除任务'));
    button('删除任务').onclick();
    assert.equal($('card-J'),card,'必须等待后端确认');
    assert.deepEqual(calls.at(-1),['/api/jobs/J','DELETE']);
    reply({ok,json:async()=>result});
    await flush();
    assert.equal($('card-J'),result.ok?null:card);
  }
  assert.equal(calls.length,3);
  assert.deepEqual(removed,['J']);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_confirmed_delete_waits_at_least_sixty_seconds_for_both_card_types():
    _card_dialog(r"""
(async()=>{
  for(const failed of [true,false]){
    if(failed)makeCard('job-card-error-terminal');else makeCard();
    if(!failed)activeJobs.J={filename:'片名.mp4'};
    cancelCard('J');
    button('删除任务').onclick();
    const timeout=deleteTimeouts.at(-1);
    assert.ok(timeout>=60000,`${failed?'失败卡':'运行卡'}删除请求只等待 ${timeout}ms`);
    assert.equal($('stop-J').disabled,true);
    if(!failed)assert.equal($('step-J').textContent,'正在删除任务…');
    cancelCard('J');
    assert.equal($('infoModalOverlay').classList.contains('active'),false);
    reply({ok:true,json:async()=>({ok:true})});
    await flush();
  }
  assert.equal(deleteTimeouts.length,2);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_closing_a_completed_card_only_removes_the_frontend_card():
    _card_dialog(r"""
makeCard('job-card-done','job-card-restored');
activeJobs.J={restoredStatus:'done'};
cancelCard('J');
assert.deepEqual(calls,[]);
assert.deepEqual(removed,['J']);
assert.equal($('infoModalOverlay').classList.contains('active'),false);
""")


def test_confirmed_running_delete_still_waits_for_ack_when_the_task_fails():
    _card_dialog(r"""
(async()=>{
  const card=makeCard();
  activeJobs.J={filename:'片名.mp4'};
  cancelCard('J');
  card.classList.add('job-card-error-terminal');
  delete activeJobs.J;
  button('删除任务').onclick();
  assert.equal($('infoModalOverlay').classList.contains('active'),false);
  assert.deepEqual(calls,[['/api/jobs/J','DELETE']]);
  assert.equal($('card-J'),card);
  reply({ok:true,json:async()=>({ok:true})});
  await flush();
  assert.deepEqual(removed,['J']);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_partial_prompt_has_a_close_button_after_a_running_delete_dialog():
    _card_dialog(r"""
makeCard();
activeJobs.J={filename:'片名.mp4'};
const dismiss=$('infoModalDismiss');
cancelCard('J');
assert.equal(dismiss.hidden,true);
button('继续处理').onclick();
assert.equal(dismiss.hidden,false,'关闭删除确认框时还原 ×');

cancelCard('J');
const pending={failed_count:2,retry_count:1};
activeJobs.partial={partialState:pending};
enqueuePartialPrompt('partial',pending);
assert.equal($('infoModalTitle').textContent,'确定删除这个任务？');
button('继续处理').onclick();
assert.match($('infoModalTitle').textContent,/还剩 2 句没翻译/);
assert.equal(dismiss.hidden,false,'排队弹出的补翻提示可以关闭');
closeInfoModal();
assert.equal($('infoModalOverlay').classList.contains('active'),false);

dismiss.hidden=true;
activeJobs.partial.partialState={...pending,retry_count:2};
enqueuePartialPrompt('partial',activeJobs.partial.partialState);
assert.equal(dismiss.hidden,false,'打开补翻提示时初始化 ×');
""")


@pytest.mark.parametrize(("mode", "destination"), [
    ("burn", r"E:\新位置\听墨成品"), ("mux", ""),
], ids=["burn-new-folder", "mux-default-folder"])
def test_video_save_retry_uses_the_selected_destination_even_after_job_restore(mode, destination):
    msg = {"stage": "copy", "failure_kind": "product_delivery_failed", "resume_action": "save", "can_resume": True}
    tail = _functions("mergeableJobSettings") + "\nconst destination = " + json.dumps(destination) + ";\n"
    _node(_error_card_js(msg, tail + r"""
const assert=require('node:assert/strict');
let _savePathChangedForResume=true;
const localStorage={getItem:key=>key==='resumeSavePathChoice'?destination:null};
State.settings.savePath=destination;
// 启动时，用旧任务配置恢复界面。
State.settings={...State.settings,...mergeableJobSettings({outputMode:MODE,savePath:'/旧位置'})};
const button=allButtons(els['err-J']).find(b=>b.textContent==='继续保存成品');
assert.ok(button);
button.onclick().then(ok=>{
  assert.equal(ok,true);
  assert.deepEqual(gateCalls,[]);
  assert.deepEqual(fetched,[{url:'/api/jobs/J/resume',method:'POST',body:{savePath:destination}}]);
  assert.equal(activeJobs.J.config.savePath,destination);
}).catch(error=>{console.error(error);process.exitCode=1});
""".replace("MODE", json.dumps(mode))))


def test_delivery_error_only_offers_save_when_the_backend_reports_a_save_action():
    msg = {"stage": "copy", "failure_kind": "product_delivery_failed"}
    _node(_error_card_js(msg, r"""
const assert=require('node:assert/strict');
assert.deepEqual(allButtons(els['err-J']).map(b=>b.textContent),['打开日志文件']);
"""))


def test_resume_409_rechecks_the_draft_and_removes_the_invalid_save_button():
    """显示卡片后定稿损坏，旧按钮点一次就要按最新核验结果更新。"""
    pending = {"stage": "copy", "failure_kind": "product_delivery_failed",
               "output_mode": "txt", "resume_action": "save", "can_resume": True}
    js = _error_card_js(pending, _functions("taskStateView", "handleFoundJob") + r"""
const assert=require('node:assert/strict');
const err=$('err-J');
// 真实节点重新设置文字时会清掉原来的按钮。
Object.defineProperty(err,'textContent',{set(text){this.text=text;this.children=[]},get(){return this.text}});
const save=allButtons(err).find(b=>b.textContent==='继续保存成品');
const calls=[];
fetch=async (url,opts={})=>{
  calls.push([url,opts.method||'GET']);
  if(opts.method==='POST')return {status:409,ok:false,json:async()=>({error:'定稿已变化'})};
  assert.equal(opts.cache,'no-store');
  return {ok:true,json:async()=>({state:{job_id:'J',status:'error',phase:'copy',output_mode:'txt',
    result:{failure_kind:'invalid_export_material',output_ready:false},
    actions:{can_resume:false,resume_action:null},display_message:'文稿与记录不一致，请查看日志。'}})};
};
(async()=>{
  assert.ok(save);
  assert.equal(await save.onclick(),false);
  assert.deepEqual(calls,[['/api/jobs/J/resume','POST'],['/api/jobs/J?require_fresh=true','GET']]);
  assert.equal($('step-J').textContent,'无法继续保存');
  assert.equal(err.textContent,'文稿与记录不一致，请查看日志。');
  assert.deepEqual(allButtons(err).map(b=>b.textContent),['打开日志文件']);
  assert.deepEqual(connected,[]);
  assert.deepEqual(gateCalls,[]);
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    _node(js.replace("const fetch=", "let fetch="))


def test_output_folder_picker_only_promises_reuse_for_folders_created_by_tingmo():
    body = _functions("chooseOutputPath", "validateOutputPath")
    assert "desktop_pick_video" in body and "folder:true" in body
    assert "/api/data-directory/output" in body and "result.savePath" in body
    assert "setInfoModal" not in body


def test_slow_processing_keeps_the_card_without_suggesting_deletion():
    assert "删除重试" not in HTML
    assert "job-card-wait" not in HTML
    assert "updateJobWait" not in HTML
    _node(r"""
const assert=require('node:assert/strict');
let now=1000;Date.now=()=>now;
const activeJobs={job:{filename:'影片.mp4'}};
const updates=[];
const setJobProgress=(_,state)=>updates.push([state.phase,state.percent]);
const job=activeJobs.job;
let revision=0;
function push(phase,percent,display_message,whisper_attempt){
  applyTaskState('job',{status:'running',revision:++revision,run_id:'one',
    phase,percent,display_message,whisper_attempt});
}
""" + _functions("applyTaskState", "shouldApplyState") + r"""
push('download',1,'正在下载视频 1%');
now+=120000;
push('download',1,'正在下载视频 2%');
push('transcribe',11,'正在听写',1);
now+=180000;
push('transcribe',11,'正在听写',1);
push('transcribe',null,'正在准备听写',2);
assert.equal(activeJobs.job,job);
assert.equal(job.lastState.status,'running');
assert.deepEqual(updates,[['download',1],['download',1],['transcribe',11],
                          ['transcribe',11],['transcribe',null]]);
""")
