"""P569：真实页面函数处理恢复的中断卡与取消任务。"""

import json
import re
import subprocess
from pathlib import Path

import pytest


HTML = (Path(__file__).parent.parent / "frontend" / "index.html").read_text(
    encoding="utf-8"
)


def function_source(name):
    one_line = name == "removeCard"
    pattern = (
        rf"^function {name}\([^\n]+$"
        if one_line
        else rf"(?:async\s+)?function\s+{name}\([^)]*\)\{{.*?\n\}}"
    )
    match = re.search(pattern, HTML, re.M | re.S if not one_line else re.M)
    assert match, f"缺少页面函数：{name}"
    return match.group(0)


def run_page_functions(scenario):
    setup = r"""
const nodes={};
function element(id=''){
  const classes=new Set();
  return {id,textContent:'',style:{},disabled:false,value:'',
    classList:{add:c=>classes.add(c),remove:(...names)=>names.forEach(c=>classes.delete(c)),contains:c=>classes.has(c),
      toggle:(c,enabled)=>enabled?classes.add(c):classes.delete(c)},
    listeners:{},addEventListener(name,handler){this.listeners[name]=handler},
    remove(){delete nodes[id]},scrollIntoView(){},querySelector(selector){return selector==='.job-card-name'?{textContent:'旧视频.mp4'}:null}};
}
function restoredInterrupted(id){const card=element(id);card.classList.add('job-card-restored');card.classList.add('job-card-interrupted');return card}
for(const id of ['vbName','vbSub','startBtn','urlInput','localPathInput','dzFile','videoChangeBtn','videoBox'])nodes[id]=element(id);
const $=id=>nodes[id]||null;
const document={getElementById:id=>nodes[id]||null};
const sbtn=nodes.startBtn,uri=nodes.urlInput,lpi=nodes.localPathInput,df=nodes.dzFile;
const _vb=nodes.videoBox;
let linkSelectionPending=false;
const recordMaterialSelection=()=>{};
const State={settings:{},videoFile:{name:'当前视频.mp4'},sourceUrl:null,localPath:null,doneJobConfig:null};
const activeJobs={};let settingsLocked=true,scene='processing',ids=['old'];
let desktopClosing=false;
const localStorage={getItem:key=>key==='activeJobs'?JSON.stringify(ids):null,setItem(){}};
const readActiveJobIds=()=>ids;
const removeActiveJobId=jid=>{ids=ids.filter(id=>id!==jid)};
const setScene=value=>{scene=value};
const currentScene=()=>`scene-${scene}`;
const unlockUI=()=>{};const lockUI=(disableStart=true)=>{if(disableStart)sbtn.disabled=true};
const refreshStartBtn=()=>{sbtn.disabled=false};
let lastToast=null;const showToast=message=>{lastToast=message};
const dismissTerminalCard=()=>{};const saveActiveJobs=()=>{};
let connectCard=jid=>{
  const job=activeJobs[jid];
  delete job.restoredStatus;job.terminal=false;job.disconnect=()=>{};
};
let gateRelease,gateReject,gateChoice,gateCalls=0;
const startGate=(button,onChoice)=>{gateChoice=onChoice;if(button)button.disabled=true;gateCalls++;return new Promise((resolve,reject)=>{gateRelease=value=>{if(!value&&button){button.disabled=false;if(button===sbtn)refreshStartBtn()}resolve(value)};gateReject=reject})};
const addJobCard=(jid,filename,config={})=>{nodes['card-'+jid]=element('card-'+jid);activeJobs[jid]={filename,config}};
const markRestoredCard=(jid,status)=>{activeJobs[jid].restoredStatus=status;nodes['card-'+jid].classList.add('job-card-restored')};
const renderInterruptedCard=jid=>{nodes['card-'+jid].classList.add('job-card-interrupted')};
const renderCardError=jid=>{nodes['card-'+jid].classList.add('job-card-error-terminal')};
const terminalJobReason=message=>String(message||'').includes('中断')?'interrupted':'error';
const isOriginalModelReady=()=>true;
const VIDEO_EXTS=['mp4'],AUDIO_EXTS=['mp3'],SUBTITLE_EXTS=['srt'];
const mergeableJobSettings=config=>config;const syncUI=()=>{};
const selectedLanguage=()=>State.settings.source_language||'en',effectiveOutputMode=()=>State.settings.outputMode||'burn';
const renderOutputFolder=()=>{};
const envRuntimeBlocked=()=>false;const envNeedsPrepare=()=>false;
const taskStateView=(state,details)=>({...state,...details});
const hasNameWarning=()=>false;const showTranscriptionShortfall=()=>{};
const hideMilestones=()=>{};
const renderPartialCard=jid=>nodes['card-'+jid].classList.add('job-card-partial');
const _settingsMatchDone=()=>true;const clearPartialIgnore=()=>{};
const isPartialIgnored=()=>false;const resetPartialPromptTicket=()=>{};
const enqueuePartialPrompt=()=>{};const addActiveJobIds=()=>{};
const refreshShortfallBanner=()=>{};const flashDropzone=()=>{};
let writePartialIgnore=()=>{};const renderRetryProgress=()=>{};const showNextPartialPrompt=()=>{};
let _partialPromptCurrent=null;
let readJobResponse=async()=>({kind:'ok',job:{state:{status:'interrupted',actions:{resume_action:'retry'}},details:{config:{},video_filename:'旧视频.mp4'}}});
let fetch=async()=>({ok:true,json:async()=>({ok:true,status:'running',config:{}})});
const deleteResponse=(ok=true)=>({ok,json:async()=>({ok})});
let fetchWithTimeout=async()=>deleteResponse();
let lastXHR;
class FormData{append(){}}
class XMLHttpRequest{
  constructor(){lastXHR=this;this.handlers={};this.upload={addEventListener(){}}}
  open(){} addEventListener(name,handler){this.handlers[name]=handler} send(){}
}
"""
    names = [
        "showVideoBox",
        "resetMaterial",
        "fileKind",
        "selectFile",
        "startJob",
        "reconnectJobs",
        "handleFoundJob",
        "renderCardDone",
        "applyTaskDetails",
        "handlePartialState",
        "requestPartialAction",
        "shouldApplyState",
        "applyTaskState",
        "resetAfterUserCancel",
        "checkAllDone",
        "removeCard",
        "dismissRestoredCard",
        "requestCancelCard",
        "resumeInterruptedJob",
    ]
    if "function findRunningJob(" in HTML:
        names.insert(names.index("resetAfterUserCancel"), "findRunningJob")
    input_handlers = []
    for target in ("uri", "lpi"):
        match = re.search(rf"{target}\.addEventListener\('input',\(\)=>\{{.*?\n\}}\);", HTML, re.S)
        assert match, f"缺少输入事件：{target}"
        input_handlers.append(match.group(0))
    match = re.search(r"uri\.addEventListener\('change',\(\)=>\{.*?\n\}\);", HTML, re.S)
    assert match, "缺少链接失焦事件"
    input_handlers.append(match.group(0))
    match = re.search(r"\$\('videoChangeBtn'\)\.addEventListener\('click',resetMaterial\);", HTML)
    assert match, "缺少换一个按钮事件"
    input_handlers.append(match.group(0))
    match = re.search(r"_vb\.addEventListener\('drop',[^\n]+\);", HTML)
    assert match, "缺少视频框拖入事件"
    input_handlers.append(match.group(0))
    script = "\n".join([setup, *(function_source(name) for name in names), *input_handlers, scenario])
    result = subprocess.run(["node", "-e", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_cancel_with_restored_interrupted_card_returns_to_file_selection():
    result = run_page_functions(r"""
(async()=>{
  reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有进入恢复旧中断卡的页面路径');
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');
  await requestCancelCard('current');
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    oldCard:!!nodes['card-old'],ids,top:nodes.vbSub.videoChoice.jobId}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {
        "scene": "first",
        "locked": False,
        "remaining": [],
        "oldCard": True,
        "ids": ["old"],
        "top": None,
    }


def test_cancel_current_task_hands_top_to_other_running_task():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');
  addJobCard('other','另一视频.mp4');
  ids=['current','other'];
  activeJobs.current.lastState={status:'running'};
  activeJobs.other.lastState={status:'running'};
  showVideoBox('当前视频.mp4','处理中','current');
  await requestCancelCard('current');
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    otherCard:!!nodes['card-other'],ids,top:nodes.vbSub.videoChoice.jobId,
    name:nodes.vbName.textContent}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {
        "scene": "processing",
        "locked": True,
        "remaining": ["other"],
        "otherCard": True,
        "ids": ["other"],
        "top": "other",
        "name": "另一视频.mp4",
    }


def test_continue_waiting_when_current_task_is_cancelled_keeps_new_top():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];
  nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');
  const resume=resumeInterruptedJob('old',element('resume'));
  await requestCancelCard('current');
  gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    name:nodes.vbName.textContent,remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {
        "scene": "processing",
        "locked": True,
        "top": "old",
        "name": "旧视频.mp4",
        "remaining": ["old"],
    }


def test_cancelling_an_older_task_does_not_enable_a_new_start_in_progress():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('other','另一视频.mp4');
  ids=['current','other'];
  showVideoBox('当前视频.mp4','处理中','current');
  let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');
  showVideoBox('新选择.mp4','正在检测连接',null);sbtn.disabled=true;
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    name:nodes.vbName.textContent,buttonDisabled:sbtn.disabled,remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {
        "scene": "processing",
        "locked": True,
        "top": None,
        "name": "新选择.mp4",
        "buttonDisabled": True,
        "remaining": ["other"],
    }


def test_cancel_failure_keeps_both_tasks_and_current_top():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('other','另一视频.mp4');
  ids=['current','other'];showVideoBox('当前视频.mp4','处理中','current');
  fetchWithTimeout=async()=>({ok:false,json:async()=>({error:'模拟失败'})});
  await requestCancelCard('current');
  console.log(JSON.stringify({remaining:Object.keys(activeJobs),ids,top:nodes.vbSub.videoChoice.jobId,
    currentCard:!!nodes['card-current'],otherCard:!!nodes['card-other'],locked:settingsLocked}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"remaining": ["current", "other"], "ids": ["current", "other"],
                      "top": "current", "currentCard": True, "otherCard": True, "locked": True}


def test_delete_with_unreachable_service_keeps_card_and_shows_a_plain_chinese_hint():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');
  showVideoBox('当前视频.mp4','处理中','current');
  fetchWithTimeout=async()=>{throw new TypeError('Failed to fetch')};
  await requestCancelCard('current');
  console.log(JSON.stringify({toast:lastToast,retained:!!nodes['card-current']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"toast": "暂时无法删除任务，请稍后重试。", "retained": True}


@pytest.mark.parametrize("continue_first", [True, False])
def test_continue_failure_and_cancel_success_finish_cleanup_in_either_order(continue_first):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'));
  const choice=nodes.vbSub.videoChoice;
  const cancel=requestCancelCard('current');
  if(CONTINUE_FIRST){gateRelease(null);await resume;reply(deleteResponse());await cancel}
  else{reply(deleteResponse());await cancel;gateRelease(null);await resume}
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,oldCard:!!nodes['card-old'],pending:'resumePending' in choice}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("CONTINUE_FIRST", str(continue_first).lower()))
    assert result == {"scene": "first", "locked": False, "remaining": [],
                      "top": None, "oldCard": True, "pending": False}


def test_continue_exception_after_cancel_hands_top_to_remaining_task():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('other','另一视频.mp4');
  activeJobs.other.lastState={status:'running'};ids=['current','other','old'];
  nodes['card-old']=restoredInterrupted('card-old');showVideoBox('当前视频.mp4','处理中','current');
  const resume=resumeInterruptedJob('old',element('resume'));
  await requestCancelCard('current');
  fetch=async()=>{throw new Error('模拟继续失败')};gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,name:nodes.vbName.textContent,oldCard:!!nodes['card-old']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "remaining": ["other"],
                      "top": "other", "name": "另一视频.mp4", "oldCard": True}


@pytest.mark.parametrize("status", ["interrupted", "cancelled"])
def test_terminal_notification_before_delete_still_locks_the_resumed_job(status):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'));
  const cancel=requestCancelCard('current');
  applyTaskState('current',{status:STATUS,revision:1,actions:{}});
  reply(deleteResponse());await cancel;gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)))
    assert result == {"scene": "processing", "locked": True, "remaining": ["old"],
                      "top": "old", "buttonDisabled": True}


@pytest.mark.parametrize("status", ["done", "partial"])
@pytest.mark.parametrize("entry", ["recheck", "resume"])
def test_direct_finished_resume_keeps_other_running_task_locked(status, entry):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('other','另一视频.mp4');
  activeJobs.other.lastState={status:'running'};nodes['card-old']=restoredInterrupted('card-old');
  ids=['current','other','old'];showVideoBox('当前视频.mp4','处理中','current');
  let recheck,reply;
  fetch=()=>new Promise(resolve=>{recheck=resolve});
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:ENTRY==='recheck',exportOnly:ENTRY==='resume'});
  const cancel=requestCancelCard('current');
  recheck({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{},failed_count:1},details:{}})});
  await resume;reply(deleteResponse());await cancel;
  console.log(JSON.stringify({locked:settingsLocked,buttonDisabled:sbtn.disabled,
    top:nodes.vbSub.videoChoice.jobId,otherCard:!!nodes['card-other'],other:!!activeJobs.other}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)).replace("ENTRY", json.dumps(entry)))
    assert result == {"locked": True, "buttonDisabled": True, "top": "old",
                      "otherCard": True, "other": True}


@pytest.mark.parametrize("action", ["retry", "accept"])
def test_partial_action_waiting_is_left_in_place_when_another_task_is_cancelled(action):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('partial','部分完成.mp4');
  activeJobs.partial.restoredStatus='partial';
  activeJobs.partial.partialState={failed_count:2};
  const original=activeJobs.partial;ids=['current','partial'];
  showVideoBox('当前视频.mp4','处理中','current');
  let reply;fetch=()=>new Promise(resolve=>{reply=resolve});
  const button=element('partial-button');
  const pendingAction=requestPartialAction('partial',ACTION,button);
  await requestCancelCard('current');
  const snapshot={same:activeJobs.partial===original,card:!!nodes['card-partial'],
    locked:settingsLocked,remaining:Object.keys(activeJobs),pending:!!activeJobs.partial.partialActionPending,
    buttonDisabled:button.disabled,scene};
  if(ACTION==='retry')gateRelease(null);else reply({ok:false,json:async()=>({})});
  await pendingAction;console.log(JSON.stringify({...snapshot,
    after:{locked:settingsLocked,pending:activeJobs.partial.partialActionPending,buttonDisabled:button.disabled}}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ACTION", json.dumps(action)))
    assert result == {"same": True, "card": True, "locked": True,
                      "remaining": ["partial"], "pending": True, "buttonDisabled": True, "scene": "first",
                      "after": {"locked": False, "pending": False, "buttonDisabled": False}}


def test_failed_cancel_during_continue_does_not_remove_current_task():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');
  const resume=resumeInterruptedJob('old',element('resume'));const choice=nodes.vbSub.videoChoice;
  fetchWithTimeout=async()=>({ok:false,json:async()=>({})});
  await requestCancelCard('current');gateRelease(null);await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,card:!!nodes['card-current'],pending:'resumePending' in choice}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "remaining": ["current"],
                      "top": "current", "card": True, "pending": False}


def test_continue_succeeds_before_cancel_response_and_keeps_its_top():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'));const choice=nodes.vbSub.videoChoice;
  const cancel=requestCancelCard('current');gateRelease({});await resume;
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,pending:'resumePending' in choice}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "remaining": ["old"],
                      "top": "old", "pending": False}


def test_gate_exception_after_cancel_still_finishes_cleanup():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');
  const resume=resumeInterruptedJob('old',element('resume'));const choice=nodes.vbSub.videoChoice;
  await requestCancelCard('current');gateReject(new Error('模拟检测异常'));
  let rejected=false;try{await resume}catch(error){rejected=true}
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,pending:'resumePending' in choice,rejected}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "remaining": [],
                      "top": None, "pending": False, "rejected": True}


def test_new_running_task_without_first_state_can_receive_top():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('other','另一视频.mp4');
  activeJobs.other.disconnect=()=>{};ids=['current','other'];
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  console.log(JSON.stringify({top:nodes.vbSub.videoChoice.jobId,name:nodes.vbName.textContent,
    locked:settingsLocked,other:!!activeJobs.other}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"top": "other", "name": "另一视频.mp4", "locked": True, "other": True}


@pytest.mark.parametrize("status", ["done", "partial"])
@pytest.mark.parametrize("entry", ["recheck", "resume"])
def test_direct_finished_resume_does_not_overwrite_later_selection(status, entry):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');addJobCard('other','另一视频.mp4');
  activeJobs.other.lastState={status:'running'};nodes['card-old']=restoredInterrupted('card-old');
  ids=['current','other','old'];showVideoBox('当前视频.mp4','处理中','current');
  let recheck,reply;fetch=()=>new Promise(resolve=>{recheck=resolve});
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:ENTRY==='recheck',exportOnly:ENTRY==='resume'});
  const cancel=requestCancelCard('current');
  showVideoBox('新选择.mp4','正在检测连接',null);sbtn.disabled=true;
  recheck({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{},failed_count:1},details:{}})});
  await resume;reply(deleteResponse());await cancel;
  console.log(JSON.stringify({locked:settingsLocked,buttonDisabled:sbtn.disabled,
    top:nodes.vbSub.videoChoice.jobId,name:nodes.vbName.textContent,other:!!activeJobs.other}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)).replace("ENTRY", json.dumps(entry)))
    assert result == {"locked": True, "buttonDisabled": True, "top": None,
                      "name": "新选择.mp4", "other": True}


def test_export_only_continue_after_cancel_never_checks_the_model_or_connection():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply,request;
  fetch=(url,opts)=>{request={url,body:JSON.parse(opts.body)};return new Promise(resolve=>{reply=resolve})};
  const resume=resumeInterruptedJob('old',element('resume'),{exportOnly:true});
  await requestCancelCard('current');reply({ok:true,json:async()=>({ok:true,status:'running',config:{}})});await resume;
  console.log(JSON.stringify({gateCalls,request,scene,top:nodes.vbSub.videoChoice.jobId,locked:settingsLocked}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"gateCalls": 0, "request": {"url": "/api/jobs/old/resume", "body": {}},
                      "scene": "processing", "top": "old", "locked": True}


def test_finished_card_stays_but_input_resets_after_last_other_task_is_cancelled():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','仍在运行.mp4');activeJobs.current.lastState={status:'running'};
  addJobCard('done','已完成.mp4');
  nodes['step-done']=element('step-done');ids=['current','done'];
  showVideoBox('已完成.mp4','处理中','done');
  applyTaskState('done',{status:'done',revision:1,output_ready:true});
  if(scene!=='processing'||!settingsLocked||!nodes['card-done'].classList.contains('job-card-done'))
    throw new Error('没有走到一项完成、另一项仍运行的页面路径');
  await requestCancelCard('current');
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,name:nodes.vbName.textContent,doneCard:!!nodes['card-done']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "remaining": [],
                      "top": None, "name": "", "doneCard": True}


@pytest.mark.parametrize("status", ["error", "interrupted"])
def test_terminal_top_stays_visible_and_unlocks_after_last_other_task_is_cancelled(status):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','仍在运行.mp4');activeJobs.current.lastState={status:'running'};
  addJobCard('terminal','已停止.mp4');
  ids=['current','terminal'];showVideoBox('已停止.mp4','处理中','terminal');
  applyTaskState('terminal',{status:STATUS,revision:1,message:'处理失败',result:{output_ready:false},actions:{resume_action:'retry'}});
  if(activeJobs.terminal||scene!=='processing'||!settingsLocked)
    throw new Error('没有走到顶部终态、另一项仍运行的页面路径');
  await requestCancelCard('current');
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,name:nodes.vbName.textContent,terminalCard:!!nodes['card-terminal']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)))
    assert result == {"scene": "done", "locked": False, "remaining": [],
                      "top": "terminal", "name": "已停止.mp4", "terminalCard": True}


def test_continue_after_interrupted_notification_and_failed_cancel_locks_the_resumed_job():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'));
  const cancel=requestCancelCard('current');
  applyTaskState('current',{status:'interrupted',revision:1,actions:{}});
  if(settingsLocked)throw new Error('没有走到中断通知先到并解锁的路径');
  reply({ok:false,json:async()=>({})});await cancel;
  gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,remaining:Object.keys(activeJobs),
    top:nodes.vbSub.videoChoice.jobId,buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "remaining": ["old"],
                      "top": "old", "buttonDisabled": True}


def test_continue_old_card_after_completed_cancel_locks_the_resumed_job():
    result = run_page_functions(r"""
(async()=>{
  reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有恢复旧中断卡');
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  if(scene!=='first'||settingsLocked)throw new Error('取消后没有回到可选片状态');
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old",
                      "remaining": ["old"], "buttonDisabled": True}


def test_continue_old_card_after_cancel_blocks_drop_without_removing_running_card():
    result = run_page_functions(r"""
(async()=>{
  reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  _vb.listeners.drop({preventDefault(){},dataTransfer:{files:[{name:'新视频.mp4',size:1048576}]}});
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    oldRunning:!!activeJobs.old,oldCard:!!nodes['card-old'],name:nodes.vbName.textContent}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old",
                      "oldRunning": True, "oldCard": True, "name": "旧视频.mp4"}


@pytest.mark.parametrize("status", ["done", "partial"])
@pytest.mark.parametrize("initially_locked", [False, True])
def test_direct_terminal_preserves_existing_lock_when_other_task_running(status, initially_locked):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','仍在运行.mp4');activeJobs.current.lastState={status:'running'};
  nodes['card-old']=restoredInterrupted('card-old');ids=['current','old'];
  State.videoFile=null;settingsLocked=INITIALLY_LOCKED;sbtn.disabled=INITIALLY_LOCKED;
  showVideoBox('仍在运行.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');
  fetch=async()=>({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{}},details:{video_filename:'旧视频.mp4',failed_count:1}})});
  await resumeInterruptedJob('old',element('resume'),{recheck:true});
  const beforeCancelReply={locked:settingsLocked,otherRunning:!!activeJobs.current};
  reply({ok:false,json:async()=>({})});await cancel;
  console.log(JSON.stringify({beforeCancelReply,locked:settingsLocked,otherRunning:!!activeJobs.current}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)).replace("INITIALLY_LOCKED", str(initially_locked).lower()))
    assert result == {"beforeCancelReply": {"locked": initially_locked, "otherRunning": True},
                      "locked": initially_locked, "otherRunning": True}


def test_cancel_starts_before_continue_then_continue_fails_still_cleans_up():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');
  const resume=resumeInterruptedJob('old',element('resume'));
  reply(deleteResponse());await cancel;gateRelease(null);await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),oldCard:!!nodes['card-old']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "top": None,
                      "remaining": [], "oldCard": True}


def test_cancel_starts_before_continue_and_notification_arrives_first():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');const resume=resumeInterruptedJob('old',element('resume'));
  applyTaskState('current',{status:'interrupted',revision:1,actions:{}});
  reply(deleteResponse());await cancel;gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old",
                      "remaining": ["old"], "buttonDisabled": True}


@pytest.mark.parametrize("entry", ["recheck", "resume"])
@pytest.mark.parametrize("status", ["done", "partial"])
def test_cancel_last_task_after_continue_keeps_partial_or_resets_finished_input(entry, status):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');activeJobs.current.lastState={status:'running'};
  nodes['card-old']=restoredInterrupted('card-old');nodes['step-old']=element('step-old');
  ids=['current','old'];showVideoBox('当前视频.mp4','处理中','current');
  let reply,finish;fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  fetch=()=>new Promise(resolve=>{finish=resolve});
  const cancel=requestCancelCard('current');
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:ENTRY==='recheck',exportOnly:ENTRY==='resume'});
  finish({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{},output_ready:true},details:{video_filename:'旧视频.mp4'}})});
  await resume;const lockedWhileCurrentRunning=settingsLocked;
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({scene,locked:settingsLocked,lockedWhileCurrentRunning,
    top:nodes.vbSub.videoChoice.jobId,name:nodes.vbName.textContent,
    remaining:Object.keys(activeJobs),terminalCard:nodes['card-old'].classList.contains('job-card-'+STATUS)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ENTRY", json.dumps(entry)).replace("STATUS", json.dumps(status)))
    partial = status == "partial"
    assert result == {"scene": "done" if partial else "first", "locked": False, "lockedWhileCurrentRunning": True,
                      "top": "old" if partial else None, "name": "旧视频.mp4" if partial else "",
                      "remaining": ["old"] if partial else [], "terminalCard": True}


def test_old_cancel_does_not_finish_a_later_start_with_the_same_task_id():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');activeJobs.current.lastState={status:'running'};
  nodes['card-old']=restoredInterrupted('card-old');nodes['step-old']=element('step-old');
  ids=['current','old'];showVideoBox('当前视频.mp4','处理中','current');
  let reply,finish;fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  fetch=()=>new Promise(resolve=>{finish=resolve});
  const cancel=requestCancelCard('current');
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:true});
  finish({ok:true,json:async()=>({state:{job_id:'old',status:'done',actions:{},output_ready:true},details:{video_filename:'旧视频.mp4'}})});
  await resume;const finishedChoice=nodes.vbSub.videoChoice;
  State.videoFile={name:'旧视频.mp4'};startJob();
  if(nodes.vbSub.videoChoice===finishedChoice||nodes.vbSub.videoChoice.jobId!=='old'||!sbtn.disabled)
    throw new Error('没有走到同编号的新开始操作');
  const laterChoice=nodes.vbSub.videoChoice;
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({sameChoice:nodes.vbSub.videoChoice===laterChoice,
    scene,locked:settingsLocked,buttonDisabled:sbtn.disabled,top:nodes.vbSub.videoChoice.jobId}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"sameChoice": True, "scene": "processing", "locked": True,
                      "buttonDisabled": True, "top": "old"}


def test_new_selection_keeps_original_unlock_behavior_when_resumed_task_finishes_partial():
    result = run_page_functions(r"""
(async()=>{
  nodes['card-old']=restoredInterrupted('card-old');ids=['old'];settingsLocked=false;scene='first';
  showVideoBox('','',null);const resume=resumeInterruptedJob('old',element('resume'));
  showVideoBox('新选择.mp4','已选择',null);setScene('selected');sbtn.disabled=false;
  gateRelease({});await resume;
  activeJobs.old.pendingDetails={failed_count:1};
  applyTaskState('old',{status:'partial',revision:1,actions:{},result:{}});
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    name:nodes.vbName.textContent,buttonDisabled:sbtn.disabled,partial:activeJobs.old?.restoredStatus}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "selected", "locked": False, "top": None,
                      "name": "新选择.mp4", "buttonDisabled": False, "partial": "partial"}


def test_idle_partial_card_keeps_original_unlocked_behavior_after_continue():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('partial','部分完成.mp4');activeJobs.partial.restoredStatus='partial';
  activeJobs.partial.partialState={failed_count:1};nodes['card-old']=restoredInterrupted('card-old');
  nodes['step-old']=element('step-old');ids=['partial','old'];
  settingsLocked=false;scene='first';showVideoBox('','',null);
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  applyTaskState('old',{status:'done',revision:1,output_ready:true});
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),partialCard:!!nodes['card-partial']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "top": None,
                      "remaining": ["partial"], "partialCard": True}


def test_partial_retry_waiting_keeps_lock_when_other_resumed_task_finishes():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('partial','部分完成.mp4');activeJobs.partial.restoredStatus='partial';
  activeJobs.partial.partialState={failed_count:1};nodes['card-old']=restoredInterrupted('card-old');
  addJobCard('other','另一视频.mp4');activeJobs.other.lastState={status:'running'};
  nodes['step-old']=element('step-old');ids=['partial','old','other'];
  settingsLocked=true;scene='processing';showVideoBox('另一视频.mp4','处理中','other');
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  const button=element('retry');const retry=requestPartialAction('partial','retry',button);
  applyTaskState('old',{status:'done',revision:1,output_ready:true});
  const snapshot={locked:settingsLocked,buttonDisabled:button.disabled,partial:!!activeJobs.partial};
  gateRelease(null);await retry;console.log(JSON.stringify(snapshot));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"locked": True, "buttonDisabled": True, "partial": True}


def test_continued_task_finishes_before_last_cancel_response():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');activeJobs.current.lastState={status:'running'};
  nodes['card-old']=restoredInterrupted('card-old');nodes['step-old']=element('step-old');ids=['current','old'];
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');const resume=resumeInterruptedJob('old',element('resume'));
  gateRelease({});await resume;
  applyTaskState('old',{status:'done',revision:1,output_ready:true});
  if(!settingsLocked||!nodes['card-old'].classList.contains('job-card-done'))
    throw new Error('没有走到旧任务先完成、另一任务仍在的路径');
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),doneCard:!!nodes['card-old']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "top": None,
                      "remaining": [], "doneCard": True}


def test_slow_restoration_of_another_partial_card_does_not_add_a_stuck_lock():
    result = run_page_functions(r"""
(async()=>{
  ids=['old','partial'];settingsLocked=false;scene='first';showVideoBox('','',null);
  let oldReply,partialReply;
  fetch=url=>{
    if(url==='/api/jobs/old')return new Promise(resolve=>{oldReply=resolve});
    if(url==='/api/jobs/partial')return new Promise(resolve=>{partialReply=resolve});
    if(url==='/api/jobs/old/resume')return Promise.resolve({ok:true,json:async()=>({ok:true,status:'running',config:{}})});
    throw new Error('意外请求 '+url);
  };
  readJobResponse=async response=>response;
  reconnectJobs();
  oldReply({kind:'ok',job:{state:{status:'interrupted',actions:{resume_action:'retry'}},details:{config:{},video_filename:'旧视频.mp4'}}});
  await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old']||nodes['card-partial'])throw new Error('没有走到另一张卡尚在恢复的路径');
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  const lockedWhileRestoring=settingsLocked;
  partialReply({kind:'ok',job:{state:{status:'partial',actions:{}},details:{video_filename:'部分完成.mp4',failed_count:1}}});
  await new Promise(resolve=>setImmediate(resolve));
  nodes['step-old']=element('step-old');applyTaskState('old',{status:'done',revision:1,output_ready:true});
  console.log(JSON.stringify({lockedWhileRestoring,locked:settingsLocked,remaining:Object.keys(activeJobs),
    partialCard:!!nodes['card-partial'],top:nodes.vbSub.videoChoice.jobId}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"lockedWhileRestoring": True, "locked": False, "remaining": ["partial"],
                      "partialCard": True, "top": None}


def test_terminal_task_waiting_for_details_does_not_prevent_locking_the_resumed_job():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('partial','部分完成.mp4');activeJobs.partial.terminal=true;
  nodes['card-old']=restoredInterrupted('card-old');ids=['partial','old'];
  settingsLocked=false;scene='first';showVideoBox('','',null);
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"locked": True, "top": "old", "remaining": ["partial", "old"]}


@pytest.mark.parametrize("cancel_first", [True, False])
@pytest.mark.parametrize("cancel_success", [True, False])
def test_interrupted_then_resume_before_cancel_reply_keeps_resume_locked(cancel_first, cancel_success):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  showVideoBox('当前视频.mp4','处理中','current');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  let cancel,resume;
  if(CANCEL_FIRST){cancel=requestCancelCard('current');resume=resumeInterruptedJob('old',element('resume'))}
  else{resume=resumeInterruptedJob('old',element('resume'));cancel=requestCancelCard('current')}
  applyTaskState('current',{status:'interrupted',revision:1,actions:{}});
  if(settingsLocked)throw new Error('没有走到中断后先解锁的路径');
  gateRelease({});await resume;
  const lockedBeforeReply=settingsLocked;
  reply(deleteResponse(CANCEL_SUCCESS));await cancel;
  console.log(JSON.stringify({lockedBeforeReply,locked:settingsLocked,scene,
    remaining:Object.keys(activeJobs),top:nodes.vbSub.videoChoice.jobId,
    oldCard:!!nodes['card-old'],currentCard:!!nodes['card-current']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("CANCEL_FIRST", str(cancel_first).lower()).replace("CANCEL_SUCCESS", str(cancel_success).lower()))
    assert result == {"lockedBeforeReply": True, "locked": True, "scene": "processing",
                      "remaining": ["old"], "top": "old", "oldCard": True,
                      "currentCard": not cancel_success}


MULTIPLE_INTERRUPTED_SCENARIO = r"""
(async()=>{
  ids=['old','otherold'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old']||!nodes['card-otherold'])throw new Error('没有恢复两张旧中断卡');
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');settingsLocked=true;
  await requestCancelCard('current');const afterCancel=settingsLocked;
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  const afterResume=settingsLocked;nodes['step-old']=element('step-old');
  applyTaskState('old',{status:'done',revision:1,output_ready:true});
  console.log(JSON.stringify({afterCancel,afterResume,afterDone:settingsLocked,scene,top:nodes.vbSub.videoChoice.jobId,
    oldCard:!!nodes['card-old'],otherOldCard:!!nodes['card-otherold']}));
})().catch(error=>{console.error(error);process.exitCode=1});
"""


def test_cancel_with_two_interrupted_cards_then_continue_unlocks_after_completion():
    result = run_page_functions(MULTIPLE_INTERRUPTED_SCENARIO)
    assert result == {"afterCancel": False, "afterResume": True, "afterDone": False, "scene": "first", "top": None,
                      "oldCard": True, "otherOldCard": True}


def test_continue_locks_only_after_a_successful_gate_retry():
    result = run_page_functions(r"""
(async()=>{
  reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  const first=resumeInterruptedJob('old',element('resume1'));gateRelease(null);await first;
  if(settingsLocked)throw new Error('连接检查失败时不应锁定');
  const second=resumeInterruptedJob('old',element('resume2'));gateRelease({});await second;
  console.log(JSON.stringify({locked:settingsLocked,scene,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"locked": True, "scene": "processing", "top": "old", "remaining": ["old"]}


def test_cancel_then_restart_error_card_locks_the_running_job():
    result = run_page_functions(r"""
(async()=>{
  nodes['card-error']=element('card-error');nodes['card-error'].classList.add('job-card-error-terminal');
  addJobCard('current','当前视频.mp4');ids=['current'];
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  const resume=resumeInterruptedJob('error',element('restart'));gateRelease({});await resume;
  console.log(JSON.stringify({locked:settingsLocked,scene,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"locked": True, "scene": "processing", "top": "error", "remaining": ["error"]}


@pytest.mark.parametrize("entry", ["recheck", "resume"])
def test_cancel_finishes_before_direct_done_preserves_card_and_clears_input(entry):
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','当前视频.mp4');ids=['current','old'];nodes['card-old']=restoredInterrupted('card-old');
  nodes['step-old']=element('step-old');showVideoBox('当前视频.mp4','处理中','current');
  let finish;fetch=()=>new Promise(resolve=>{finish=resolve});
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:ENTRY==='recheck',exportOnly:ENTRY==='resume'});
  await requestCancelCard('current');
  finish({ok:true,json:async()=>({state:{job_id:'old',status:'done',actions:{},output_ready:true},details:{video_filename:'旧视频.mp4'}})});
  await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),doneCard:nodes['card-old'].classList.contains('job-card-done')}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ENTRY", json.dumps(entry)))
    assert result == {"scene": "first", "locked": False, "top": None, "remaining": [], "doneCard": True}


@pytest.mark.parametrize("entry", ["recheck", "resume"])
@pytest.mark.parametrize("status", ["done", "partial"])
def test_later_selection_after_cancel_is_not_overwritten_by_direct_result(entry, status):
    result = run_page_functions(r"""
(async()=>{
  reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  let finish;fetch=()=>new Promise(resolve=>{finish=resolve});
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:ENTRY==='recheck',exportOnly:ENTRY==='resume'});
  showVideoBox('新选择.mp4','已选择',null);setScene('selected');sbtn.disabled=false;
  const selected=nodes.vbSub.videoChoice;
  finish({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{},failed_count:1},details:{video_filename:'旧视频.mp4'}})});
  await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    name:nodes.vbName.textContent,sameChoice:nodes.vbSub.videoChoice===selected,buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ENTRY", json.dumps(entry)).replace("STATUS", json.dumps(status)))
    assert result == {"scene": "selected", "locked": False, "top": None,
                      "name": "新选择.mp4", "sameChoice": True, "buttonDisabled": False}


NEW_SELECTION_DURING_UPLOAD = r"""
async function prepareNewSelection(){
  settingsLocked=false;scene='first';
  selectFile({name:'原视频.mp4',size:1048576});
  const start=startJob();gateRelease({});await start;
  if(!lastXHR||!settingsLocked)throw new Error('没有走到原视频上传等待');
  // 用户点击现有“换一个”后选择下一段视频。
  State.videoFile=null;State.sourceUrl=null;State.localPath=null;State.doneJobConfig=null;
  uri.value='';lpi.value='';df.style.display='none';showVideoBox('','');setScene('first');refreshStartBtn();
  selectFile({name:'新视频.mp4',size:1048576});
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'current'});lastXHR.handlers.load();
  if(!activeJobs.current||nodes.vbName.textContent!=='新视频.mp4')throw new Error('没有走到旧任务建卡、新选择保留');
}
"""


def test_cancel_older_upload_keeps_new_selection_and_unlocks_settings():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();const selected=nodes.vbSub.videoChoice;
  await requestCancelCard('current');
  console.log(JSON.stringify({scene,locked:settingsLocked,name:nodes.vbName.textContent,
    sameChoice:nodes.vbSub.videoChoice===selected,buttonDisabled:sbtn.disabled,remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "selected", "locked": False, "name": "新视频.mp4",
                      "sameChoice": True, "buttonDisabled": False, "remaining": []}


def test_cancel_older_upload_after_user_clears_new_selection_unlocks():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');
  nodes.videoChangeBtn.listeners.click();const selected=nodes.vbSub.videoChoice;
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({scene,locked:settingsLocked,name:nodes.vbName.textContent,
    sameChoice:nodes.vbSub.videoChoice===selected,buttonDisabled:sbtn.disabled,remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "name": "",
                      "sameChoice": True, "buttonDisabled": False, "remaining": []}


@pytest.mark.parametrize("try_start", [False, True])
def test_cancel_with_new_selection_then_resume_locks_the_old_card(try_start):
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();nodes['card-old']=restoredInterrupted('card-old');
  await requestCancelCard('current');
  if(TRY_START){const start=startJob();gateRelease(null);await start}
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("TRY_START", str(try_start).lower()))
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"]}


def test_cancel_after_selection_was_cleared_then_resume_locks_the_old_card():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();nodes['card-old']=restoredInterrupted('card-old');let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');nodes.videoChangeBtn.listeners.click();
  reply(deleteResponse());await cancel;
  const afterCancel=settingsLocked;
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    afterCancel,remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old",
                      "afterCancel": False, "remaining": ["old"]}


def test_cancel_during_new_detection_failure_then_resume_locks_the_old_card():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();nodes['card-old']=restoredInterrupted('card-old');
  const start=startJob();await requestCancelCard('current');gateRelease(null);await start;
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"]}


def test_new_submission_after_cancel_starts_new_video():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();const start=startJob();await requestCancelCard('current');
  gateRelease({});await start;
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'new'});lastXHR.handlers.load();
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "new", "remaining": ["new"]}


@pytest.mark.parametrize("status", ["done", "partial"])
@pytest.mark.parametrize("upload_success", [False, True])
def test_direct_terminal_does_not_hide_new_upload_still_waiting(status, upload_success):
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  await prepareNewSelection();const start=startJob();gateRelease({});await start;
  const pendingUpload=lastXHR;
  if(!sbtn.disabled)throw new Error('没有走到新视频上传等待');
  await requestCancelCard('current');
  fetch=async()=>({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{}},details:{video_filename:'旧视频.mp4',failed_count:1}})});
  await resumeInterruptedJob('old',element('resume'),{recheck:true});
  const beforeReply={scene,uploadStillPending:lastXHR===pendingUpload,
    updatedCard:nodes['card-old'].classList.contains(STATUS==='done'?'job-card-done':'job-card-partial')};
  pendingUpload.status=UPLOAD_SUCCESS?200:500;pendingUpload.responseText=UPLOAD_SUCCESS?JSON.stringify({id:'new'}):'{}';
  pendingUpload.handlers.load();
  console.log(JSON.stringify({beforeReply,scene,newCard:!!nodes['card-new'],oldCard:!!nodes['card-old']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)).replace("UPLOAD_SUCCESS", str(upload_success).lower()))
    assert result == {"beforeReply": {"scene": "selected", "uploadStillPending": True, "updatedCard": True},
                      "scene": "selected", "newCard": upload_success, "oldCard": True}


def test_new_task_finishes_after_cancel_then_resume_locks_the_old_card():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有恢复旧中断卡');
  await prepareNewSelection();await requestCancelCard('current');
  const start=startJob();gateRelease({});await start;
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'new'});lastXHR.handlers.load();
  nodes['step-new']=element('step-new');
  applyTaskState('new',{status:'done',revision:1,output_ready:true});
  if(activeJobs.new)throw new Error('新任务没有走到完成终态');
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"]}


def test_new_task_finishes_without_cancel_then_resume_locks_the_old_card():
    result = run_page_functions(r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有恢复旧中断卡');
  settingsLocked=false;scene='first';selectFile({name:'新视频.mp4',size:1048576});
  const start=startJob();gateRelease({});await start;
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'new'});lastXHR.handlers.load();
  nodes['step-new']=element('step-new');
  applyTaskState('new',{status:'done',revision:1,output_ready:true});
  if(activeJobs.new)throw new Error('新任务没有走到完成终态');
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"]}


@pytest.mark.parametrize("status", ["done", "partial"])
def test_direct_terminal_after_other_task_done_keeps_later_selection(status):
    result = run_page_functions(r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有恢复旧中断卡');
  settingsLocked=false;scene='first';selectFile({name:'已完成.mp4',size:1048576});
  const start=startJob();gateRelease({});await start;
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'new'});lastXHR.handlers.load();
  nodes['step-new']=element('step-new');nodes['step-old']=element('step-old');
  applyTaskState('new',{status:'done',revision:1,output_ready:true});
  if(scene!=='first'||!nodes['card-new'])throw new Error('完成后应保留卡片并自动恢复投料框');
  let reply;fetch=()=>new Promise(resolve=>{reply=resolve});
  const resume=resumeInterruptedJob('old',element('resume'),{recheck:true});
  selectFile({name:'后来选的视频.mp4',size:1048576});
  const selected=nodes.vbSub.videoChoice;
  reply({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{}},details:{video_filename:'旧视频.mp4',failed_count:1}})});
  await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,sameChoice:nodes.vbSub.videoChoice===selected,
    name:nodes.vbName.textContent,updatedCard:nodes['card-old'].classList.contains(STATUS==='done'?'job-card-done':'job-card-partial')}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)))
    assert result == {"scene": "selected", "locked": False, "sameChoice": True,
                      "name": "后来选的视频.mp4", "updatedCard": True}


def test_restored_task_blocks_drop_until_it_finishes_and_then_accepts_a_new_file():
    result = run_page_functions(r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有恢复旧中断卡');
  settingsLocked=false;scene='first';
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  const dropNew=()=>_vb.listeners.drop({preventDefault(){},dataTransfer:{files:[{name:'新视频.mp4',size:1048576}]}});
  dropNew();
  if(!settingsLocked||scene!=='processing'||nodes.vbSub.videoChoice.jobId!=='old')
    throw new Error('还在处理时不应换片');
  applyTaskState('old',{status:'done',revision:1,result:{},actions:{}});
  dropNew();
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),name:nodes.vbName.textContent}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "selected", "locked": False, "top": None,
                      "remaining": [], "name": "新视频.mp4"}


def test_cancel_older_upload_preserves_new_start_until_its_gate_fails():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();const newStart=startJob();
  const selected=nodes.vbSub.videoChoice;await requestCancelCard('current');
  const whileWaiting={locked:settingsLocked,buttonDisabled:sbtn.disabled,sameChoice:nodes.vbSub.videoChoice===selected};
  gateRelease(null);await newStart;
  console.log(JSON.stringify({whileWaiting,lockedAfterFailure:settingsLocked,buttonDisabled:sbtn.disabled,
    name:nodes.vbName.textContent,sameChoice:nodes.vbSub.videoChoice===selected}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"whileWaiting": {"locked": True, "buttonDisabled": True, "sameChoice": True},
                      "lockedAfterFailure": False, "buttonDisabled": False, "name": "新视频.mp4", "sameChoice": True}


def test_cancel_older_upload_preserves_new_upload_until_it_fails():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();const newStart=startJob();gateRelease({});await newStart;
  const selected=nodes.vbSub.videoChoice,newUpload=lastXHR;
  await requestCancelCard('current');
  const whileWaiting={locked:settingsLocked,buttonDisabled:sbtn.disabled,sameChoice:nodes.vbSub.videoChoice===selected};
  newUpload.status=500;newUpload.responseText='{}';newUpload.handlers.load();
  console.log(JSON.stringify({whileWaiting,lockedAfterFailure:settingsLocked,buttonDisabled:sbtn.disabled,
    name:nodes.vbName.textContent,sameChoice:nodes.vbSub.videoChoice===selected}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"whileWaiting": {"locked": True, "buttonDisabled": True, "sameChoice": True},
                      "lockedAfterFailure": False, "buttonDisabled": False, "name": "新视频.mp4", "sameChoice": True}


def test_new_gate_failure_before_older_cancel_reply_still_unlocks_after_cancel():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const newStart=startJob(),selected=nodes.vbSub.videoChoice;
  const cancel=requestCancelCard('current');gateRelease(null);await newStart;
  const lockedBeforeReply=settingsLocked;
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({lockedBeforeReply,locked:settingsLocked,buttonDisabled:sbtn.disabled,
    name:nodes.vbName.textContent,sameChoice:nodes.vbSub.videoChoice===selected}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"lockedBeforeReply": True, "locked": False, "buttonDisabled": False,
                      "name": "新视频.mp4", "sameChoice": True}


@pytest.mark.parametrize("status", ["interrupted", "cancelled"])
def test_old_task_notice_does_not_enable_new_start_button(status):
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const newStart=startJob(),selected=nodes.vbSub.videoChoice;
  const cancel=requestCancelCard('current');
  applyTaskState('current',{status:STATUS,revision:1,actions:{}});
  const afterNotice={locked:settingsLocked,buttonDisabled:sbtn.disabled};
  reply(deleteResponse());await cancel;
  console.log(JSON.stringify({afterNotice,buttonDisabled:sbtn.disabled,
    sameChoice:nodes.vbSub.videoChoice===selected,name:nodes.vbName.textContent}));
  gateRelease(null);await newStart;
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)))
    # 原有状态通知可能解锁，但不能把正在检测的新任务按钮重新启用。
    assert result == {"afterNotice": {"locked": False, "buttonDisabled": True},
                      "buttonDisabled": True, "sameChoice": True, "name": "新视频.mp4"}


def test_new_gate_failure_does_not_unlock_an_older_upload_still_waiting():
    result = run_page_functions(r"""
(async()=>{
  settingsLocked=false;scene='first';selectFile({name:'原视频.mp4',size:1048576});
  const first=startJob();gateRelease({});await first;
  if(!lastXHR||!settingsLocked)throw new Error('旧上传未进入等待');
  State.videoFile=null;State.sourceUrl=null;State.localPath=null;State.doneJobConfig=null;
  uri.value='';lpi.value='';df.style.display='none';showVideoBox('','');setScene('first');refreshStartBtn();
  selectFile({name:'新视频.mp4',size:1048576});
  const second=startJob();gateRelease(null);await second;
  const lockedBeforeOldResponse=settingsLocked;
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'current'});lastXHR.handlers.load();
  console.log(JSON.stringify({lockedBeforeOldResponse,locked:settingsLocked,olderRunning:!!activeJobs.current,
    name:nodes.vbName.textContent,buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"lockedBeforeOldResponse": True, "locked": True, "olderRunning": True,
                      "name": "新视频.mp4", "buttonDisabled": False}


@pytest.mark.parametrize("status", ["done", "partial"])
def test_direct_result_after_cancel_only_keeps_the_partial_video_box(status):
    result = run_page_functions(r"""
(async()=>{
  reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');await requestCancelCard('current');
  fetch=async()=>({ok:true,json:async()=>({state:{job_id:'old',status:STATUS,actions:{},failed_count:1},details:{video_filename:'旧视频.mp4'}})});
  const resumed=await resumeInterruptedJob('old',element('resume'),{exportOnly:true});
  console.log(JSON.stringify({resumed,scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    name:nodes.vbName.textContent,card:!!nodes['card-old']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("STATUS", json.dumps(status)))
    partial = status == "partial"
    assert result == {"resumed": True, "scene": "done" if partial else "first", "locked": False,
                      "top": "old" if partial else None, "name": "旧视频.mp4" if partial else "", "card": True}


@pytest.mark.parametrize("cancel_reply_first", [True, False])
def test_cancel_requested_before_new_start_keeps_selection_and_eventually_unlocks(cancel_reply_first):
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');
  const newStart=startJob(),selected=nodes.vbSub.videoChoice;
  if(CANCEL_REPLY_FIRST){reply(deleteResponse());await cancel;gateRelease(null);await newStart}
  else{gateRelease(null);await newStart;reply(deleteResponse());await cancel}
  console.log(JSON.stringify({scene,locked:settingsLocked,name:nodes.vbName.textContent,
    buttonDisabled:sbtn.disabled,sameChoice:nodes.vbSub.videoChoice===selected,remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("CANCEL_REPLY_FIRST", str(cancel_reply_first).lower()))
    assert result == {"scene": "selected", "locked": False, "name": "新视频.mp4",
                      "buttonDisabled": False, "sameChoice": True, "remaining": []}


@pytest.mark.parametrize("entry", ["url", "local"])
def test_cancel_older_task_keeps_new_link_or_local_path_and_unlocks(entry):
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  await prepareNewSelection();setScene('first');
  if(ENTRY==='url'){uri.value='https://example.invalid/new';uri.listeners.input()}
  else{lpi.value='/isolated/new.mp4';lpi.listeners.input()}
  const selected=nodes.vbSub.videoChoice;await requestCancelCard('current');
  console.log(JSON.stringify({scene,locked:settingsLocked,sameChoice:nodes.vbSub.videoChoice===selected,
    sourceUrl:State.sourceUrl,localPath:State.localPath,buttonDisabled:sbtn.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ENTRY", json.dumps(entry)))
    assert result == {"scene": "first", "locked": False, "sameChoice": True,
                      "sourceUrl": "https://example.invalid/new" if entry == "url" else None,
                      "localPath": "/isolated/new.mp4" if entry == "local" else None,
                      "buttonDisabled": False}


def test_cancel_with_new_link_then_blur_and_resume_locks_the_old_card():
    result = run_page_functions(NEW_SELECTION_DURING_UPLOAD + r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有进入恢复旧中断卡的页面路径');
  await prepareNewSelection();let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});
  const cancel=requestCancelCard('current');
  nodes.videoChangeBtn.listeners.click();uri.value='https://example.invalid/new';uri.listeners.input();
  reply(deleteResponse());await cancel;
  uri.listeners.change();
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"]}


@pytest.mark.parametrize("entry", ["file", "url", "local"])
def test_select_new_input_after_cancel_then_resume_locks_the_old_card(entry):
    result = run_page_functions(r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old'])throw new Error('没有恢复旧中断卡');
  addJobCard('current','当前视频.mp4');activeJobs.current.lastState={status:'running'};
  State.videoFile=null;showVideoBox('当前视频.mp4','处理中','current');
  await requestCancelCard('current');
  if(scene!=='first'||settingsLocked)throw new Error('取消后没有回到选片并解锁');
  if(ENTRY==='file')selectFile({name:'新视频.mp4',size:1048576});
  else if(ENTRY==='url'){uri.value='https://example.invalid/new';uri.listeners.input();uri.listeners.change()}
  else{lpi.value='/isolated/new.mp4';lpi.listeners.input()}
  const resume=resumeInterruptedJob('old',element('resume'));gateRelease({});await resume;
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs)}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ENTRY", json.dumps(entry)))
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"]}


def test_select_new_file_after_cancel_then_find_old_task_finished_shows_result():
    result = run_page_functions(r"""
(async()=>{
  ids=['old'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  addJobCard('current','当前视频.mp4');activeJobs.current.lastState={status:'running'};
  State.videoFile=null;showVideoBox('当前视频.mp4','处理中','current');
  await requestCancelCard('current');selectFile({name:'新视频.mp4',size:1048576});
  nodes['step-old']=element('step-old');
  fetch=async()=>({ok:true,json:async()=>({state:{job_id:'old',status:'done',actions:{}},details:{video_filename:'旧视频.mp4'}})});
  await resumeInterruptedJob('old',element('resume'),{recheck:true});
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    doneCard:nodes['card-old'].classList.contains('job-card-done')}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"scene": "first", "locked": False, "top": None, "doneCard": True}


@pytest.mark.parametrize("cancel_first", [True, False])
@pytest.mark.parametrize("reply_first", [True, False])
@pytest.mark.parametrize("cancel_success", [True, False])
def test_two_restored_interrupted_cards_during_cancel_continue_overlap(cancel_first, reply_first, cancel_success):
    result = run_page_functions(r"""
(async()=>{
  ids=['old','otherold'];reconnectJobs();await new Promise(resolve=>setImmediate(resolve));
  if(!nodes['card-old']||!nodes['card-otherold'])throw new Error('没有恢复两张旧中断卡');
  addJobCard('current','当前视频.mp4');ids.push('current');
  showVideoBox('当前视频.mp4','处理中','current');settingsLocked=true;let reply;
  fetchWithTimeout=()=>new Promise(resolve=>{reply=resolve});let cancel,resume;
  if(CANCEL_FIRST){cancel=requestCancelCard('current');resume=resumeInterruptedJob('old',element('resume'))}
  else{resume=resumeInterruptedJob('old',element('resume'));cancel=requestCancelCard('current')}
  applyTaskState('current',{status:'interrupted',revision:1,actions:{}});
  if(REPLY_FIRST){reply(deleteResponse(CANCEL_SUCCESS));await cancel;gateRelease({});await resume}
  else{gateRelease({});await resume;reply(deleteResponse(CANCEL_SUCCESS));await cancel}
  console.log(JSON.stringify({scene,locked:settingsLocked,top:nodes.vbSub.videoChoice.jobId,
    remaining:Object.keys(activeJobs),oldCard:!!nodes['card-old'],otherCard:!!nodes['card-otherold'],
    cancelledCard:!!nodes['card-current']}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("CANCEL_FIRST", str(cancel_first).lower()).replace("REPLY_FIRST", str(reply_first).lower()).replace("CANCEL_SUCCESS", str(cancel_success).lower()))
    assert result == {"scene": "processing", "locked": True, "top": "old", "remaining": ["old"],
                      "oldCard": True, "otherCard": True, "cancelledCard": not cancel_success}


@pytest.mark.parametrize("old_status", ["partial", "error"])
@pytest.mark.parametrize("outcome", ["done", "cancel"])
def test_static_recovered_card_never_keeps_new_job_locked(old_status, outcome):
    result = run_page_functions(
        f"const oldStatus={json.dumps(old_status)}, outcome={json.dumps(outcome)};\n" + r"""
(async()=>{
  ids=['old','new'];
  addJobCard('old','旧视频.mp4');markRestoredCard('old',oldStatus);
  addJobCard('new','新视频.mp4');activeJobs.new.lastState={status:'running'};
  showVideoBox('新视频.mp4','处理中','new');setScene('processing');settingsLocked=true;
  if(outcome==='cancel')await requestCancelCard('new');
  else applyTaskState('new',{status:'done',revision:1,result:{},actions:{}});
  console.log(JSON.stringify({scene,locked:settingsLocked,oldCard:!!nodes['card-old'],
    oldStatus:activeJobs.old?.restoredStatus,top:nodes.vbSub.videoChoice.jobId}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {
        "scene": "first",
        "locked": False, "oldCard": True, "oldStatus": old_status,
        "top": None,
    }


def test_dismiss_static_partial_card_still_records_the_ignored_revision():
    result = run_page_functions(r"""
addJobCard('old','旧视频.mp4');markRestoredCard('old','partial');
activeJobs.old.partialState={retry_count:2,output_ready:true};
const ignored=[];writePartialIgnore=(id,msg,reason)=>ignored.push([id,msg.retry_count,reason]);
dismissRestoredCard('old');
console.log(JSON.stringify({ignored,card:!!nodes['card-old'],retained:!!activeJobs.old}));
""")
    assert result == {"ignored": [["old", 2, "seen_output"]], "card": False, "retained": False}


@pytest.mark.parametrize("mode", ["url", "local"])
def test_found_done_job_resets_input_and_allows_reselecting_to_run_again(mode):
    result = run_page_functions(f"const mode={json.dumps(mode)};\n" + r"""
(async()=>{
  const address=mode==='url'?'https://example.invalid/video':'/tmp/local-video.mp4';
  State.videoFile=null;settingsLocked=false;setScene('selected');
  if(mode==='url'){State.sourceUrl=address;uri.value=address}
  else{State.localPath=address;lpi.value=address}
  const sent=[];
  fetch=async(url,options)=>{
    sent.push(JSON.parse(options.body));
    return {ok:true,json:async()=>({found:true,status:'done',job_id:'old',config:{},
      video_filename:'旧视频.mp4',output_ready:true})};
  };
  const first=startJob();gateRelease({});await first;
  const held=mode==='url'?[State.sourceUrl,uri.value]:[State.localPath,lpi.value];
  const afterFirst=scene;
  if(mode==='url'){uri.value=address;uri.listeners.input();uri.listeners.change()}
  else{lpi.value=address;lpi.listeners.input()}
  State.settings.model='large-v3';
  const second=startJob();gateRelease({});await second;
  console.log(JSON.stringify({held,sent,afterFirst}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    address = "https://example.invalid/video" if mode == "url" else "/tmp/local-video.mp4"
    key = "url" if mode == "url" else "local_path"
    assert result["held"] == [None, ""] and result["afterFirst"] == "first"
    assert [body[key] for body in result["sent"]] == [address, address]
    assert json.loads(result["sent"][1]["config"])["model"] == "large-v3"


def test_restarting_failed_card_removes_old_terminal_style_and_failed_dot():
    result = run_page_functions(
        f"connectCard=({function_source('connectCard')});\n"
        + function_source("updateMilestones")
        + r"""
const location={protocol:'http:',host:'127.0.0.1'};
class WebSocket{}
function computePollDelay(){return 0}
function setTimeout(){}
addJobCard('old','旧视频.mp4');
const card=nodes['card-old'],dot=element('red-dot');
card.classList.add('job-card-error-terminal');card.classList.add('job-card-done');
dot.classList.add('failed');nodes['ms-old']={style:{},querySelectorAll:()=>[dot]};
connectCard('old');
const clearedOnConnect=!dot.classList.contains('failed');
dot.classList.add('failed');
updateMilestones('old','extract','');
console.log(JSON.stringify({clearedOnConnect,error:card.classList.contains('job-card-error-terminal'),
  done:card.classList.contains('job-card-done'),failed:dot.classList.contains('failed'),
  active:dot.classList.contains('active')}));
""")
    assert result == {"clearedOnConnect": True, "error": False, "done": False, "failed": False, "active": True}


def test_startup_recovers_jobs_while_model_and_license_checks_are_pending():
    init = HTML.split("// ============ Init ============", 1)[1].split("</script>", 1)[0]
    environment = r"""
let restoreCount=0,modelRequests=0,licenseRequests=0,releaseModel,releaseLicense,_backendReachable;
let outputDirectoryRequest=0,directoryRequests=0,releaseDirectory;
const ready=new Promise(resolve=>{releaseModel=resolve});
const license=new Promise(resolve=>{releaseLicense=resolve});
const directory=new Promise(resolve=>{releaseDirectory=resolve});
const desktopInvoke=null, startupSettingsBaseline=null, configNeedsSave=false;
const State={};
const document={addEventListener(){}};
const $=()=>({close(){}});
const sbtn={toggleAttribute(){},setAttribute(){}};
const envNeedsPrepare=()=>false,envRuntimeBlocked=()=>false;
const renderEnv=()=>{},getSimulateParam=()=>'';
async function checkLicenseStatus(){licenseRequests++;await license}
const updateBackendLists=()=>{};
const showActualOutputDirectory=()=>{};
const fetchWithTimeout=async url=>{
  if(url==='/api/data-directory'){directoryRequests++;return directory}
  return {ok:true,json:async()=>({ok:true,version:'3.10',startup:'complete',environment:{}})};
};
async function fetchModelStatus(){modelRequests++;await ready}
async function restoreActiveJobsAtStartup(){restoreCount++}
"""
    script = "\n".join([environment, function_source("loadActualOutputDirectory"), init]) + r"""
(async()=>{
  const firstPoll=pollStartup();
  await new Promise(resolve=>setImmediate(resolve));
  if(restoreCount!==1||modelRequests!==1||licenseRequests!==1)throw new Error('旧任务、模型和激活应并行查询');
  releaseLicense();
  await firstPoll;
  if(directoryRequests!==1)throw new Error('就绪后应读取一次成品目录');
  releaseModel();
  await new Promise(resolve=>setImmediate(resolve));
  await pollStartup();
  if(restoreCount!==1)throw new Error('成品目录尚未返回时也应恢复旧任务');
  if(directoryRequests!==1)throw new Error('成品目录不应在同一轮启动中重查');
  releaseDirectory({ok:true,json:async()=>({output:'/tmp/听墨成品'})});
  console.log(JSON.stringify({modelRequests,licenseRequests,restoreCount}));
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    result = subprocess.run(["node", "-e", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"modelRequests": 1, "licenseRequests": 1, "restoreCount": 1}


@pytest.mark.parametrize("accepted", [True, False])
def test_resume_only_clears_its_unsubmitted_selection_after_backend_accepts(accepted):
    result = run_page_functions(r"""
(async()=>{
  settingsLocked=false;
  nodes['card-old']=restoredInterrupted('card-old');
  selectFile({name:'还没提交.mp4'}, '/videos/还没提交.mp4');
  let reply;
  fetch=()=>new Promise(resolve=>{reply=resolve});
  const pending=resumeInterruptedJob('old',element(),{exportOnly:true});
  const before=State.videoFile.name;
  const accepted=ACCEPTED;
  reply({ok:true,json:async()=>({ok:accepted,status:'running',config:{}})});
  const resumed=await pending;
  console.log(JSON.stringify({before,resumed,draft:State.videoFile?.name||null,path:State.desktopSourcePath}));
})().catch(error=>{console.error(error);process.exitCode=1});
""".replace("ACCEPTED", json.dumps(accepted)))
    assert result == {"before": "还没提交.mp4", "resumed": accepted,
                      "draft": None if accepted else "还没提交.mp4",
                      "path": None if accepted else "/videos/还没提交.mp4"}


def test_resuming_before_model_status_arrives_can_still_show_missing_model_action():
    result = run_page_functions(r"""
let missing=null;
const showRecoveryModelMissingModal=reply=>{missing=reply.original_model};
(async()=>{
  settingsLocked=false;
  nodes['card-old']=restoredInterrupted('card-old');
  selectFile({name:'还没提交.mp4'});
  fetch=async()=>({ok:true,json:async()=>({ok:false,status:'model_missing',original_model:'large-v2'})});
  const button=element();
  const resumed=await resumeInterruptedJob('old',button,{exportOnly:true});
  console.log(JSON.stringify({resumed,missing,draft:State.videoFile.name,disabled:button.disabled}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"resumed": False, "missing": "large-v2", "draft": "还没提交.mp4", "disabled": False}


def test_waiting_for_user_choice_does_not_keep_a_cancelled_job_locked():
    result = run_page_functions(r"""
(async()=>{
  addJobCard('current','正在运行.mp4');activeJobs.current.lastState={status:'running'};
  addJobCard('partial','旧视频.mp4');markRestoredCard('partial','partial');
  activeJobs.partial.partialState={failed_count:1};
  showVideoBox('正在运行.mp4','处理中','current');
  const pending=requestPartialAction('partial','retry',element('retry'));
  await requestCancelCard('current');
  const before=settingsLocked;
  gateChoice?.(); // 账号只能翻译，检测结束；等待用户决定，用户也可以关掉弹窗。
  const offered={locked:settingsLocked,scene,card:!!nodes['card-partial']};
  gateRelease(null);await pending;
  console.log(JSON.stringify({before,offered}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"before": True, "offered": {"locked": False, "scene": "first", "card": True}}


def test_late_static_partial_card_does_not_unlock_an_upload_in_flight():
    result = run_page_functions(r"""
(async()=>{
  settingsLocked=false;scene='first';
  selectFile({name:'新视频.mp4',size:1048576});
  const pending=startJob();gateRelease({});await pending;
  if(!lastXHR||!settingsLocked)throw new Error('没有开始真实上传函数');
  addJobCard('old','旧视频.mp4');
  handlePartialState('old',{failed_count:1},false);
  const lockedWhileUploading=settingsLocked;
  lastXHR.status=200;lastXHR.responseText=JSON.stringify({id:'new'});lastXHR.handlers.load();
  console.log(JSON.stringify({lockedWhileUploading,locked:settingsLocked,scene}));
})().catch(error=>{console.error(error);process.exitCode=1});
""")
    assert result == {"lockedWhileUploading": True, "locked": True, "scene": "processing"}
