"""名称提醒：执行实际前端函数，网络和浏览器存储只用本地替身。"""

import json
import re
import subprocess
from pathlib import Path

import pytest


HTML = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text(encoding="utf-8")


def _function(name):
    match = re.search(rf"(?:async\s+)?function\s+{re.escape(name)}\([^)]*\)\s*\{{", HTML)
    assert match, f"找不到前端函数 {name}"
    start = match.start()
    i = match.end()
    depth = 1
    quote = None
    while i < len(HTML):
        char = HTML[i]
        if quote:
            if char == "\\":
                i += 2
                continue
            if char == quote:
                quote = None
        elif HTML.startswith("//", i):
            i = HTML.find("\n", i)
            if i < 0:
                break
        elif HTML.startswith("/*", i):
            i = HTML.find("*/", i + 2)
            if i < 0:
                break
            i += 1
        elif char in "'\"`":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return HTML[start : i + 1]
        i += 1
    raise AssertionError(f"前端函数 {name} 没有结束")


def _node(source):
    result = subprocess.run(["node", "-e", source], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def _summary(summary):
    return _node("\n".join([
        "const target={textContent:'',classList:{add(){},remove(){}}};const $=()=>target;",
        _function("aiUnusedText"),
        _function("hasNameWarning"),
        _function("renderTranslationSummary"),
        "renderTranslationSummary('j'," + json.dumps({"translation_summary": summary}, ensure_ascii=False) + ");",
        "console.log(JSON.stringify(target.textContent));",
    ]))


@pytest.mark.parametrize("field", ["name_mismatch", "reference_missing", "name_data_damaged"])
def test_each_name_warning_is_visible_without_private_content(field):
    text = _summary({field: True, "source": "敏感名称测试", "key": "假密钥测试"})
    assert "人名地名可能不一致，请检查字幕" in text
    assert "敏感名称测试" not in text and "假密钥测试" not in text


def test_name_warning_accepts_only_boolean_true_and_preserves_other_text():
    text = _summary({"name_mismatch": "true", "reference_missing": 1,
                     "name_data_damaged": False, "api_success_count": 1,
                     "api_total_count": 2, "kept_original_count": 1})
    assert "人名地名可能不一致" not in text
    assert "本轮译好了 1 句" in text
    assert "有 1 句未能翻译，保留了原文" in text


def test_cached_reference_warning_does_not_invent_current_round_actions():
    text = _summary({"reference_missing": True, "api_success_count": None, "api_total_count": None})
    assert "人名地名可能不一致" in text
    assert "本次从空名称表开始翻译" not in text


def test_multiple_name_warnings_are_displayed_once():
    text = _summary({"name_mismatch": True, "reference_missing": True, "name_data_damaged": True})
    assert text == "人名地名可能不一致，请检查字幕"


@pytest.mark.parametrize(("success", "total", "expected"), [
    (None, None, None),
    (1, None, None),
    ("", 7, None),
    (False, 7, None),
    (0, 0, "本轮译好了 0 句"),
    (0, 7, "本轮译好了 0 句"),
    (6, 7, "本轮译好了 6 句"),
])
def test_success_counts_show_only_known_numbers(success, total, expected):
    text = _summary({"name_mismatch": True, "api_success_count": success, "api_total_count": total})
    if expected is None:
        assert "本轮译好了" not in text
    else:
        assert expected in text


_ENV = r"""
const nodes={};
function element(){
  const classes=new Set(); let id='',markup='';
  const e={style:{},children:[],textContent:'',disabled:false,
    classList:{add(...c){c.forEach(x=>classes.add(x))},remove(...c){c.forEach(x=>classes.delete(x))},
      contains(c){return classes.has(c)},toggle(c,on){if(on===undefined)on=!classes.has(c);on?classes.add(c):classes.delete(c);return on}},
    appendChild(x){this.children.push(x);return x},querySelector(){return {textContent:'测试视频'}},
    querySelectorAll(){return []},scrollIntoView(){},remove(){delete nodes[id]},
    addEventListener(){},setAttribute(){},removeAttribute(){}};
  Object.defineProperty(e,'id',{get(){return id},set(v){id=v;nodes[v]=e}});
  Object.defineProperty(e,'className',{get(){return [...classes].join(' ')},set(v){classes.clear();String(v).split(/\s+/).filter(Boolean).forEach(x=>classes.add(x))}});
  Object.defineProperty(e,'innerHTML',{get(){return markup},set(v){markup=v;
    for(const match of String(v).matchAll(/id="([^"]+)"/g)){const child=element();child.id=match[1];}}});
  return e;
}
const document={getElementById:id=>nodes[id]||null,createElement:()=>element(),querySelectorAll:()=>[]};
const $=id=>document.getElementById(id);
nodes.jobCards=element();nodes.shortfallWarn=element();nodes.vbName=element();
const storage=new Map();
const localStorage={getItem:k=>storage.has(k)?storage.get(k):null,setItem:(k,v)=>storage.set(k,String(v)),removeItem:k=>storage.delete(k)};
const activeJobs={}; let settingsLocked=false;
const State={settings:{model:'current'},doneJobConfig:null};
const _MILESTONES=['准备视频','识别语音','检查字幕','翻译','生成文件'];
const downloadDirectory='',VIDEO_EXTS=['mp4'],AUDIO_EXTS=['mp3'],SUBTITLE_EXTS=['srt'];
let requestLog=[],syncHistory=[],unlockCalls=0,scene='first';
const responses={};
function fetch(url,opts={}){requestLog.push([url,opts.method||'GET']);
  const body=url==='/api/active-jobs'?{jobs:globalThis.backendJobs||[]}:responses[url];
  const delay=url.endsWith('/running')?5:0;
  return new Promise(resolve=>setTimeout(()=>resolve(body
    ?{ok:true,status:200,json:async()=>body}
    :{ok:false,status:404,json:async()=>({})}),delay));}
const fetchWithTimeout=(url,opts)=>fetch(url,opts);
const hideMilestones=()=>{}; const showTranscriptionShortfall=()=>{}; const revealJobOutput=()=>{};
const showVideoBox=()=>{}; const syncUI=()=>syncHistory.push(State.settings.model);
const lockUI=()=>{};const unlockUI=()=>{unlockCalls++}; const refreshStartBtn=()=>{};
const setScene=v=>{scene=v};const currentScene=()=>scene;const showToast=()=>{};
const setJobProgress=()=>{};const connectCard=()=>{};const isPartialIgnored=()=>false;
const isOriginalModelReady=()=>true;const showRecoveryModelMissingModal=()=>{};
const handlePartialState=()=>{};const renderCardError=()=>{};const renderInterruptedCard=()=>{};
const setInfoModal=()=>{};const _settingsMatchDone=()=>true;const writePartialIgnore=()=>{};
const resetAfterUserCancel=()=>{};const discardInterruptedCard=()=>{};const requestCancelCard=()=>{};
"""


_REAL_FUNCTIONS = [
    "aiUnusedText", "renderTranslationSummary", "renderOutputFolder", "renderCardDone", "addJobCard",
    "normalizeJobOutputMode", "fileKind",
    "taskStateView", "hasNameWarning", "shouldApplyState", "applyTaskState", "readJobResponse",
    "mergeableJobSettings", "reconnectJobs", "fetchWithTimeout", "restoreActiveJobsAtStartup",
    "readActiveJobIds", "writeActiveJobIds", "addActiveJobIds", "saveActiveJobs",
    "removeActiveJobId", "markRestoredCard", "refreshShortfallBanner", "dismissTerminalCard",
    "dismissRestoredCard", "cancelCard", "removeCard", "findRunningJob", "checkAllDone", "handleFoundJob",
]


def _lifecycle(body):
    # fetchWithTimeout 使用内存网络替身，其他被检查的业务函数均来自真实前端。
    funcs = "\n".join(_function(name) for name in _REAL_FUNCTIONS if name != "fetchWithTimeout")
    return _node(_ENV + "\n" + funcs + "\n" + body)


_STATE = r"""
function state(jid,status,summary){return {schema_version:1,job_id:jid,run_id:'run-'+jid,
  revision:1,status,phase:'translate',percent:status==='done'?100:null,display_message:'',activity:'',
  actions:{can_resume:false,can_retry:false,resume_action:null},progress:{total:1,succeeded:1,failed:0},
  result:{output_ready:status==='done',can_show_output_folder:status==='done',
    delivery_status:status==='done'?'delivered':'none',quality:{translation_summary:summary,
    sound_reference:null,transcription_shortfall:null}}}}
function details(model){return {video_filename:'测试视频.mp4',config:{model}}}
"""


def test_live_done_retains_warning_then_close_does_not_delete_or_reappear():
    data = _lifecycle(_STATE + r"""
(async()=>{
  addJobCard('done','测试视频.mp4');activeJobs.done.config={model:'current'};
  settingsLocked=true;scene='processing';saveActiveJobs();
  const done=state('done','done',{name_mismatch:true,api_success_count:null,api_total_count:null});
  responses['/api/jobs/done']={state:done,details:details('old')};
  applyTaskState('done',done);
  const afterDone={ids:readActiveJobIds(),running:Object.keys(activeJobs),locked:settingsLocked,
    text:$('quality-done').textContent,card:!!$('card-done')};
  delete nodes['card-done'];delete nodes['quality-done'];
  await restoreActiveJobsAtStartup();await new Promise(r=>setTimeout(r,15));
  const afterReload={ids:readActiveJobIds(),running:Object.keys(activeJobs),text:$('quality-done')?$('quality-done').textContent:'',
    card:!!$('card-done'),locked:settingsLocked};
  cancelCard('done');
  const afterClose={ids:readActiveJobIds(),card:!!$('card-done'),requests:requestLog.slice()};
  await restoreActiveJobsAtStartup();await new Promise(r=>setTimeout(r,15));
  console.log(JSON.stringify({afterDone,afterReload,afterClose,afterAgain:!!$('card-done'),requests:requestLog}));
})()
""")
    for key in ("afterDone", "afterReload"):
        assert data[key]["ids"] == ["done"]
        assert data[key]["running"] == []
        assert data[key]["locked"] is False
        assert data[key]["card"] is True
        assert "人名地名可能不一致" in data[key]["text"]
        assert "本轮译好了" not in data[key]["text"]
    assert data["afterClose"]["ids"] == [] and data["afterClose"]["card"] is False
    assert data["afterAgain"] is False
    assert all(method != "DELETE" for _, method in data["requests"])


def test_recovered_done_warning_does_not_take_running_jobs_settings_or_lock():
    data = _lifecycle(_STATE + r"""
(async()=>{
  storage.set('activeJobs',JSON.stringify(['done']));
  responses['/api/jobs/done']={state:state('done','done',{reference_missing:true}),details:details('old-done')};
  responses['/api/jobs/running']={state:state('running','running',{}),details:details('live')};
  globalThis.backendJobs=[{state:state('running','running',{}),details:details('live')}];
  await restoreActiveJobsAtStartup();await new Promise(r=>setTimeout(r,20));
  const before={ids:readActiveJobIds(),running:Object.keys(activeJobs),model:State.settings.model,
    locked:settingsLocked,text:$('quality-done').textContent};
  cancelCard('done');
  console.log(JSON.stringify({before,after:{ids:readActiveJobIds(),running:Object.keys(activeJobs),
    locked:settingsLocked,model:State.settings.model},requests:requestLog}));
})()
""")
    assert data["before"]["ids"] == ["done", "running"]
    assert data["before"]["running"] == ["running"]
    assert data["before"]["model"] == "live" and data["before"]["locked"] is True
    assert "人名地名可能不一致" in data["before"]["text"]
    assert data["after"] == {"ids": ["running"], "running": ["running"], "locked": True, "model": "live"}
    assert all(method != "DELETE" for _, method in data["requests"])


def test_reselect_finished_video_restores_warning_without_marking_running():
    data = _lifecycle(_STATE + r"""
const done=state('done','done',{name_data_damaged:true});
handleFoundJob({found:true,state:done,details:details('old')},'测试视频.mp4');
const before={ids:readActiveJobIds(),running:Object.keys(activeJobs),text:$('quality-done').textContent,
  card:!!$('card-done'),locked:settingsLocked};
cancelCard('done');
console.log(JSON.stringify({before,after:{ids:readActiveJobIds(),card:!!$('card-done')},requests:requestLog}));
""")
    assert data["before"]["ids"] == ["done"]
    assert data["before"]["running"] == [] and data["before"]["locked"] is False
    assert "人名地名可能不一致" in data["before"]["text"]
    assert data["after"] == {"ids": [], "card": False}
    assert all(method != "DELETE" for _, method in data["requests"])


def test_live_done_without_name_warning_keeps_existing_storage_behavior():
    data = _lifecycle(_STATE + r"""
addJobCard('done','测试视频.mp4');activeJobs.done.config={model:'current'};saveActiveJobs();
applyTaskState('done',state('done','done',{api_success_count:1,api_total_count:1}));
console.log(JSON.stringify({ids:readActiveJobIds(),running:Object.keys(activeJobs),text:$('quality-done').textContent}));
""")
    assert data == {"ids": [], "running": [], "text": "本轮译好了 1 句"}


def test_reselect_existing_card_without_warning_keeps_existing_card_view():
    data = _lifecycle(_STATE + r"""
addJobCard('done','测试视频.mp4');
renderCardDone('done',{translation_summary:{api_success_count:1,api_total_count:1}});
delete activeJobs.done;
const before=$('quality-done').textContent;
const done=state('done','done',{api_success_count:2,api_total_count:2});
handleFoundJob({found:true,state:done,details:details('old')},'测试视频.mp4');
console.log(JSON.stringify({before,after:$('quality-done').textContent,ids:readActiveJobIds()}));
""")
    assert data == {"before": "本轮译好了 1 句", "after": "本轮译好了 1 句", "ids": []}
