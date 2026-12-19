"""运行正式页面函数，核对任务卡、上方视频框和异步回复的归属。"""

import pytest

from test.test_d1b_frontend import _STUB, _function_source, _run_node
from test.test_p476_name_warnings_frontend import (
    _ENV,
    _REAL_FUNCTIONS,
    _STATE,
    _function,
)


@pytest.mark.parametrize("ready", [True, False])
def test_same_name_cards_only_update_their_own_video_box(ready):
    functions = [
        "showVideoBox",
        *[f for f in _REAL_FUNCTIONS if f != "fetchWithTimeout"],
    ]
    script = _ENV.replace("const showVideoBox=()=>{};", "")
    script += "\n" + "\n".join(_function(f) for f in functions) + "\n" + _STATE
    script += """
nodes.vbSub=element();
addJobCard('older','相同名字.mp4');addJobCard('current','相同名字.mp4');
addJobCard('other','另一片.mp4');
showVideoBox('相同名字.mp4','处理中','current');
applyTaskState('older',state('older','done'));
const before=nodes.vbSub.textContent;
const current=state('current','done',{name_mismatch:true});
current.result.output_ready=current.result.can_show_output_folder=READY;
current.result.delivery_status=READY?'delivered':'none';
applyTaskState('current',current);
console.log(JSON.stringify({before,after:nodes.vbSub.textContent,
  card:nodes['step-current'].textContent,warning:nodes['quality-current'].textContent,
  otherRunning:!!activeJobs.other}));
""".replace("READY", str(ready).lower())
    result = _run_node(script)
    assert result["before"] == "处理中"
    assert result["after"] == result["card"]
    assert ("成品已保存" if ready else "未能确认本轮成品") in result["after"]
    assert "人名地名可能不一致" in result["warning"]
    assert result["otherRunning"]


def test_path_submit_reply_after_reselection_keeps_both_the_card_and_new_choice():
    script = _STUB.replace("const showVideoBox=()=>{};", "")
    script = script.replace(
        "const addJobCard=()=>{};",
        "const cards=[];const addJobCard=(id,name)=>cards.push([id,name]);",
    )
    script = script.replace("const fetch=", "let fetch=")
    script += (
        "\n" + _function_source("showVideoBox") + "\n" + _function_source("startJob")
    )
    script += """
(async()=>{
  let release;fetch=()=>new Promise(resolve=>{release=resolve});
  State.localPath='/videos/A.mp4';
  showVideoBox('A.mp4','本地文件');
  const pending=startJob();
  await new Promise(r=>setImmediate(r));
  State.localPath=null;State.videoFile={name:'B.mp4'};showVideoBox('B.mp4','视频文件');
  release({ok:true,json:async()=>({id:'oldA'})});await pending;
  console.log(JSON.stringify({cards,filename:$('vbName').textContent,
    description:$('vbSub').textContent,selected:State.videoFile?.name,connected}));
})()
"""
    assert _run_node(script) == {
        "cards": [["oldA", "A.mp4"]],
        "filename": "B.mp4",
        "description": "视频文件",
        "selected": "B.mp4",
        "connected": ["oldA"],
    }


def test_previous_poll_cannot_finish_a_restarted_card():
    script = """
const activeJobs={J:{filename:'原片'}},$=()=>null,location={protocol:'http:',host:'app'};
class WebSocket{}
const timers=[];const setTimeout=f=>{timers.push(f);return timers.length};const clearTimeout=()=>{};
const computePollDelay=()=>0,shouldStopPolling=()=>true;
let release;const fetchWithTimeout=()=>new Promise(r=>{release=r});const readJobResponse=x=>x;
const applied=[];const applyTaskState=(id,s)=>applied.push(s.run_id);
"""
    script += (
        _function_source("connectCard")
        + """
(async()=>{
  connectCard('J');timers.shift()();
  activeJobs.J={filename:'原片'};
  connectCard('J');
  release({kind:'ok',job:{state:{status:'done',run_id:'old'}}});
  await new Promise(r=>setImmediate(r));console.log(JSON.stringify(applied));
})()
"""
    )
    assert _run_node(script) == []


def test_partial_export_status_reaches_only_the_matching_video_box():
    script = _STUB.replace("const showVideoBox=()=>{};", "")
    script += (
        "\n"
        + _function_source("showVideoBox")
        + "\n"
        + _function_source("renderPartialCard")
    )
    script += """
const partialCopy=()=>({title:'尚未翻完',body:''}),renderOutputFolder=()=>{};
showVideoBox('对话.mp4','处理中','current');
const msg={output_ready:true,segment_count:97,success_count:96,failed_count:1};
renderPartialCard('other',msg);
const before=$('vbSub').textContent;
renderPartialCard('current',msg);
console.log(JSON.stringify([before,$('vbSub').textContent,$('step-current').textContent]));
"""
    assert _run_node(script) == [
        "处理中",
        "字幕已保存，还剩 1 句没翻译",
        "字幕已保存，还剩 1 句没翻译",
    ]


@pytest.mark.parametrize("status", ["error", "interrupted", "partial"])
def test_late_found_card_does_not_unlock_the_current_job(status):
    script = _STUB.replace(
        "const addJobCard=()=>{};",
        "const cards=[];const addJobCard=(id,name)=>cards.push(id);",
    )
    script += """
const isOriginalModelReady=()=>true,renderCardError=()=>{};
const clearPartialIgnore=()=>{},isPartialIgnored=()=>false,renderPartialCard=()=>{},localStorage={getItem:()=>null};
const enqueuePartialPrompt=()=>{};
"""
    script += (
        _function_source("handlePartialState")
        + "\n"
        + _function_source("handleFoundJob")
    )
    script += """
settingsLocked=true;activeJobs.newer={filename:'B.mp4'};
handleFoundJob({job_id:'old',status:'STATUS',config:{}},'A.mp4',false);
console.log(JSON.stringify({locked:settingsLocked,cards}));
""".replace("STATUS", status)
    assert _run_node(script) == {"locked": True, "cards": ["old"]}


def test_reselecting_a_finished_video_shows_its_actual_result():
    script = _ENV.replace("const showVideoBox=()=>{};", "")
    script += (
        "\n"
        + "\n".join(
            _function(f)
            for f in ["showVideoBox", *_REAL_FUNCTIONS]
            if f != "fetchWithTimeout"
        )
        + "\n"
        + _STATE
    )
    script += """
nodes.vbSub=element();
showVideoBox('A.mp4','5MB 视频文件');
handleFoundJob({found:true,state:state('known','done'),details:details('日常')},'A.mp4');
const first=$('vbSub').textContent;
showVideoBox('A.mp4','5MB 视频文件');
handleFoundJob({found:true,state:state('known','done'),details:details('日常')},'A.mp4');
console.log(JSON.stringify([first,$('vbSub').textContent,$('step-known').textContent]));
"""
    assert _run_node(script) == ["已完成，成品已保存到目标文件夹"] * 3


def test_late_partial_details_do_not_replace_a_newer_round():
    script = """
const old={revision:4,run_id:'old'}, activeJobs={J:{lastState:old}};
let answer;const fetch=()=>new Promise(r=>{answer=r}),readJobResponse=x=>x;
const applied=[];const applyTaskDetails=(jid,state)=>applied.push(state.run_id);
"""
    script += (
        _function_source("fetchTaskDetails")
        + """
(async()=>{
  const pending=fetchTaskDetails('J',old);
  activeJobs.J.lastState={revision:9,run_id:'new'};
  answer({kind:'ok',job:{state:old,details:{}}});await pending;
  console.log(JSON.stringify(applied));
})()
"""
    )
    assert _run_node(script) == []


def test_late_startup_lookup_does_not_recreate_a_completed_card():
    script = _ENV
    script += (
        "\n"
        + "\n".join(_function(f) for f in _REAL_FUNCTIONS if f != "fetchWithTimeout")
        + "\n"
        + _STATE
    )
    script += """
(async()=>{
  writeActiveJobIds(['running']);
  responses['/api/jobs/running']={state:state('running','running'),details:details('old')};
  reconnectJobs();
  addJobCard('running','A.mp4');
  applyTaskState('running',state('running','done'));
  await new Promise(r=>setTimeout(r,20));
  console.log(JSON.stringify({cards:nodes.jobCards.children.length,running:!!activeJobs.running}));
})()
"""
    assert _run_node(script) == {"cards": 1, "running": False}


def test_other_jobs_partial_details_leave_current_controls_alone():
    script = """
const box={videoChoice:{jobId:'B'}},$=()=>box;
const activeJobs={A:{},B:{}},taskStateView=()=>({});
let controls;const handlePartialState=(id,msg,showCurrent=true)=>{controls=showCurrent};
"""
    script += (
        _function_source("applyTaskDetails")
        + """
applyTaskDetails('A',{status:'partial'},{});
console.log(JSON.stringify(controls));
"""
    )
    assert _run_node(script) is False
