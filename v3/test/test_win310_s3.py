"""进度、恢复卡片与检查灯。只用合成音频边界、模拟模型与本地页面脚本。"""
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


HTML = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")


def test_short_qwen_reports_one_segment_after_load(monkeypatch):
    from backend.core import qwen_asr_runner as runner

    trace = []
    monkeypatch.setattr(runner, "is_qwen_asr_available", lambda: True)
    monkeypatch.setattr(runner, "_resolve_qwen_duration", lambda *args: 119.0)
    monkeypatch.setattr(runner, "_load_qwen_model", lambda: trace.append("loaded") or object())
    monkeypatch.setattr(runner, "_qwen_transcribe", lambda *args: trace.append("heard") or ("测试", []))
    monkeypatch.setattr(runner, "_release_recognizer_cache", lambda: None)
    result = runner.run_qwen_asr("fake.wav", language="zh", progress_callback=trace.append)
    assert result.complete
    assert trace == [
        "loaded", {"phase": "recognizing_speech", "completed_segments": 0, "total_segments": 1},
        "heard", {"completed_segments": 1, "total_segments": 1}, {"phase": "organizing"}]


def test_qwen_real_chunk_boundaries_only_and_no_fake_listening_on_cache_hit(monkeypatch):
    from backend.core import qwen_asr_runner as runner

    events = []
    cached = []
    monkeypatch.setattr(runner, "_load_qwen_chunk_ckpt", lambda *args: (cached.copy(), len(cached)))
    monkeypatch.setattr(runner, "_save_qwen_chunk_ckpt", lambda *args: None)
    monkeypatch.setattr(runner, "_load_qwen_model", lambda **kw: object())
    monkeypatch.setattr(runner, "_release_recognizer_cache", lambda: None)

    def hear(model, audio, start, end, *args, **kwargs):
        cached.append({"text": "测试", "segments": [], "t_start": start, "t_end": end})
        events.append((start, end))
        return cached[-1]

    monkeypatch.setattr(runner, "_transcribe_chunk", hear)
    for replay in (False, True):
        events.clear()
        result = runner._run_qwen_asr_chunked("fake.wav", 360, language="zh",
                                             alignment_chunk_seconds=180,
                                             progress_callback=events.append)
        assert result.complete and len(result.chunks) == 2
        if replay:
            assert events == [{"phase": "organizing"}]
        else:
            assert events[0] == {"phase": "recognizing_speech", "completed_segments": 0, "total_segments": 2}
            assert [(e["completed_segments"], e["total_segments"]) for e in events[2:5:2]] == [(1, 2), (2, 2)]
            assert events[1] == (0, 180) and events[2]["processed_duration"] == 180
            assert events[3] == (180, 360) and events[-1] == {"phase": "organizing"}


@pytest.mark.parametrize("backend", ["faster", "mlx"])
def test_whisper_starts_at_actual_invocation_and_resets_before_retry(monkeypatch, backend):
    from backend.core import whisper_runner as runner

    trace = []
    monkeypatch.setattr(runner, "choose_whisper_backend", lambda: backend)
    monkeypatch.setattr(runner, "resolve_whisper_model_path", lambda _: "isolated")
    monkeypatch.setattr(runner, "faster_whisper_device", lambda: "cuda")
    monkeypatch.setattr(runner, "_whisper_cuda_failed", lambda *_: None)
    monkeypatch.setattr(runner, "release_model", lambda: None)

    def load(_path, device):
        trace.append("load-" + device)

        def hear(*args, **kwargs):
            trace.append("hear-" + device)
            if device == "cuda":
                raise RuntimeError("模拟显卡中断")
            return [], SimpleNamespace(language="zh", duration=100)
        return SimpleNamespace(transcribe=hear)

    monkeypatch.setattr(runner, "_load_faster_model", load)
    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(
        transcribe=lambda *a, **kw: trace.append("hear-mlx") or {"language": "zh", "segments": []}))
    runner.transcribe_whisper("fake.wav", "large-v2", "zh", progress_callback=trace.append)
    labels = [e.get("phase") if isinstance(e, dict) else e for e in trace]
    if backend == "faster":
        assert labels == ["load-cuda", "recognizing_speech", "hear-cuda", "preparing_recognition",
                          "load-cpu", "recognizing_speech", "hear-cpu"]
        assert [e["whisper_attempt"] for e in trace if isinstance(e, dict)] == [1, 2, 2]
    else:
        assert labels == ["recognizing_speech", "hear-mlx"]


@pytest.mark.parametrize("language,primary", [("zh", "qwen"), ("fr", "whisper")])
@pytest.mark.parametrize("parallel", [False, True])
def test_precise_progress_follows_one_model_even_if_the_reference_reports_first(
    monkeypatch, language, primary, parallel,
):
    from backend import transcriber_v2 as transcriber
    from backend.core import extractor, hardware_detector, qwen_asr_runner

    decision = SimpleNamespace(language=language, locked=True)
    monkeypatch.setattr(transcriber, "sample_language_multipoint", lambda *args: decision)
    monkeypatch.setattr(extractor, "get_video_duration", lambda _: 360)
    monkeypatch.setattr(hardware_detector, "detect_hardware", lambda: {"ram_gb": 16})
    monkeypatch.setattr(transcriber, "_should_parallel_qwen", lambda *_: parallel)
    monkeypatch.setattr(qwen_asr_runner, "is_qwen_asr_available", lambda: True)
    events, called = [], []

    def qwen(audio, lang, cache, progress_callback):
        called.append("qwen")
        if progress_callback:
            progress_callback({"completed_segments": 1, "processed_duration": 180})
        return transcriber.QwenAsrOutcome(chunks=[], complete=True)

    def whisper(audio, model, decision, threshold, results, n_total, progress_callback, **kwargs):
        called.append("whisper")
        if progress_callback:
            progress_callback({"completed_segments": 11, "processed_duration": 90, "whisper_attempt": 1})
        return SimpleNamespace(language=language, language_probability=1.0), 11

    class EndOfRecognition(Exception):
        pass

    def resolve(*args):
        transcriber._collect_qwen_chunks(*args[:7], progress_callback=args[-1])
        raise EndOfRecognition

    monkeypatch.setattr(transcriber, "_run_precise_qwen", qwen)
    monkeypatch.setattr(transcriber, "_run_full_whisper", whisper)
    monkeypatch.setattr(transcriber, "_resolve_routing", resolve)
    with pytest.raises(EndOfRecognition):
        transcriber.transcribe("fake.wav", skip_vad=True, transcription_tier="precise",
                               progress_callback=events.append)
    assert sorted(called) == ["qwen", "whisper"]
    assert [(e.get("primary_engine"), e["processed_duration"]) for e in events
            if "processed_duration" in e] == [(primary, 180 if primary == "qwen" else 90)]


def _public(**changes):
    from backend.job_state import build_public_task_state
    job = dict(id="example", run_id="this-run", result_run_id="this-run", status="done",
               progress=100, actual_output_mode="txt", result_txt="draft.txt",
               delivery_status="delivered", output_ready=True, failed_count=0)
    return build_public_task_state({**job, **changes})


@pytest.mark.parametrize("changes", [
    {"status": "error"}, {"status": "interrupted"}, {"status": "partial"},
    {"status": "cancelled"}, {"status": "running", "process_alive": False},
    {"result_run_id": "old-run"}, {"run_id": "", "result_run_id": ""},
    {"output_ready": False}, {"output_ready": "true"}, {"delivery_status": "partial"},
    {"delivery_status": None}, {"actual_output_mode": "mux", "result_srt": "draft.srt"},
    {"actual_output_mode": "burn", "result_video": "movie.mp4"}, {"actual_output_mode": "srt"},
    {"failed_count": 2}, {"result_txt": " "},
])
def test_only_this_runs_complete_delivery_can_reach_100(changes):
    state = _public(**changes)
    assert state["percent"] is None and state["status"] != "done"


@pytest.mark.parametrize("mode", ("srt", "txt", "mux", "burn"))
def test_every_output_mode_can_finish_with_this_runs_complete_proof(mode):
    state = _public(actual_output_mode=mode, result_srt="draft.srt", result_video="movie.mp4")
    assert state["status"] == "done" and state["percent"] == 100
    assert state["result"]["output_ready"] and state["result"]["can_show_output_folder"]


@pytest.mark.parametrize(("progress", "expected"), [
    (None, None), (False, None), ("", None), ("bogus", None), (-1, None),
    (float("nan"), None), (float("inf"), None), (101, None), (99.8, 99), (100, 99),
    (0, 0), (35, 35),
])
def test_real_running_progress_can_reach_99_but_unknown_stays_unknown(progress, expected):
    assert _public(status="running", stage="copy", progress=progress)["percent"] == expected


@pytest.mark.parametrize(("kind", "delivery", "valid"), [
    ("project_record_save_failed", "delivered", True), ("partial_delivery_failed", "partial", True),
    ("product_delivery_failed", "none", True), ("invalid_export_material", "none", False),
    ("unconfirmed_output", "none", False),
])
def test_save_failure_distinguishes_valid_actions_from_files_that_can_be_revealed(kind, delivery, valid):
    state = _public(status="error", stage="copy", failure_kind=kind, delivery_status=delivery,
                    resume_action="save", partial_resume_action="retry",
                    can_show_output_folder=delivery != "none", transcription_phase="analyzing_sound")
    assert state["phase"] == "copy"
    assert state["result"]["failure_kind"] == kind and state["result"]["delivery_status"] == delivery
    assert state["result"]["can_show_output_folder"] is (delivery != "none")
    assert not state["result"]["output_ready"] and state["percent"] is None
    assert state["actions"]["can_resume"] is valid
    assert state["actions"]["resume_action"] == ("save" if valid else None)
    stale = _public(status="error", stage="copy", failure_kind=kind,
                    resume_action=None, partial_resume_action="retry")
    assert stale["actions"]["resume_action"] is None


def test_recovered_subtitle_check_preserves_third_step_and_chinese_skip():
    state = _public(status="error", stage="transcribe", substage="checking_subtitles",
                    recognized_language="zh-Hans")
    assert state.get("substage") == "checking_subtitles" and state["translation_skipped"] is True
    assert "translation_skipped" not in _public(recognized_language="fr")


def _block(start, end):
    return HTML[HTML.index(start):HTML.index(end, HTML.index(start))]


def _node(scenario, *, env=False):
    script = r"""
const assert=require('node:assert/strict');
function element(){
  const classes=new Set();
  return {style:{},dataset:{},hidden:false,children:[],textContent:'',innerHTML:'',
    classList:{add(...args){args.forEach(x=>classes.add(x))},
      remove(...args){args.forEach(x=>classes.delete(x))}, contains:x=>classes.has(x),
      toggle(x,v){v?classes.add(x):classes.delete(x)}},
    set textContent(v){this.text=v;if(this.children)this.children.length=0},get textContent(){return this.text||''},
    appendChild(x){this.children.push(x)},querySelectorAll(){return []},querySelector(){return null}};
}
const elements={},$=id=>elements[id]??=element(),window={};
const document={createElement:element,getElementById:id=>elements[id]||null};
const localStorage={getItem:()=>null,setItem(){},removeItem(){}};
const modelDownloads={prepare:{}};
const State={settings:{model:'sample'}},location={protocol:'http:',host:'isolated'};
const marks=Array.from({length:5},()=>{const m=element(),label=element();m.querySelector=()=>label;return m});
$('ms-T').querySelectorAll=sel=>sel==='.milestone'?marks:[];
const activeIndex=cls=>marks.findIndex(x=>x.classList.contains(cls));
const pct=$('pct-T'),fill=$('fill-T'),step=$('step-T'),card=$('card-T');
const setTimeout=()=>1,clearTimeout=()=>{},WebSocket=class{close(){}};
const uri={},lpi={},df=element(),sbtn=element(),saveActiveJobs=()=>{},showVideoBox=()=>{};
const setScene=()=>{},lockUI=()=>{},showToast=()=>{},checkAllDone=()=>{},refreshStartBtn=()=>{};
const addActiveJobIds=()=>{},removeActiveJobId=()=>{},showTranscriptionShortfall=()=>{};
let fetch;
"""
    if env:
        initial = _block('id="envPill">', '</div>').split(">", 1)[1]
        script += "const getSimulateParam=()=>'',latestEnvStatusStub={};let latestEnvStatus=null;\n"
        script += "$('envPill').innerHTML=" + json.dumps(initial) + ";\n"
        script += _block("let _backendReachable=", "function renderEnvBanner")
        script += "function renderEnvBanner(){}\nconst settingsLocked=false, refreshStartupButton=()=>{};\n"
        script += _block("const SERVICE_START_LIMIT=", "function refreshStartupButton")
        script += _block("function resetBackendPolling(", "async function retryBackend")
        script += "const setBackendReconnecting=()=>{},setStartupPhase=()=>{};"
    else:
        script += _block("function hasNameWarning(", "function applyTaskDetails")
        script += _block("const activeJobs=", "function dismissRestoredCard")
        script += "activeJobs.T={filename:'测试.mp4',config:{}};$('vbSub').videoChoice={jobId:'T'};\n"
    script += "(async()=>{\n" + scenario + "\n})().catch(e=>{console.error(e);process.exitCode=1});"
    result = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, timeout=8)
    assert result.returncode == 0, result.stderr


def test_real_progress_unknown_activity_reset_and_late_events():
    _node(r"""
const push=(revision,percent,substage,extra={})=>applyTaskState('T',{
  phase:'transcribe',status:'running',run_id:'one',revision,percent,substage,output_mode:'txt',...extra
});
push(1,5,null,{phase:'extract'});
push(2,null,'preparing_recognition');
assert.equal(pct.textContent,'');
assert.equal(activeJobs.T.lastWorkflowProgress,undefined);
assert.equal(step.textContent,'正在准备听写');
assert.equal(fill.style.width,undefined);
push(3,null,'recognizing_speech');
assert.equal(step.textContent,'正在听写');
push(4,19,'recognizing_speech',{display_message:'正在听写 · 已处理 3 分钟音频',completed_segments:2,total_segments:5});
assert.equal(pct.textContent,'');
assert.equal(step.textContent,'正在听写 · 已完成 2 / 5 段');
assert.equal(push(1,100,'recognizing_speech'),false);
push(5,null,'organizing');
assert.equal(activeIndex('active'),2);
assert.equal(step.textContent,'正在整理文稿');
assert.equal(pct.textContent,'');
push(6,33,'checking_speech_timing');
assert.equal(activeIndex('active'),2);
push(7,100,null,{phase:'validate',translation_skipped:true});
assert.equal(activeIndex('active'),4);
assert.equal(marks[3].querySelector('span').textContent,'无需翻译');
assert.equal(pct.textContent,'');
push(8,98,null,{phase:'copy',run_id:'two'});
assert.equal(pct.textContent,'');
assert.equal(marks[3].querySelector('span').textContent,'无需翻译');
push(9,null,null,{phase:'copy',run_id:'two'});
assert.equal(fill.style.width,undefined);
assert.equal(pct.textContent,'');
""")


def test_failure_cards_and_resume_remove_previous_results_but_keep_correct_action():
    _node(r"""
for(const [stage,substage,idx] of [['download','',0],['transcribe','',1],
    ['transcribe','checking_subtitles',2],['translate','',3],['validate','',4],['copy','',4]]){
  $('err-T').children=[];
  renderCardError('T',{stage,substage,message:'失败',failure_kind:'sample'});
  assert.equal(activeIndex('failed'),idx);
  assert.equal(pct.textContent,'');
  assert.equal(fill.style.width,undefined);
}
for(const [kind,delivery,button] of [
  ['invalid_export_material','none',null],['unconfirmed_output','none',null],
  ['product_delivery_failed','none','继续保存成品'],['partial_delivery_failed','partial','继续保存成品'],
  ['project_record_save_failed','delivered','补写任务记录']]){
  const err=$('err-T');err.children=[];
  const msg=taskStateView({status:'error',phase:'copy',output_mode:'txt',
    result:{failure_kind:kind,delivery_status:delivery,can_show_output_folder:delivery!=='none'},
    actions:{resume_action:button?'save':null,can_resume:!!button}});
  renderCardError('T',msg);
  assert.deepEqual(err.children.map(b=>b.textContent),button?[button,'打开日志文件']:['打开日志文件']);
  assert.equal($('result-T').classList.contains('show'),delivery!=='none');
}
activeJobs.T.lastState={revision:3,status:'error'};
fetch=async()=>({ok:true,json:async()=>({ok:true,status:'running'})});
await $('err-T').children[0].onclick();
assert.match(step.textContent,/核对成品|补写/);
assert.equal($('result-T').classList.contains('show'),false);
assert.equal($('err-T').classList.contains('show'),false);
assert.equal(activeIndex('failed'),-1);
assert.equal(activeIndex('active'),4);
assert.equal(fill.style.width,undefined);
assert.equal(activeJobs.T.lastWorkflowProgress,undefined);
assert.equal(pct.textContent,'');
""")


def test_done_requires_backend_confirmation_and_partial_keeps_folder_without_second_export():
    _node(r"""
const done={status:'done',output_ready:true,progress:100,delivery_status:'delivered',can_show_output_folder:true};
renderCardDone('T',done);
assert.equal(pct.textContent,'');
renderCardDone('T',{...done,progress:null});
assert.equal(step.textContent,'已保存到目标文件夹');
for(const override of [{delivery_status:'partial'},{output_ready:false},{failed_count:1}]){
  renderCardDone('T',{...done,...override});
  assert.equal(pct.textContent,'');
  assert.notEqual(fill.style.width,'100%');
  assert.doesNotMatch(step.textContent,/已完成|已保存到/);
  assert.equal(card.classList.contains('job-card-delivered'),false);
}
renderPartialCard('T',{...done,status:'partial',failed_count:2,success_count:1,segment_count:3,can_retry:true});
assert.equal(pct.textContent,'');
assert.equal(activeIndex('active'),3);
assert.equal($('result-T').classList.contains('show'),true);
assert.deepEqual($('err-T').children.slice(1).map(b=>b.textContent),['重试未翻译的句子']);
renderInterruptedCard('T','save',{stage:'copy'});
assert.equal(pct.textContent,'');
assert.equal(activeIndex('active'),4);
""")


def test_reopening_a_finished_card_with_a_new_failure_resets_close_and_delivery():
    _node(r"""
const confirmed={status:'done',output_ready:true,delivery_status:'delivered',can_show_output_folder:true};
const stop=$('stop-T');
for(const status of ['error','interrupted','partial']){
  renderCardDone('T',confirmed);
  assert.equal(stop.ariaLabel,'关闭卡片');
  assert.ok(card.classList.contains('job-card-delivered'));
  if(status==='error')renderCardError('T',{stage:'copy',failure_kind:'product_delivery_failed'});
  if(status==='interrupted')renderInterruptedCard('T','save',{stage:'copy'});
  if(status==='partial')renderPartialCard('T',{failed_count:2,success_count:1,segment_count:3});
  assert.equal(card.classList.contains('job-card-done'),false);
  assert.equal(card.classList.contains('job-card-delivered'),false);
  assert.notEqual($('ms-T').style.display,'none');
  assert.equal($('result-T').classList.contains('show'),false);
  assert.equal(stop.textContent,status==='partial'?'关闭卡片':'删除任务');
  assert.ok(!stop.ariaLabel);
}
""")


def test_five_windows_lights_start_together_and_rechecks_discard_late_answers():
    _node(r"""
const count=kind=>($('envPill').innerHTML.match(new RegExp('env-dot '+kind,'g'))||[]).length;
assert.equal(count('checking'),5);
const opens=[],ready={ready:true,installed_pkg:true,model_ready:true,runtime_ready:true};
const base={whisper:ready,qwen_asr:ready,qwen_aligner:ready,sensevoice:ready,ffmpeg:{installed:true}};
const enabled={...base,cuda_component:{available:true,status:'enabled'}};
const failed={...base,cuda_component:{available:true,status:'not_installed'},sensevoice:{ready:false}};
renderEnv(enabled);
assert.equal(count('ok'),5);
resetBackendPolling('checking');assert.equal(count('checking'),5);
renderEnv(enabled);
fetch=()=>new Promise(resolve=>opens.push(d=>resolve({ok:true,json:async()=>d})));
const first=reloadEnv(),second=reloadEnv();
assert.equal(count('checking'),5);
opens[1](failed);await second;
assert.equal(count('ok'),3);assert.equal(count('warn'),1);assert.equal(count('err'),1);
opens[0](enabled);await first;
assert.equal(count('err'),1);assert.equal(count('checking'),0);
""", env=True)


def test_exact_check_lights_and_no_watchdog_deletion_hint():
    assert HTML.index("navigator.userAgent") < HTML.index('id="envPill"')
    assert "--check:#0071e3" in HTML.lower() and "--check:#56a9ff" in HTML.lower()
    assert re.search(r"\.env-dot\{[^}]*width:7px;height:7px", HTML)
    assert "background:var(--check);box-shadow:none;animation:pulseDot 1.1s ease-in-out infinite" in HTML
    assert "@keyframes pulseDot{0%,100%{opacity:.25}50%{opacity:1}}" in HTML
    assert re.search(r"prefers-reduced-motion:reduce\)\{\.env-dot\.checking\{animation:none", HTML)
    assert "删除重试" not in HTML and "updateJobWait" not in HTML
    assert "暂时连不上听墨的处理服务" in HTML and "任务已中断" in HTML


def _transcript_events(monkeypatch, tmp_path, updates, duration=360):
    from backend import worker
    from backend.core import extractor, whisper_runner

    class Stop(Exception):
        pass

    def recognize(*args, progress_callback, **kwargs):
        for update in updates:
            progress_callback(update)
        raise Stop

    events = []
    monkeypatch.setattr(extractor, "get_video_duration", lambda _: duration)
    monkeypatch.setattr(whisper_runner, "choose_whisper_backend", lambda: "faster")
    monkeypatch.setattr(worker, "transcribe_v2", recognize)
    monkeypatch.setattr(worker, "emit", lambda kind, **payload: events.append(payload))
    with pytest.raises(Stop):
        worker._step_transcribe("extract_audio", "fake.wav", tmp_path / "text.json", "large-v2",
                                "standard", tmp_path, {"outputMode": "txt"}, None)
    return events


def test_worker_whole_file_and_real_chunk_location_clear_earlier_percentage(monkeypatch, tmp_path):
    def qwen(**fields):
        return {"primary_engine": "qwen", **fields}

    events = _transcript_events(monkeypatch, tmp_path, [
        qwen(phase="recognizing_speech", total_segments=2),
        qwen(completed_segments=1, total_segments=2, processed_duration=180),
        qwen(phase="organizing"),
        {"phase": "analyzing_sound"},
    ])
    assert [e["percent"] for e in events] == [None, None, 19, None, None]
    assert [e["message"] for e in events] == [
        "正在准备听写", "正在听写 · 第 1 / 2 段", "正在听写 · 已完成 1 / 2 段", "正在整理文稿", "正在整理文稿"]
    short = _transcript_events(monkeypatch, tmp_path, [
        qwen(phase="recognizing_speech"), qwen(completed_segments=1, processed_duration=120),
        qwen(phase="organizing"),
    ], 120)
    assert all(e["percent"] is None for e in short)


@pytest.mark.parametrize(("duration", "position"), [
    (0, 60), (None, 60), (float("inf"), 60), (360, -10),
    (360, float("nan")), (360, None), (360, 361), (360, "90"),
])
def test_unreliable_main_audio_position_never_creates_a_number(monkeypatch, tmp_path, duration, position):
    events = _transcript_events(monkeypatch, tmp_path, [
        {"primary_engine": "qwen", "completed_segments": 1, "processed_duration": position},
    ], duration)
    assert all(e["percent"] is None for e in events)


def test_worker_fallback_and_cpu_restart_forget_old_duration_and_ignore_late_samples(monkeypatch, tmp_path):
    def whisper(attempt, **fields):
        return {"primary_engine": "whisper", "whisper_attempt": attempt, **fields}

    events = _transcript_events(monkeypatch, tmp_path, [
        {"primary_engine": "qwen", "completed_segments": 1, "processed_duration": 180},
        {"primary_engine": "whisper", "phase": "preparing_recognition"},
        whisper(1, phase="recognizing_speech"),
        whisper(1, completed_segments=5, processed_duration=120),
        whisper(2, phase="preparing_recognition", completed_segments=0, processed_duration=0),
        whisper(2, phase="recognizing_speech"),
        whisper(2, completed_segments=1, processed_duration=60),
        whisper(1, completed_segments=6, processed_duration=220),
        {"completed_segments": 99, "processed_duration": 270},
        {"primary_engine": "qwen", "completed_segments": 2, "processed_duration": 310},
    ])
    assert [e["percent"] for e in events] == [None, 19, None, None, 14, None, None, 9]
    assert events[-1]["audio_processed_duration"] == 60
    assert events[2]["audio_processed_duration"] is None


def test_worker_startup_times_real_operations_in_order_but_not_filenames(monkeypatch, tmp_path, capsys):
    from backend import worker

    config = tmp_path / "模拟配置.json"
    config.write_text('{"_export_only":true}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["worker", str(config)])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(worker, "_current_run_id", lambda: "run")
    monkeypatch.setattr(worker, "_acquire_job_lock", lambda *_: object())
    monkeypatch.setattr(worker, "_setup_file_log", lambda *_: ("user", "debug"))
    monkeypatch.setattr(worker, "_release_job_lock", lambda *_: None)
    monkeypatch.setattr(worker, "_run_pure_export", lambda *_: None)
    worker.main()
    output = capsys.readouterr()
    assert not output.out and "模拟配置" not in output.err
    assert re.findall(r"tm_perf (worker\.\w+)", output.err)[:3] == [
        "worker.read_config", "worker.acquire_lock", "worker.setup_log"]


def test_worker_subtitle_check_error_reports_real_step(monkeypatch, tmp_path):
    # 全量中有用例会重新载入模块，替换的必须是这个夹具实际调用的对象。
    from test.test_p367_worker_terminal_flow import _run_worker, worker

    def reject(*args, **kwargs):
        raise RuntimeError("模拟检查失败")

    monkeypatch.setattr(worker, "_source_checked_words", reject)
    monkeypatch.setattr(worker, "_log_crash_snapshot", lambda: None)
    monkeypatch.setattr(worker, "current_step", "init")
    original = sys.stdout
    try:
        messages, _, _ = _run_worker(monkeypatch, tmp_path, output_mode="srt")
    finally:
        sys.stdout = original
    assert messages[-1]["type"] == "error"
    assert messages[-1].get("stage") == "subtitle_check"


def test_copy_progress_does_not_call_a_written_chunk_a_completed_task(tmp_path, monkeypatch):
    from backend import worker

    source = tmp_path / "听写.txt"
    source.write_text("模拟定稿", encoding="utf-8")
    events = []
    monkeypatch.setattr(worker, "emit", lambda kind, **event: events.append(event))
    with (tmp_path / "new.part").open("xb") as target:
        worker._copy_with_progress(source, target)
    assert events[-1]["percent"] == 99 and events[-1]["message"] == "正在保存文稿"
    assert "100%" not in json.dumps(events)


def test_worker_uses_the_same_log_root_as_the_server(tmp_path):
    # 使用独立进程重现安装版目录，不加载模型和真实配置。
    code = """
import sys
from pathlib import Path
sys.modules['mlx_qwen3_asr'] = sys.modules['qwen_asr'] = None
from backend import runtime_paths
runtime_paths.legacy_data_root = lambda: Path(sys.argv[1]) / 'Data'
from backend import worker
assert worker.LOG_DIR == runtime_paths.legacy_data_root() / 'logs'
"""
    process = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)],
                             text=True, capture_output=True, timeout=30, cwd=Path(__file__).resolve().parents[1])
    assert process.returncode == 0, process.stderr


@pytest.fixture
def active_job(tmp_path, monkeypatch):
    from backend import main

    folder = tmp_path / "progress"
    folder.mkdir()
    source = folder / "video.mp4"
    source.write_bytes(b"fake")
    meta = {"status": "running", "run_id": "test", "stage": "extract", "revision": 1,
            "config": {"outputMode": "txt"}, "source_path": str(source), "file_hash": "a" * 64}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(main, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(main, "JOBS", {"progress": {**meta, "id": "progress", "progress": 5}})
    monkeypatch.setattr(main, "GLOBAL_HASH_INDEX", {"example": {**meta, "job_id": "progress"}})
    monkeypatch.setattr(main, "JOB_ID_TO_HASH", {"progress": "example"})
    monkeypatch.setattr(main, "_PARTIAL_ACTION_LOCKS", {})
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: True)
    return main, folder / "meta.json"


@pytest.mark.parametrize("bad", [{}, {"percent": None}, {"percent": -5}, {"percent": True},
                                 {"percent": float("nan")}, {"percent": float("inf")}, {"percent": 104}])
def test_invalid_or_missing_progress_is_also_cleared_in_memory_and_active_jobs(active_job, bad):
    main, _ = active_job
    event = {"type": "transcription_progress", "run_id": "test", "stage": "transcribe",
             "transcription_phase": "recognizing_speech", "message": "正在听写", **bad}
    state = main._sync_job_from_worker_message("progress", event)
    assert state["percent"] is None and main.JOBS["progress"]["progress"] is None
    assert state == main.get_job("progress")["state"] == main.get_active_jobs()["jobs"][0]["state"]


@pytest.mark.parametrize(("fields", "step"), [
    ({"type": "transcription_progress", "stage": "transcribe",
      "transcription_phase": "organizing", "percent": None}, "subtitle_check"),
    ({"type": "progress", "stage": "transcribe", "percent": 34}, "subtitle_check"),
    ({"type": "progress", "stage": "transcribe", "substage": "checking_subtitles",
      "percent": 35}, "subtitle_check"),
    ({"type": "progress", "stage": "validate", "percent": 98}, "validate"),
    ({"type": "progress", "stage": "copy", "percent": 99}, "copy"),
])
@pytest.mark.parametrize("failure", [False, True])
def test_stage_is_preserved_after_failure_or_exiting_and_reopening(active_job, monkeypatch, fields, step, failure):
    main, meta_path = active_job
    main._sync_job_from_worker_message("progress", {**fields, "run_id": "test", "recognized_language": "zh"})
    if failure:
        latest = main._sync_job_from_worker_message("progress", {
            "type": "error", "run_id": "test", "message": "模拟处理失败"})
        assert latest["phase"] == step and latest["percent"] is None
        late = main._sync_job_from_worker_message("progress", {
            "type": "progress", "run_id": "test", "stage": "extract", "percent": 5})
        assert latest == late and main.JOBS["progress"]["progress"] is None
    monkeypatch.setattr(main.worker_manager, "is_alive", lambda _: False)
    main.JOBS.clear()
    main.GLOBAL_HASH_INDEX.clear()
    main.JOB_ID_TO_HASH.clear()
    main._scan_jobs_into_index((meta_path.parent.parent,))
    state = main.get_job("progress")["state"]
    assert state["phase"] == step
    assert state["status"] == ("error" if failure else "interrupted")
    assert state["percent"] is None and state["translation_skipped"] is True
    assert main.get_active_jobs()["jobs"][0]["state"] == state


def test_new_round_removes_old_activity_error_and_progress_even_when_reusing_job():
    from backend import main
    last = dict(error="上轮报错", failure_kind="partial_delivery_failed", progress=99,
                activity="上轮详情", substage="checking_subtitles", whisper_attempt=2,
                transcription_progress_revision=41, transcription_phase="organizing",
                audio_processed_duration=240, completed_segments=4, process_alive=False)
    last.update(main._round_fields(config={}, run_id="new", run_kind="partial_retry", revision=42))
    assert all(last[key] is None for key in ("error", "failure_kind", "progress", "activity", "substage",
               "whisper_attempt", "transcription_progress_revision", "transcription_phase",
               "audio_processed_duration", "completed_segments", "process_alive"))
    assert main.job_state.build_public_task_state(last)["status"] == "running"
    assert main._export_quality_fields({"recognized_language": "zh"})["recognized_language"] == "zh"


def test_startup_does_not_migrate_installed_directory():
    from backend import main
    import inspect
    assert "remember_windows_data_directory" not in inspect.getsource(main.startup)


def test_only_explicitly_movable_installations_can_change_model_or_task_root():
    directory = _block("let actualOutputDirectory=", "// ============ Subtitle")
    view = _block("async function viewDataDirectories(", "function showPrepareFailure")
    _node(directory + view + r"""
const dialogs=[],calls=[],_configSavePromise=Promise.resolve(),desktopInvoke=null;
function setInfoModal(title,body,actions){dialogs.push({title,body,actions})}
const defaultReply={root:'D:/听墨/Data',models:'D:/听墨/Data/models',jobs:'D:/听墨/Data/jobs',
  output:'E:/我的成品',cuda:'D:/听墨/Data/cuda-runtime'};
let data;
const fetchWithTimeout=()=>fetch();
fetch=async(path,opts={})=>{calls.push(opts.method||'GET');if(!data)throw new Error('模拟断开');
  return {ok:true,json:async()=>data}};
const link=$('prepareDataLocation');
updatePrepareSavePath();
assert.equal(link.hidden,true);
for(const fixed of [true,undefined,false]){
  data={...defaultReply,fixed_root:fixed};
  await viewDataDirectories();
  const current=dialogs.at(-1),buttons=current.actions.map(b=>b.label);
  assert.ok(!buttons.includes('更改成品位置'));
  assert.ok(!current.body.includes(data.output)&&current.body.includes(data.jobs));
  assert.equal(buttons.includes('更改模型和任务文件的位置'),fixed===false);
  assert.equal(link.hidden,fixed!==false);
  assert.equal(typeof link.onclick==='function',fixed===false);
  assert.equal($('savePathDisplay').textContent,data.output);
}
const stale=dialogs.at(-1).actions[0];
data=null;
await loadActualOutputDirectory();
assert.equal(link.hidden,true);
assert.equal(typeof link.onclick==='function',false);
const before=dialogs.length;
await stale.onClick();
assert.equal(dialogs.length,before);
assert.ok(!calls.includes('PUT'));
""")
