"""第 21 次内测第三批。执行首页的真实函数，外壳和接口只用离线替身。"""
import json
import re

from backend.config_manager import SUPPORTED_SOURCE_LANGUAGES
from test.test_d1b_frontend import HTML, _function_source, _run_node
from test.test_p476_name_warnings_frontend import _ENV, _REAL_FUNCTIONS, _STATE, _function
from test.test_v310b_prepare_banner import _run_page


def test_i04_same_blue_breathing_lamps():
    assert "width:7px;height:7px;border-radius:50%;flex:0 0 7px" in HTML
    assert "background:var(--check);box-shadow:none;animation:pulseDot 1.1s ease-in-out infinite" in HTML
    assert "@keyframes pulseDot{0%,100%{opacity:.25}50%{opacity:1}}" in HTML


def test_i05_space_is_not_a_path_or_an_invented_zero():
    data = _run_page("""
const rows=[];
for(const free of [128500000000,null,0,8400000000]){
  modelDownloads={required_bytes:8400000000,disk_free_bytes:free,prepare:{model_dir:'D:/private'}};
  updatePrepareSavePath();
  rows.push([screen().path,$('prepareSavePath').classList.contains('space-low')]);
}
console.log(JSON.stringify(rows));
""")
    assert data == [
        ["需要约 8.4 GB 空间 · 当前盘剩余 128.5 GB", False],
        ["需要约 8.4 GB 空间", False],
        ["需要约 8.4 GB 空间 · 当前盘剩余 0.0 GB · 空间不足", True],
        ["需要约 8.4 GB 空间 · 当前盘剩余 8.4 GB", False],
    ]


def test_i06_logs_only_on_failure_even_without_cuda():
    result = _run_page("""
const states=[];
for(const [phase,available] of [['idle',true],['stopped',true],['failed',false],['failed',true]]){
  renderEnvBanner({...base,cuda_component:{available}},{phase},phase==='idle'?'prepare':'repair');
  states.push(screen().html.includes('id="envBannerLogs"'));
}
for(const status of ['not_installed','probe_failed','load_failed','incompatible']){
  renderEnvBanner({...base,cuda_component:{available:true,status}},{phase:'idle'},'repair');
  states.push(screen().html.includes('id="envBannerLogs"'));
}
_prepareFailure={message:'网络错误'};
renderEnvBanner(base,{phase:'idle'},'prepare');
states.push(screen().html.includes('id="envBannerLogs"'));
console.log(JSON.stringify(states));
""")
    assert result == [False, False, True, True, False, True, True, True, True]


def test_i08_gate_controls_entry_and_blocking_and_ignores_stale_reply():
    assert re.search(r'<button id="licenseEntryBtn"[^>]* hidden>', HTML)
    assert 'id="licenseModal"' in HTML and "function submitLicense(" in HTML
    result = _run_node(_function_source("checkLicenseStatus") + """
const entry={hidden:true},modal={open:false,close(){this.open=false}};
const $=id=>id==='licenseEntryBtn'?entry:modal,backendPollGeneration=2;
let licenseBlocked=false,status;
const fetchWithTimeout=async()=>({ok:true,json:async()=>status});
(async()=>{
  const rows=[];
  for(const [gate,activated,generation] of [[false,false,2],[true,false,2],[false,false,1],[true,true,2]]){
    status={license_gate_enabled:gate,enforced:true,activated};
    await checkLicenseStatus(generation);rows.push([entry.hidden,licenseBlocked]);
  }
  console.log(JSON.stringify(rows));
})();
""")
    assert result == [[True, False], [False, True], [False, True], [True, False]]


def test_i09_extraction_reuses_the_bar_and_resets_unknown_progress():
    result = _run_page("""
const banner=$('envBanner'), widths=[];
let redraws=0;
Object.defineProperty(banner,'innerHTML',{set(v){redraws++;this.markup=v},get(){return this.markup}});
banner.querySelector=selector=>banner.markup&&selector==='#prepareFill'?$('prepareFill'):null;
for(const [cuda_phase,percent] of [['extract',24.1],['extract',24.6],['probe',null]]){
  renderPrepareBanner({running:true,cuda_phase,percent,round_percent:cuda_phase==='probe'?null:24});
  const bar=$('prepareFill');
  widths.push([bar.style.width,bar.classList.contains('extracting'),bar.classList.contains('indeterminate')]);
}
console.log(JSON.stringify({widths,redraws}));
""")
    assert result == {"widths": [["24.1%", True, False], ["24.6%", True, False], ["", False, True]], "redraws": 1}
    assert re.search(r"\.progress-fill\.extracting\{[^}]*transition:width", HTML)
    assert "@keyframes extract-shine" in HTML


def test_i12_first_frame_signal_is_scheduled_before_polling():
    load = HTML.split("document.addEventListener('DOMContentLoaded'", 1)[1]
    assert load.index("loadLocalConfig()") < load.index("requestAnimationFrame") < load.index("pollStartup()")
    assert load.count("requestAnimationFrame") == 2
    assert "desktopInvoke('desktop_mark_first_frame_ready').catch(" in load


def test_i13_one_menu_searches_every_supported_language():
    assert 'id="langMore"' not in HTML and 'id="langBack"' not in HTML
    code = HTML[HTML.index("const commonLanguages="):HTML.index("function selectedLanguage")]
    result = _run_node(code + _function_source("renderHomeOptions") + """
const supported=""" + json.dumps(SUPPORTED_SOURCE_LANGUAGES) + """;
const list={children:[],setAttribute(){},replaceChildren(){this.children=[]},
  get childElementCount(){return this.children.length},appendChild(el){this.children.push(el)}};
const input={},$=id=>id==='langSearch'?input:list;
const document={createElement:()=>({dataset:{},setAttribute(){}})},selectedLanguage=()=>'en';
menuKind='language';allSourceLanguages=[...supported,'en','zh'];
function search(q){
  input.value=q;renderHomeOptions();
  return list.children.map(el=>el.dataset.value).filter(Boolean);
}
const all=search(''),firstFive=all.slice(0,5);
const examples=Object.fromEntries(['tu','teq','fa','yi','French','土耳其','tr','TU ER QI','teqy','zzz'].map(q=>[q,search(q)]));
const missing=supported.filter(code=>{
  const syllables=languagePinyin[code]?.split(' ');
  return !syllables||!search(syllables.join('')).includes(code)||!search(syllables.map(s=>s[0]).join('')).includes(code);
});
console.log(JSON.stringify({all,firstFive,examples,missing}));
""")
    assert result["all"] == list(SUPPORTED_SOURCE_LANGUAGES)
    assert result["firstFive"] == ["en", "zh", "ja", "ru", "ko"]
    assert result["missing"] == []
    for query, code in {"tu": "tr", "teq": "tr", "fa": "fr", "yi": "it", "French": "fr",
                        "土耳其": "tr", "tr": "tr", "TU ER QI": "tr", "teqy": "tr"}.items():
        assert code in result["examples"][query]
    assert result["examples"]["zzz"] == []


def test_i14_output_links_share_a_single_row_and_style():
    row = re.search(r'<div class="save-path-actions">(.*?)</div>', HTML, re.S)
    assert row and re.findall(r'id="(savePath\w+)"', row[1]) == ["savePathBtn", "savePathDefault"]
    assert 'style="' not in row[1]
    assert re.search(r"\.save-path-actions\{[^}]*align-items:center", HTML)
    assert re.search(r"\.save-path-actions button\{[^}]*font-size:[^}]*line-height:[^}]*padding:", HTML)


def test_i15_counts_override_obsolete_audio_time_and_percent():
    result = _run_node(_function_source("formatJobProgressText") + """
const state={phase:'transcribe',substage:'recognizing_speech',completed_segments:2,
  display_message:'正在听写 · 已处理 2 分钟 3 秒音频',current_action:'正在听写 45%',activity:'100%'};
console.log(JSON.stringify([5,null].map(total_segments=>formatJobProgressText({...state,total_segments}))));
""")
    assert result == ["正在听写 · 已完成 2 / 5 段", "正在听写 · 已完成 2 段"]


def test_i16_running_to_done_to_close_is_local_and_ready_for_next_input():
    code = _ENV.replace("const showVideoBox=()=>{};", "")
    funcs = ["showVideoBox", "resetMaterial", *[f for f in _REAL_FUNCTIONS if f != "fetchWithTimeout"]]
    result = _run_node(code + "\n" + "\n".join(map(_function, funcs)) + _STATE + """
const df=element(),lpi=element(),uri=element();let linkSelectionPending=false;
nodes.vbSub=element();nodes.fileInput=element();nodes.fileInput.value='old.mp4';
scene='scene-processing';settingsLocked=true;State.autoSource=true;
addJobCard('J','old.mp4');showVideoBox('old.mp4','处理中','J');
applyTaskState('J',state('J','done'));
const before={scene,settingsLocked,auto:State.autoSource,owner:nodes.vbSub.videoChoice.jobId,
  file:nodes.fileInput.value,close:$('stop-J').textContent,step:$('step-J').textContent,
  output:$('result-J').children.map(c=>c.textContent)};
cancelCard('J');
console.log(JSON.stringify({before,closed:!$('card-J'),writes:requestLog.filter(([,method])=>method!=='GET')}));
""")
    assert result == {"before": {"scene": "first", "settingsLocked": False, "auto": False, "owner": None,
                                 "file": "", "close": "×", "step": "已保存到目标文件夹",
                                 "output": ["在文件夹中显示"]}, "closed": True, "writes": []}
    assert re.search(r"\.job-card\{[^}]*width:100%[^}]*height:\d+px", HTML)
    assert "job-card-running" in HTML and "order:-2" in HTML
    assert "换位置继续保存" in HTML and "继续整理文稿" in HTML and "确认重新听写" in HTML


def test_i19_help_is_optional_and_keyboard_accessible():
    assert 'id="apiTip"' not in HTML and "可用平台包括" not in HTML
    assert 'aria-controls="keyGuide"' in HTML and 'aria-expanded="false"' in HTML
    assert 'id="keyGuide"' in HTML and "https://platform.deepseek.com/api_keys" in HTML
    guide = HTML[HTML.index("let keyGuidePinned="):HTML.index("function copyKeyGuideUrl")]
    result = _run_node("""
const document=new EventTarget(),nodes={};
const $=id=>nodes[id]??=Object.assign(new EventTarget(),{
  hidden:true,contains(x){return this===x||this===nodes.keyHelp&&x===nodes.keyHelpBtn},
  setAttribute(key,value){this[key]=value},focus(){document.activeElement=this}
});
""" + guide + """
const btn=$('keyHelpBtn'),snapshots=[];
const snap=()=>snapshots.push([$('keyGuide').hidden,btn['aria-expanded']]);
keyHelp.dispatchEvent(new Event('mouseenter'));snap();
keyHelp.dispatchEvent(new Event('mouseleave'));snap();
keyHelp.dispatchEvent(new Event('mouseenter'));btn.onclick();keyHelp.dispatchEvent(new Event('mouseleave'));snap();
btn.onclick();snap();
btn.onclick();document.dispatchEvent(new Event('pointerdown'));snap();
btn.focus();btn.onclick();document.dispatchEvent(Object.assign(new Event('keydown'),{key:'Escape'}));snap();
console.log(JSON.stringify(snapshots));
""")
    shown, hidden = [False, "true"], [True, "false"]
    assert result == [shown, hidden, shown, hidden, hidden, hidden]


def test_i20_custom_other_models_are_selectable_and_account_bound():
    names = ["setApiInlineFieldVisible", "setApiCustomModelVisible", "_isCustomPlaceholder",
             "editingPlatformDefault", "modelAccountMatches", "modelAccountChanged", "clearModelList",
             "_readModelFromForm", "onPlatformChange", "_pickBestModel", "_restoreEditModel",
             "_clearLoadingHint", "modelFetchHint", "fetchAndFillModels"]
    result = _run_node("\n".join(map(_function_source, names)) + """
function field(){return {children:[],style:{},classList:{toggle(){}},value:'',
  get options(){return this.children.flatMap(c=>c.label?c.children:c)},
  set innerHTML(v){this.children=[];this.value=''},appendChild(el){this.children.push(el)}}}
const elements={},$=id=>elements[id]??=field(),document={createElement:field};
const State={settings:{apiKeys:[]}};let _editingKeyIdx=-1,_modelReqSeq=0;
$('apiPlatform').value='custom';$('apiEndpoint').value='https://test.invalid';$('apiKeyInput').value='fake';
const other={id:'other',name:'<img>备用型号'};
let models=[{id:'main',name:'主型号'}];
const fetch=async()=>({ok:true,json:async()=>({models,other_models:[other]})});
(async()=>{
  await fetchAndFillModels();
  const sel=$('apiModel'),group=sel.children.find(e=>e.label==='其他模型…');
  const initial=sel.value;
  _restoreEditModel('other');const selected=_readModelFromForm();
  $('apiKeyInput').value='changed';onPlatformChange();const count=sel.options.length;
  models=[];await fetchAndFillModels();
  const fallbackOnly=sel.value;_restoreEditModel('other');
  console.log(JSON.stringify([initial,group?.children[0].textContent,selected,count,fallbackOnly,_readModelFromForm()]));
})();
""")
    assert result == ["main", "<img>备用型号", "other", 0, "", "other"]
