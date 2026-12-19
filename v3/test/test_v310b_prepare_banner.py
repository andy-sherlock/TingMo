"""用 Node 执行首页的准备流程，网络和时间由测试控制。"""
import json
import re

from test.test_d1b_frontend import HTML, _function_source, _run_node


_PAGE = r"""
function element(){
  const node={
    innerHTML:'',textContent:'',className:'',style:{},
    setAttribute(){},focus(){},
    querySelector(selector){return this.innerHTML.includes('id="'+selector.slice(1)+'"')?$(selector.slice(1)):null},
    appendChild(node){this.detail=node.textContent;this.child=node}
  };
  node.classList={
    add:c=>{node.className+=' '+c},
    remove:c=>{node.className=node.className.split(' ').filter(name=>name!==c).join(' ')},
    contains:c=>node.className.split(' ').includes(c),
    toggle(c,on){this.remove(c);if(on)this.add(c)}
  };
  return node;
}
const elements={};
const $=id=>elements[id]??=element();
$('versionTag').textContent='v3.10';
const storage=new Map();
const localStorage={getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)};
const document={getElementById:()=>null,createElement:element};
const window={};
const cudaEnabling=false;const refreshStartupButton=()=>{};let modelStatusRequest=0;
let latestEnvStatus=null,_envCheckedOnce=false,_prepareBannerActive=false,_prepareFailure=null;
let backendPollGeneration=0, canChangeDataRoot=true, directoryReply=null;
let downloadDirectory='C:/TingMo/数据<目录>',outputDirectoryRequest=0;
const State={settings:{model:'large-v2'}};
const _configSavePromise=Promise.resolve(true);
const ready={installed_pkg:true,model_ready:true,ready:true};
const absent={installed_pkg:true,model_ready:false,ready:false};
const base={ffmpeg:{installed:true},whisper:ready,qwen_asr:ready,qwen_aligner:ready,sensevoice:ready};
const calls=[],modals=[],timers=[];
const setTimeout=fn=>timers.push(fn);
const setInfoModal=(...args)=>modals.push(args);
const showToast=()=>{};
const updateSavePathDisplay=()=>{};
let actualOutputDirectory='';
let modelDownloads={};
const location={search:''};
const buildModelSlider=()=>{},renderModelProgress=()=>{},refreshStartBtn=()=>{};
const settingsLocked=false, desktopInvoke=null;

let env=base,status={phase:'idle',models:{},lamps:{}},action=null,prepareResult={running:false};
const reloadEnv=async()=>renderEnv(env);
const fetch=async(url,options={})=>{
  const body=options.body?JSON.parse(options.body):null;
  calls.push({url,body,...(url==='/api/logs/open'?{method:options.method,headers:options.headers}:{})});
  const data=url==='/api/models/status'?{prepare:status,prepare_action:action,required_bytes:8400000000,disk_free_bytes:null}:
    url==='/api/data-directory'?directoryReply||{root:body?.root||downloadDirectory,fixed_root:false,models:'models',jobs:'jobs',output:'成品'}:prepareResult;
  return {ok:true,json:async()=>data};
};
function screen(){
  const html=$('envBanner').innerHTML;
  return {
    title:$('envBannerTitle').textContent||html.match(/<strong>(.*?)<\/strong>/)?.[1]||'',
    button:$('envBannerAction').textContent||html.match(/class="btn-small"[^>]*>([^<]*)/)?.[1]||'',
    buttonCount:(html.match(/class="btn-small"/g)||[]).length,
    detail:$('envBanner').detail,
    path:$('prepareSavePath').textContent,
    reason:$('prepareReason').textContent,locationLink:html.includes('更改模型和任务文件的位置')&&!$('prepareDataLocation').hidden,
    outputLink:html.includes('更改成品位置'),
    cuda:$('envStatecuda').title||'',
    dots:$('envPill').innerHTML,
    visible:$('envBanner').classList.contains('show'),
    html
  };
}
"""


def _run_page(scenario, extra_functions=()):
    copy = re.search(r"const _COMP_COPY=\{.*?\n\};", HTML, re.S).group(0)
    functions = (
        "_envComponents", "renderEnvStatusLine", "renderEnv", "renderEnvBanner",
        "updatePrepareSavePath", "showActualOutputDirectory", "viewDataDirectories",
        "chooseDataDirectory", "startPrepareNow", "fetchModelStatus",
        "showPrepareFailure", "repairFlow", "stopPrepareNow",
        "renderPrepareBanner", "pollPrepareUntilDone",
    )
    return _run_node("\n".join([
        _PAGE, copy,
        *(_function_source(name) for name in (*functions, *extra_functions)),
        scenario,
    ]))


def test_backend_selects_prepare_or_smart_repair_even_after_reopening():
    result = _run_page("""
(async()=>{
  const states=[];
  for(const [next,phase] of [['prepare','idle'],['repair','stopped'],['repair','failed']]){
    action=next;status={phase,model_dir:'D:/models',cuda_dir:'D:/cuda',lamps:{},issues:[]};
    env={...base,whisper:absent};
    await fetchModelStatus();renderEnv(env);states.push(screen());
    await $('envBannerAction').onclick();
  }
  console.log(JSON.stringify({states,calls}));
})();
""")
    assert [s["button"] for s in result["states"]] == ["一键准备", "修复", "修复"]
    assert all(s["buttonCount"] == 1 for s in result["states"])
    assert all(s["path"] == "需要约 8.4 GB 空间" for s in result["states"])
    operations = [c for c in result["calls"] if c["url"] in ("/api/prepare", "/api/repair")]
    assert [c["url"] for c in operations] == ["/api/prepare", "/api/repair", "/api/repair"]
    assert all("target" not in c["body"] for c in operations)


def test_prepare_and_repair_show_member_round_space_and_measurable_progress():
    data = _run_page("""
const out=[];
modelDownloads={required_bytes:1200000000,disk_free_bytes:9800000000};
for(const [i,phase,key] of [[1,'preparing','whisper'],[2,'repairing','qwen_fa']]){
  renderPrepareBanner({running:i===1,repair:{repairing:i===2},phase,round_index:i,round_total:4,
    lamp_id:'test',lamps:{test:{name:'识别增强'}},item_key:key,models:{[key]:{display_name:key}},
    target_dir:'D:/模型<实际目录>/'+key,round_percent:42,speed_text:'正在核对文件'});
  out.push({title:$('prepareTitle').textContent,space:$('prepareSavePath').textContent,
    item:$('prepareItem').textContent,html:$('envBanner').innerHTML,width:$('prepareFill').style.width,
    stop:!$('prepareStop').hidden});
}
console.log(JSON.stringify(out));
""")
    for i, (entry, key) in enumerate(zip(data, ["whisper", "qwen_fa"]), 1):
        assert f"第 {i} 轮，共 4 轮" in entry["title"] and "识别增强" in entry["title"]
        assert key in entry["item"] and entry["space"] == "需要约 1.2 GB 空间 · 当前盘剩余 9.8 GB"
        assert "<实际目录>" not in entry["html"] and "打开日志文件夹" not in entry["html"]
        assert entry["width"] == "42%"
        assert entry["stop"] == (i == 1)


def test_gpu_probe_retains_real_reason_and_uses_indeterminate_progress():
    result = _run_page("""
renderPrepareBanner({running:true,phase:'preparing',lamp_id:'gpu_acceleration',
  lamps:{gpu_acceleration:{name:'显卡组件'}},target_dir:'E:/cuda/pack',cuda_reused_wheel:true,
  speed_text:'正在检查显卡能否加速',round_percent:null});
console.log(JSON.stringify({title:$('prepareTitle').textContent,item:$('prepareItem').textContent,
  space:$('prepareSavePath').textContent,moving:$('prepareFill').classList.contains('indeterminate')}));
""")
    assert result == dict(title="正在准备显卡组件", item="正在检查显卡能否加速 · 已复用之前下载的显卡安装包",
                          space="", moving=True)


def test_optional_failure_acceptance_and_log_follow_backend_facts():
    result = _run_page("""
(async()=>{
  const states=[];
  for(const flag of [false,'true',true]){
    modelDownloads={prepare_action:'repair',prepare:{phase:'failed',lamp_id:'gpu_acceleration',
      issues:[{lamp_name:'显卡组件',message:'<文件未通过核对>',suggestion:'请腾出空间'}],
      can_accept_current_state:flag}};
    renderEnv({...base,cuda_component:{available:true,status:'probe_failed',reason:'检查用时过长'}});
    states.push(screen());
  }
  await $('envBannerLogs').onclick({preventDefault(){}});
  console.log(JSON.stringify({states,calls}));
})();
""")
    assert ['id="acceptPrepareState"' in s["html"] for s in result["states"]] == [False, False, True]
    for s in result["states"]:
        assert "<文件未通过核对>" in s["reason"] and "请腾出空间" in s["reason"]
        assert "<文件未通过核对>" not in s["html"] and "检查用时过长" in s["reason"]
    assert result["calls"][-1]["headers"] == {"X-Video-Subber-Action": "open-logs"}


def test_only_movable_roots_offer_relocation_outside_output_settings():
    data = _run_page("""
(async()=>{
  const states=[];
  for(const fixed_root of [true,undefined,false]){
    directoryReply={fixed_root,root:'D:/Data',models:'D:/models',jobs:'D:/jobs',output:'E:/成品'};
    await viewDataDirectories();updatePrepareSavePath();
    states.push({link:!$('prepareDataLocation').hidden,dialog:modals.at(-1)});
  }
  console.log(JSON.stringify(states));
})();
""")
    assert [s["link"] for s in data] == [False, False, True]
    for i, state in enumerate(data):
        title, body, actions = state["dialog"]
        assert title == "模型和任务文件的位置" and "D:/jobs" in body and "E:/成品" not in body
        assert [a["label"] for a in actions] == (["更改模型和任务文件的位置", "关闭"] if i == 2 else ["关闭"])


def test_choose_installed_model_saves_the_setting_for_the_global_log():
    data = _run_page("""
modelDownloads={'large-v3':{downloaded:true}};
const saved=[];
const saveConfig=async()=>{saved.push(State.settings.model);return true};
(async()=>{
  await onModelDotClick('large-v3');await onModelDotClick('large-v3');
  console.log(JSON.stringify({saved,selected:State.settings.model}));
})();
""", ("onModelDotClick", "selectWhisperModel"))
    assert data == {"saved": ["large-v3"], "selected": "large-v3"}
