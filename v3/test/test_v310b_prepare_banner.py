"""用 Node 执行首页的准备流程，网络和时间由测试控制。"""
import json
import re

from test.test_d1b_frontend import HTML, _function_source, _run_node


_PAGE = r"""
function element(){
  const node={
    innerHTML:'',textContent:'',className:'',style:{},
    setAttribute(){},focus(){},
    appendChild(node){this.detail=node.textContent;this.child=node}
  };
  node.classList={
    add:c=>{node.className+=' '+c},
    remove:c=>{node.className=node.className.split(' ').filter(name=>name!==c).join(' ')},
    contains:c=>node.className.split(' ').includes(c)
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
const repairFlow=target=>calls.push({repair:target});
let env=base, status={}, prepareResult={running:false};
const reloadEnv=async()=>renderEnv(env);
const fetch=async(url,options={})=>{
  const body=options.body?JSON.parse(options.body):null;
  calls.push({url,body,...(url==='/api/logs/open'?{method:options.method,headers:options.headers}:{})});
  const data=url==='/api/models/status'?{prepare:status}:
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
    locationLink:html.includes('更改位置')&&!$('prepareDataLocation').hidden,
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
        "showPrepareFailure", "prepareFailureFromStatus",
        "renderPrepareBanner", "pollPrepareUntilDone",
    )
    return _run_node("\n".join([
        _PAGE, copy, re.search(r"const CUDA_IGNORE_KEY=.*?;", HTML).group(0),
        *(_function_source(name) for name in (*functions, *extra_functions)),
        scenario,
    ]))


def test_banner_picks_one_action_for_fresh_damaged_missing_and_upgrade():
    states = _run_page("""
const fresh={...base,whisper:absent,qwen_asr:absent,model_repair:{has_downloads:false,targets:[]}};
const damaged={...fresh,model_repair:{has_downloads:true,targets:['whisper']}};
const missing={...fresh,model_repair:{has_downloads:true,targets:[]}};
const upgrade={...base,cuda_component:{available:true,status:'incompatible',action:'upgrade',reason:'旧显卡组件需要更新'}};
const noNvidia={...base,cuda_component:{available:false,status:'enabled'}};
const shown=[];
for(const sample of [fresh,damaged,missing,upgrade,noNvidia]){
  $('envBannerAction').textContent='';
  renderEnv(sample);
  shown.push(screen());
}
console.log(JSON.stringify(shown));
""")
    fresh, damaged, missing, upgrade, no_nvidia = states
    assert fresh["title"] == "还缺少生成字幕所需的组件"
    assert [s["button"] for s in states[:4]] == ["一键准备", "一键修复", "一键修复", "一键升级"]
    assert all(s["buttonCount"] == 1 for s in states[:3])
    assert "模型与组件将下载到：C:/TingMo/数据<目录>" == fresh["path"]
    assert "数据<目录>" not in fresh["html"]
    assert fresh["locationLink"] and not fresh["outputLink"]
    assert re.search(
        r'<div class="env-banner-text grow"><strong id="envBannerTitle"></strong>'
        r'<div class="env-location">.*?id="prepareDataLocation".*?</div></div>'
        r'<button type="button" class="btn-small" id="envBannerAction"',
        fresh["html"],
    )
    assert "显卡组件</span>" in upgrade["dots"]
    assert "旧显卡组件需要更新" in upgrade["cuda"]
    assert "detail" not in upgrade
    assert "envStatecuda" not in no_nvidia["dots"]


def test_prepare_progress_keeps_its_stop_button_and_total():
    state = _run_page("""
renderPrepareBanner({running:true,current_item:'显卡组件',item_index:1,total:3,percent:42,overall_percent:19});
console.log(JSON.stringify(screen()));
""")
    assert 'class="btn-plain" onclick="stopPrepareNow()">停止' in state["html"]
    assert "总进度 19%" in state["html"]
    assert 'class="progress-fill" style="width:19%"' in state["html"]


def test_prepare_progress_and_repair_choices_show_current_component_names():
    from backend import model_registry

    expected_names = {
        "qwen_asr": "识别增强组件",
        "sensevoice": "声音分类组件",
    }
    candidates = []
    for key in expected_names:
        entry = model_registry.get_entry(key)
        candidates.append({
            "model_key": key,
            "display_name": entry["display_name"],
            "download_size_bytes": entry["size_bytes"],
        })

    rendered = _run_page(f"const candidates={json.dumps(candidates)};" + """
const progress=candidates.map(({display_name},index)=>{
  renderPrepareBanner({running:true,current_item:display_name,item_index:index+1,total:candidates.length});
  return screen().html;
});
showRepairCandidates(candidates);
const choices=modals[0][2].slice(0,-1).map(({label})=>label);
console.log(JSON.stringify({progress,choices}));
""", extra_functions=("showRepairCandidates",))
    visible_text = " ".join(rendered["progress"] + rendered["choices"])
    assert not re.search(r"辅助识别|分辨说话声", visible_text), visible_text
    for name, progress, choice in zip(
        expected_names.values(), rendered["progress"], rendered["choices"], strict=True
    ):
        assert name in progress
        assert choice.startswith(f"{name}（")


def test_cuda_progress_distinguishes_extract_percentage_from_an_indeterminate_probe():
    result = _run_page("""
const p={running:true,cuda_only:true,cuda_queued:true,cuda_reused_wheel:true,current_item:'显卡组件'};
renderPrepareBanner({...p,cuda_phase:'extract',percent:37,speed_text:'正在解压显卡提速组件'});
const extracting=screen().html;
const extractText=$('cudaPrepareMessage').textContent;
renderPrepareBanner({...p,cuda_phase:'probe',percent:99,speed_text:'正在检查显卡能否加速，首次检查可能需要约 30～60 秒'});
console.log(JSON.stringify({extracting,extractText,probing:screen().html,probeText:$('cudaPrepareMessage').textContent}));
""")
    assert "已找到之前下载好的安装包，跳过下载" in result["extracting"]
    assert "正在解压显卡提速组件" in result["extractText"]
    assert 'style="width:37%"' in result["extracting"]
    assert "首次检查可能需要约 30～60 秒" in result["probeText"]
    assert "progress-fill indeterminate" in result["probing"]
    assert "99%" not in result["probing"]


def test_cuda_ignore_is_versioned_reversible_and_only_for_an_optional_warning():
    result = _run_page("""
const cuda={available:true,status:'not_installed',ready:false,action:'prepare'};
env={...base,cuda_component:cuda};
renderEnv(env);
const first=screen();
$('envBannerIgnore').onclick?.();
const hidden=screen();
renderEnv(env);
const stillHidden=screen();
$('envStatecuda').onclick?.({preventDefault(){}});
const reopened=screen();
$('envBannerIgnore').onclick?.();
$('versionTag').textContent='v3.11';
renderEnv(env);
const newVersion=screen();
renderEnv({...env,whisper:absent});
const mandatoryMissing=screen();
renderPrepareBanner({running:true,cuda_only:true,cuda_queued:true,cuda_phase:'download'});
const installing=screen();
console.log(JSON.stringify({first,hidden,stillHidden,reopened,newVersion,mandatoryMissing,installing}));
""")
    assert "忽略" in result["first"]["html"]
    for key in ("hidden", "stillHidden"):
        assert result[key]["visible"] is False
        assert 'class="env-status-item is-link"' in result[key]["dots"]
    for key in ("reopened", "newVersion"):
        assert result[key]["visible"] is True
        assert 'class="env-status-item is-link"' not in result[key]["dots"]
    assert "忽略" not in result["mandatoryMissing"]["html"]
    assert "忽略" not in result["installing"]["html"]


def test_cuda_banner_uses_its_own_install_action_and_can_open_logs():
    result = _run_page("""
(async()=>{
  env={...base,cuda_component:{available:true,status:'not_installed',action:'prepare'}};
  renderEnv(env);
  const before=screen();
  await $('envBannerLogs').onclick?.({preventDefault(){}});
  await $('envBannerAction').onclick();
  console.log(JSON.stringify({before,calls,modals}));
})();
""")
    assert "仍可生成字幕。识别增强暂用处理器，速度可能较慢。语音识别会单独检查能否用显卡。" in result["before"]["html"]
    assert "打开日志文件夹" in result["before"]["html"]
    assert result["calls"] == [
        {"url": "/api/logs/open", "body": None, "method": "POST",
         "headers": {"X-Video-Subber-Action": "open-logs"}},
        {"url": "/api/prepare", "body": {"model": "large-v2", "cuda_only": True}},
    ]
    assert result["modals"] == []


def test_prepare_and_upgrade_submit_directly_and_directory_link_opens_settings():
    data = _run_page("""
(async()=>{
  await startPrepareNow();
  await startPrepareNow(true);
  const before={calls:calls.slice(),modals:modals.slice()};
  renderEnv({...base,whisper:absent,model_repair:{has_downloads:false}});
  const link=$('prepareDataLocation').onclick;
  if(link)await link({preventDefault(){}});
  console.log(JSON.stringify({before,after:{calls,modals}}));
})();
""")
    assert data["before"] == {
        "calls": [
            {"url": "/api/prepare", "body": {"model": "large-v2", "cuda_only": False}},
            {"url": "/api/prepare", "body": {"model": "large-v2", "cuda_only": True}},
        ],
        "modals": [],
    }
    assert data["after"]["calls"][-1]["url"] == "/api/data-directory"
    title, body, actions = data["after"]["modals"][0]
    assert title == "模型和任务文件的位置"
    assert "成品" not in body
    assert [opt["label"] for opt in actions] == ["更改模型和任务文件的位置", "关闭"]


def test_cuda_failure_stays_visible_across_refresh_and_retries_the_same_operation():
    data = _run_page("""
(async()=>{
  env={...base,cuda_component:{available:true,status:'not_installed',action:'upgrade',reason:'尚未找到匹配的显卡组件'}};
  status={cuda_only:true,models:{cuda_runtime:{ready:false}},
          failures:[{key:'cuda_runtime',message:'显卡组件安装失败：未找到清单 <img src=x>'}]};
  pollPrepareUntilDone(null,'prepare',true);
  await timers.shift()();
  renderEnv(env);
  const failed=screen();
  const retry=$('envBannerAction').onclick;
  if(retry)await retry();
  console.log(JSON.stringify({failed,calls,modals}));
})();
""")
    assert data["failed"]["title"] == "显卡组件安装失败：未找到清单 <img src=x>"
    assert data["failed"]["button"] == "重试"
    assert "<img" not in data["failed"]["html"]
    assert data["calls"][-1] == {"url": "/api/prepare", "body": {"model": "large-v2", "cuda_only": True}}
    assert data["modals"] == []


def test_reload_restores_latest_prepare_failure():
    result = _run_page("""
(async()=>{
  env={...base,sensevoice:absent,model_repair:{has_downloads:true,targets:[]}};
  status={running:false,failures:[{key:'sensevoice',message:'人声分类组件准备失败：模型文件不完整'}]};
  renderEnv(env);
  await fetchModelStatus();
  const afterReload=screen();
  await $('envBannerAction').onclick();
  console.log(JSON.stringify({afterReload,calls}));
})();
""")
    assert result["afterReload"]["title"] == "人声分类组件准备失败：模型文件不完整"
    assert result["afterReload"]["button"] == "重试"
    assert result["calls"][-1] == {"url": "/api/prepare", "body": {"model": "large-v2", "cuda_only": False}}


def test_change_location_updates_the_banner_and_keeps_output_settings_available():
    result = _run_page(r"""
(async()=>{
  env={...base,whisper:absent,model_repair:{has_downloads:false}};
  renderEnv(env);
  await $('prepareDataLocation').onclick({preventDefault(){}});
  modals.at(-1)[2][0].onClick();
  $('infoModalBody').child.value='D:\\听墨数据';
  await modals.at(-1)[2][0].onClick();
  await viewDataDirectories(true);
  console.log(JSON.stringify({view:screen(),calls,settings:modals.at(-1)}));
})();
""")
    assert result["view"]["path"] == r"模型与组件将下载到：D:\听墨数据"
    assert {"url": "/api/data-directory", "body": {"root": r"D:\听墨数据"}} in result["calls"]
    assert any(action["label"] == "更改成品位置" for action in result["settings"][2])


def test_repair_button_uses_the_existing_repair_endpoint_for_damaged_files():
    result = _run_page("""
(async()=>{
  const broken={...base,whisper:absent,model_repair:{has_downloads:true,targets:['whisper']}};
  renderEnv(broken);
  await $('envBannerAction').onclick();
  renderEnv({...broken,model_repair:{has_downloads:true,targets:[]}});
  await $('envBannerAction').onclick();
  console.log(JSON.stringify(calls));
})();
""")
    # 有安装清单的坏模型按文件修，部分下载和升级缺项仍用可续传的准备接口。
    assert result == [
        {"repair": "whisper"},
        {"url": "/api/prepare", "body": {"model": "large-v2", "cuda_only": False}},
    ]


def test_installed_data_root_stays_fixed_while_output_location_can_change():
    data = _run_page("""
(async()=>{
  renderEnv({...base,whisper:absent,model_repair:{has_downloads:false}});
  directoryReply={fixed_root:true,root:'D:/听墨/Data',models:'D:/听墨/Data/models',
    jobs:'D:/听墨/Data/jobs',output:'E:/听墨成品'};
  await viewDataDirectories(true);
  const fixed=screen();
  const link=$('prepareDataLocation').onclick;
  showActualOutputDirectory({root:'C:/未知版本'});
  console.log(JSON.stringify({fixed,link,actions:modals.at(-1)[2].map(a=>a.label),
    missingFlag:screen().locationLink}));
})();
""")
    assert data["fixed"]["path"] == "模型与组件将下载到：D:/听墨/Data/models"
    assert not data["fixed"]["locationLink"] and data["link"] is None
    assert data["actions"] == ["更改成品位置", "关闭"]
    assert data["missingFlag"] is False


def test_choose_installed_model_saves_the_setting_for_the_global_log():
    data = _run_page("""
modelDownloads={'large-v3':{downloaded:true}};
const saved=[];
const saveConfig=async()=>{saved.push(State.settings.model);return true};
(async()=>{
  await onModelDotClick('large-v3');
  await onModelDotClick('large-v3');
  console.log(JSON.stringify({saved,selected:State.settings.model}));
})();
""", ("onModelDotClick", "selectWhisperModel"))
    assert data == {"saved": ["large-v3"], "selected": "large-v3"}
