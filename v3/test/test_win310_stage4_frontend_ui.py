"""第 20 次内测阶段四。正式首页、隔离的本机 API 和真实无头 Chromium。"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

V3 = Path(__file__).resolve().parents[1]
HTML = (V3 / "frontend/index.html").read_text(encoding="utf-8")


def test_checking_light_matches_approved_demo():
    assert "--check:#0071e3;" in HTML and "--check:#56a9ff;" in HTML
    assert ".env-dot{width:7px;height:7px;" in HTML
    assert "box-shadow:none;animation:pulseDot 1.1s ease-in-out infinite" in HTML
    assert "@keyframes pulseDot{0%,100%{opacity:.25}50%{opacity:1}}" in HTML


def test_home_controls_and_output_drawer():
    assert 'id="languageLine"' in HTML and 'id="outputBtn"' in HTML
    assert 'id="outputModeSelect"' not in HTML
    assert all(f'id="{name}"' in HTML for name in ("subToggle", "stylePreview", "modelDots", "savePathDefault"))


@pytest.mark.parametrize("contract", [
    "/api/source-languages", "/api/preferences", "/api/prepare/accept", "can_accept_current_state",
    "stage_labels", "current_action", "recovery_actions", "missing_outputs", "job-output-directory",
    "change_save_location", "rebuild", "repair_record", "complete_delivery", "retranscribe",
    "locate_source", "inspect_files", "export_original", "fill_key",
])
def test_wires_backend_contract(contract):
    assert contract in HTML


def test_progress_has_no_numeric_label_and_filename_is_plain_text():
    assert 'class="job-card-percent"' not in HTML
    assert "nameEl.textContent=safeName" in HTML
    assert not re.search(r'innerHTML\s*=\s*[^;\n]*\$\{(?:filename|safeName)\}', HTML)


def test_required_runtime_failure_offers_repair_before_submission():
    from test.test_d1b_frontend import _STUB, _function_source, _run_node
    harness = _STUB.replace("const envRuntimeBlocked=()=>false", "const envRuntimeBlocked=()=>true")
    result = _run_node(harness + _function_source("startJob") + """
const modelDownloads={prepare_action:'repair'},modals=[];
function openRepairModal(){modals.push('repair')}
function openRuntimeBlockedModal(){modals.push('blocked')}
State.localPath='/offline/source.mp4';
startJob().then(()=>console.log(JSON.stringify({modals,gate:gateCalls.length,posts:fetched.length})));
""")
    assert result == {"modals": ["repair"], "gate": 0, "posts": 0}


def seed_recovery_jobs(home, scenario):
    """给每种结果留下不同的文件。由正式后台根据磁盘内容决定能展示和执行的操作。"""
    import hashlib
    from types import SimpleNamespace
    from backend import main, worker
    from backend.core.sound_map import canonical_json_bytes
    from backend.output_artifacts import output_file_receipt, record_output_folder
    from test.test_win310_s2 import prepare_mux

    cases = (["fill_key", "export_original"] if scenario == "waiting" else
             ["change_save_location", "rebuild", "repair_record", "complete_delivery",
              "retranscribe", "locate_source", "inspect_files"])
    for action in cases:
        job = main.JOBS_DIR / action
        job.mkdir()
        run = "a" * 32
        original = job / ("原片_文字_.mp4" if sys.platform == "win32" else "原片<文字>.mp4")
        original.write_bytes(action.encode())
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        mode = "srt" if scenario == "waiting" else "txt"
        cfg = dict(outputMode=mode, source_language="ko", model="large-v2")
        meta = dict(id=action, status="error", run_id=run, revision=3, stage="copy", config=cfg,
                    failure_kind="product_delivery_failed", file_hash=digest, source_path=str(original))
        if scenario == "waiting":
            meta.update(failure_kind="no_key", stage="translate", error="需要填写翻译密钥。")
        meta_file = job / "meta.json"
        meta_file.write_text(json.dumps(meta))
        segment = worker.Segment(1, 0., 1., "offline")
        segment.zh = segment.text
        if action in ("rebuild", "locate_source"):
            cache = job / "cache" / digest[:12]
            cache.mkdir(parents=True)
            rows = [dict(id=1, start=0., end=1., text="offline")]
            receipt = dict(language_decision=dict(language="ko", language_source="manual", locked=True),
                           segments_fingerprint=hashlib.sha256(canonical_json_bytes(rows)).hexdigest())
            (cache / "transcript.json").write_text(json.dumps(dict(version=2, segments=rows, receipt=receipt)))
            if action == "locate_source":
                original.unlink()
        elif action in ("change_save_location", "repair_record", "inspect_files"):
            txt = job / "原片.txt"
            txt.write_text(segment.text)
            worker._remember_export_material(job, run, digest, [segment], output_mode="txt", txt_path=txt)
            if action == "repair_record":
                assert worker._deliver_outputs(job, cfg, run, srt_path=None, video_path=None,
                                              output_mode="txt", txt_path=txt, on_delivered=lambda: True)
            if action == "inspect_files":
                txt.write_text("changed")
                (job / ".exports" / run / txt.name).write_text("changed")
        elif action == "complete_delivery":
            data = SimpleNamespace(job=job, cfg=cfg, meta=meta, run=run, seg=segment)
            video, _ = prepare_mux(data)
            saved = home / "部分交付"
            saved.mkdir()
            target = saved / video.name
            shutil.copyfile(video, target)
            assert record_output_folder(job, run, saved, files={"mux": output_file_receipt(target, created=True)},
                                        output_mode="mux")


def serve(home):
    """运行正式 HTTP 路由。以临时文件代替下载、显卡、模型进程及联网平台。"""
    import uvicorn
    from backend import license_verify, main, model_manager, model_registry, prepare_manager, worker

    # 源码测试沿用 conftest 的离线授权配置。
    license_verify.DEFAULT_PUBLIC_KEY_B64 = ""

    def deny_network(event, args):
        if event == "socket.connect" and isinstance(args[1], tuple):
            assert args[1][0] in ("127.0.0.1", "::1", "localhost"), "离线测试禁止对外连接"
    sys.addaudithook(deny_network)
    ready = dict(installed=True, installed_pkg=True, model_ready=True, ready=True, runtime_ready=True)
    environment = {k: ready for k in ("whisper", "qwen_asr", "qwen_aligner", "sensevoice")}
    environment.update(ffmpeg=dict(installed=True, has_libass=True),
                       cuda_component=dict(available=True, status="enabled", ready=True))
    main._startup_status = ("complete", environment)
    main.check_all = lambda: dict(environment)
    model_registry.cuda_component_status = lambda: environment["cuda_component"]
    model_registry.model_repair_status = lambda *a, **kw: dict(has_downloads=False, targets=[])
    model_manager.get_model_status = lambda: {m: dict(downloaded=True) for m in model_manager.MODELS}
    model_manager.is_model_loadable = lambda *a, **kw: True
    running = set()
    main.worker_manager.start = lambda jid, *a, **kw: running.add(jid)
    main.worker_manager.is_alive = running.__contains__
    main.worker_manager.wait_for_terminal_exit = lambda *a: True
    sample = home / "models-status.json"
    def snapshot():
        return json.loads(sample.read_text()) if sample.exists() else dict(prepare=dict(phase="idle", models={}))
    prepare_manager.get_prepare_status = lambda: snapshot()["prepare"]
    prepare_manager.get_prepare_action = lambda *a, **kw: snapshot().get("prepare_action")
    def advance(action, result):
        update = home / (action + ".json")
        if update.exists():
            update.replace(sample)
        return result
    prepare_manager.start_prepare = lambda **kw: advance("prepare", dict(running=True, queued=["whisper"]))
    prepare_manager.stop_prepare = lambda: advance("stop", dict(ok=True))
    prepare_manager.start_repair = lambda **kw: advance("repair", dict(status="started"))
    prepare_manager.accept_current_state = lambda: advance("accept", dict(using_cpu=True))
    def forbidden(*args, **kwargs):
        raise AssertionError("测试不应发起翻译、试连或打开系统文件管理器")
    main._probe_api_keys = main._reveal_in_file_manager = forbidden
    # 真的在隔离目录交付一份 TXT，让成品目录接口自行核对本轮文件和交付记录。
    job = main.JOBS_DIR / "finished"
    job.mkdir(parents=True)
    txt = job / "已交付.txt"
    txt.write_text("听墨离线测试", encoding="utf-8")
    cfg = dict(outputMode="txt", source_language="en", savePath="")
    meta = dict(id=job.name, run_id="finished-run", revision=8, status="done", config=cfg,
                actual_output_mode="txt", result_txt=str(txt), result_run_id="finished-run",
                output_ready=True, delivery_status="delivered", failed_count=0)
    (job / "meta.json").write_text(json.dumps(meta))
    assert worker._deliver_outputs(job, cfg, meta["run_id"], srt_path=None, video_path=None,
                                   output_mode="txt", txt_path=txt, on_delivered=lambda: True)
    main.JOBS[job.name] = meta
    scenario = os.environ["TINGMO_UI_SCENARIO"]
    if scenario in ("waiting", "recovery"):
        seed_recovery_jobs(home, scenario)
    (home / "选号.mp4").write_bytes(b"offline-fixture")
    (home / "用户选择").mkdir()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        (home / "port").write_text(str(listener.getsockname()[1]))
        uvicorn.Server(uvicorn.Config(main.app, lifespan="off", log_level="error")).run(sockets=[listener])


@pytest.fixture
def browser_backend(request):
    with tempfile.TemporaryDirectory(prefix="tingmo-ui-") as tmp:
        home = Path(tmp).resolve()
        env = {**os.environ, "TMPHOME": str(home), "HOME": str(home), "USERPROFILE": str(home),
               "XDG_CACHE_HOME": str(home / "cache"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TINGMO_UI_SCENARIO": request.node.callspec.params["scenario"],
               "VSUB_DESKTOP_TOKEN": "stage-four-offline", "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("VSUB_INSTALL_DIR", None)
        env.pop("VSUB_LICENSE_PUBLIC_KEY", None)
        child = subprocess.Popen([sys.executable, "-c",
            "from test.test_win310_stage4_frontend_ui import serve; from pathlib import Path; "
            "import os; serve(Path(os.environ['TMPHOME']))"], cwd=V3, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            deadline = time.monotonic() + 20
            while not (home / "port").exists():
                assert child.poll() is None, child.stdout.read()
                assert time.monotonic() < deadline, "隔离后台启动超时"
                time.sleep(.03)
            port = int((home / "port").read_text())
            yield home, port
        finally:
            child.terminate()
            try:
                child.communicate(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate(timeout=3)
        with socket.socket() as probe:
            assert probe.connect_ex(("127.0.0.1", port)) != 0
    assert not home.exists()


_BROWSER = r"""
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {chromium}=require('playwright');
const {home,port,scenario,chrome}=JSON.parse(process.env.TINGMO_UI_FIXTURE);
const base='http://127.0.0.1:'+port, endpoint=p=>base+'/api/'+p;
const save=(name,obj)=>{
  const file=path.join(home,name+'.json');
  fs.writeFileSync(file+'.tmp',JSON.stringify(obj));fs.renameSync(file+'.tmp',file);
};
(async()=>{
  let inspectedPage;
  const browser=await chromium.launch({headless:true,...(chrome?{executablePath:chrome}:{})});
  try{
    const context=await browser.newContext({viewport:{width:940,height:760},colorScheme:'light',
      userAgent:'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/140.0 Safari/537.36'});
    const page=await context.newPage(), errors=[],unexpected=[],posts=[],lookups=[];
    inspectedPage=page;page.setDefaultTimeout(4000);
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
    page.on('pageerror',e=>errors.push(e.message));
    await context.route('**/*',r=>{
      if(new URL(r.request().url()).origin===base)return r.continue();
      unexpected.push(r.request().url());return r.abort();
    });
    await page.route('**/favicon.ico',r=>r.fulfill({status:204}));
    page.on('request',r=>{
      if(r.method()==='POST')posts.push({url:new URL(r.url()).pathname,body:r.postData()});
      if(r.headers()['x-video-subber-action']==='job-output-directory')lookups.push(r.url());
    });
    if(scenario!=='home')await page.addInitScript(({port,home})=>{
      window.pickerCalls=[];window.nextFolder=null;window.firstFrames=0;
      window.__TAURI_INTERNALS__={invoke:async(cmd,args)=>{
        if(cmd==='desktop_mark_first_frame_ready'){window.firstFrames++;return}
        if(cmd==='desktop_update_status')return {phase:'disabled'};
        if(cmd==='desktop_backend_status')return [port,'stage-four-offline','',''];
        if(cmd==='desktop_pick_video'){
          window.pickerCalls.push({folder:args.folder,modal:document.querySelector('#infoModalOverlay').classList.contains('active')});
          return args.folder?window.nextFolder:home+'/选号.mp4';
        }
        return null;
      }};
    },{port,home});
    const el=s=>page.locator(s), click=s=>el(s).click(), t=s=>el(s).innerText();
    const wait=async fn=>{const end=Date.now()+5500;while(!await fn()){
      if(errors.length)throw Error(errors.join('\n'));
      assert.ok(Date.now()<end,'等待界面超时 '+fn);await new Promise(resolve=>setTimeout(resolve,25));
    }};
    const ready=async()=>{await page.goto(base);await page.waitForFunction(()=>startupPhase==='ready');};
    const choose=async(mode)=>{await click('#outputBtn');await click('#homeOptions [data-value="'+mode+'"]')};
    const config=async()=>(await context.request.get(endpoint('config'))).json();
    const localFile=(name)=>el('#fileInput').setInputFiles({name,mimeType:'video/mp4',buffer:Buffer.from('offline')});
    const selectLang=async(code)=>{await click('#langBtn');await click('#homeOptions [data-value="'+code+'"]')};
    const noProgressNumber=async()=>assert.doesNotMatch(await t('#jobCards'),/\d\s*[%％]|任务有回应|回应秒数/);
    const payloads=action=>posts.filter(p=>p.url.endsWith(action)).map(p=>JSON.parse(p.body||'{}'));

    if(scenario==='home'){
      await ready();
      assert.equal((await config()).source_language,'en');
      assert.equal(await el('#languageLine').isVisible(),false);
      for(const mode of ['mux','srt','txt','burn']){
        await choose(mode);await wait(async()=>(await config()).outputMode===mode);
      }
      assert.equal(posts.filter(p=>p.url==='/api/jobs').length,0);
      const chooser=page.waitForEvent('filechooser');await click('#dz');
      await (await chooser).setFiles({name:'访谈.mp4',mimeType:'video/mp4',buffer:Buffer.from('test')});
      assert.equal(await t('#languageName'),'英语');
      await click('#langBtn');
      assert.ok(await el('#langSearch').evaluate(e=>e===document.activeElement));
      assert.deepEqual((await el('#homeOptions button').allTextContents()).slice(0,5),['英语','中文','日语','俄语','韩语']);
      const rows=await el('#homeOptions button').evaluateAll(bs=>bs.map(b=>b.getBoundingClientRect().left));
      assert.equal(new Set(rows).size,1);
      const langs=await (await context.request.get(endpoint('source-languages'))).json();
      await wait(async()=>(await el('#homeOptions button').count())===100);
      assert.equal(await el('#homeOptions [role="separator"]').count(),1);
      assert.deepEqual(await el('#homeOptions button').evaluateAll(bs=>bs.map(b=>b.dataset.value)),langs.supported);
      for(const [query,code] of [['tu','tr'],['teq','tr'],['fa','fr'],['yi','it'],['French','fr'],['yue','yue']]){
        await el('#langSearch').fill(query);assert.ok(await el('#homeOptions [data-value="'+code+'"]').isVisible());
      }
      await el('#langSearch').fill('法语');await click('#homeOptions [data-value="fr"]');
      await wait(async()=>(await config()).source_language==='fr');
      await click('#autoBtn');assert.equal(await t('#languageName'),'自动识别');assert.ok(await el('#autoSelected').isVisible());
      assert.ok(!payloads('/preferences').some(p=>p.source_language==='auto'));
      await selectLang('ja');await wait(async()=>(await config()).source_language==='ja');
      await click('#autoBtn');
      const sample='访谈<b>字面名.mp4';
      await el('#videoBox').evaluate((box,name)=>{const data=new DataTransfer();data.items.add(new File(['a'],name));
        box.dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:data}));},sample);
      assert.equal(await t('#vbName'),sample);assert.equal(await el('#vbName b').count(),0);
      assert.equal(await t('#languageName'),'日语');
      await localFile('访谈.mp3');assert.match(await t('#startBtn'),/SRT/);assert.equal((await config()).outputMode,'burn');
      await ready();await el('#urlInput').fill('https://www.bilibili.com/video/offline');
      await el('#urlInput').dispatchEvent('paste');await wait(()=>el('#languageLine').isVisible());
      assert.equal(await t('#languageName'),'日语');assert.match(await t('#startBtn'),/字幕固定/);
      await click('#videoChangeBtn');await localFile(sample);await choose('txt');
      const uploaded=page.waitForResponse(r=>r.url()===endpoint('jobs')&&r.request().method()==='POST');
      await click('#startBtn');assert.ok((await uploaded).ok());
      await el('.job-card-name').waitFor();assert.equal(await t('.job-card-name'),sample);
      assert.equal(await el('.job-card-name *').count(),0);
      assert.ok(posts.find(p=>p.url==='/api/jobs').body.includes('"source_language":"ja"'));
    }

    if(scenario==='prepare'){
      let hold;
      const waiting=new Promise(r=>hold=r);
      await page.route('**/api/health*',async r=>{await waiting;await r.continue()});
      const models=path.join(home,'models'),cuda=path.join(home,'cuda-runtime');
      const ids=['speech_recognition','recognition_enhancement','sound_classification','video_processing','gpu_acceleration'];
      const titles=['语音识别','识别增强','声音分类','视频处理','显卡组件'];
      const inventory=(phase,selected=-1,extra={})=>{
        const running=phase==='preparing',repairing=phase==='repairing';
        const lamps=Object.fromEntries(ids.map((id,i)=>[id,{name:titles[i],state:i===selected?phase:'ready'}]));
        return {prepare_action:phase==='idle'?'prepare':['failed','stopped'].includes(phase)?'repair':null,
          prepare:{phase,running,repair:{repairing},model_dir:models,cuda_dir:cuda,lamps,
          models:{whisper:{size_bytes:8400000000,ready:false,display_name:'语音识别'}},
          lamp_id:ids[selected],lamp_name:titles[selected],issues:[],...extra}};
      };
      save('models-status',inventory('idle'));
      await page.goto(base,{waitUntil:'domcontentloaded'});await el('.env-dot.checking').first().waitFor();
      await page.waitForFunction(()=>firstFrames===1);
      assert.equal(await el('#licenseEntryBtn').isVisible(),false);
      for(const [theme,colour] of [['light','rgb(0, 113, 227)'],['dark','rgb(86, 169, 255)']]){
        await page.emulateMedia({colorScheme:theme});
        await wait(async()=>await el('.env-dot.checking').first().evaluate((e,c)=>getComputedStyle(e).backgroundColor===c,colour));
        const actual=await el('.env-dot.checking').evaluateAll(ds=>ds.map(d=>{
          const s=getComputedStyle(d),a=d.getAnimations().find(a=>a.animationName==='pulseDot');
          return [s.width,s.height,s.animationDuration,s.boxShadow,s.backgroundColor,a.startTime,a.effect.getKeyframes().map(k=>Number(k.opacity))];
        }));
        assert.equal(actual.length,5);
        for(const row of actual){
          assert.deepEqual(row.slice(0,5),['7px','7px','1.1s','none',colour]);
          assert.equal(row[5],actual[0][5]);assert.deepEqual(row[6],[.25,1,.25]);
        }
      }
      hold();await page.waitForFunction(()=>startupPhase==='ready');await el('#envBannerAction').waitFor();
      assert.match(await t('#envBanner'),/一键准备/);
      assert.match(await t('#prepareSavePath'),/^需要约 8\.4 GB 空间 · 当前盘剩余 \d+\.\d GB/);
      assert.equal(await el('#envBannerLogs').count(),0);
      const target=path.join(models,'离线<稿>','听写');
      const working=inventory('preparing',0,{round_index:1,round_total:4,item_key:'whisper',target_dir:target});
      save('prepare',working);await click('#envBannerAction');
      await el('#prepareStop').waitFor();
      assert.match(await t('#prepareTitle'),/第 1 轮，共 4 轮.*语音识别/);
      assert.ok(!(await t('#envBanner')).includes(target));
      assert.equal(await el('#envBannerLogs').count(),0);
      const required=inventory('stopped',1,{issues:[{lamp_name:'识别增强',message:'文件核对失败',suggestion:'请修复'}],can_accept_current_state:false});
      save('stop',required);await click('#prepareStop');
      await wait(async()=>(await t('#envBanner')).includes('文件核对失败'));
      assert.equal(await el('#acceptPrepareState').count(),0);
      const gpuTarget=path.join(cuda,'实际版本');
      const extracting=percent=>inventory('repairing',4,{round_index:2,round_total:2,item_key:'cuda_runtime',
        target_dir:gpuTarget,cuda_phase:'extract',percent});
      save('repair',extracting(32.1));
      await click('#envBannerAction');await el('#prepareFill.extracting').waitFor();
      assert.match(await t('#prepareTitle'),/第 2 轮，共 2 轮.*修复显卡组件/);
      const fill=await el('#prepareFill').elementHandle();
      save('models-status',extracting(37.8));
      await wait(()=>fill.evaluate(e=>e.isConnected&&e.style.width==='37.8%'));
      assert.deepEqual(await fill.evaluate(e=>[getComputedStyle(e).transitionProperty,
        getComputedStyle(e,'::after').animationName]),['width','extract-shine']);
      const gpuFailure=inventory('failed',4,{issues:[{lamp_name:'显卡组件',message:'显卡运行检查失败'}],
        required_ready:true,can_accept_current_state:true});
      save('models-status',gpuFailure);await el('#acceptPrepareState').waitFor();
      assert.match(await t('#envBanner'),/显卡运行检查失败/);
      assert.ok(await el('#envBannerLogs').isVisible());
      save('accept',inventory('accepted',4,{using_cpu:true,can_accept_current_state:false}));
      await click('#acceptPrepareState');await wait(()=>el('#envStatecuda .env-dot.warn').isVisible());
      assert.equal(await el('#envBanner').isVisible(),false);
      assert.deepEqual(posts.map(p=>p.url),['/api/prepare','/api/prepare/stop','/api/repair','/api/prepare/accept']);
    }

    if(scenario==='location'){
      await ready();await click('#settingsBtn');await click('[data-acc="output"] .acc-head');
      assert.doesNotMatch(await t('#settingsDrawer'),/输出方式|模型与组件位置|任务文件位置/);
      assert.ok(await el('#subToggle').isVisible()&&await el('#stylePreview').isVisible());
      assert.equal(await el('#modelDots .model-dot-circle').count(),3);
      const before=await t('#savePathDisplay');
      const alignment=await el('.save-path-actions button').evaluateAll(bs=>bs.map(b=>{
        const s=getComputedStyle(b);return [b.getBoundingClientRect().top,s.fontSize,s.lineHeight,s.padding];
      }));
      assert.equal(alignment.length,2);assert.deepEqual(alignment[0],alignment[1]);
      await click('#savePathBtn');await wait(async()=>(await page.evaluate(()=>pickerCalls.length))===1);
      assert.equal(await t('#savePathDisplay'),before);assert.equal((await config()).savePath,'');
      const picked=path.join(home,'用户选择');
      await page.evaluate(p=>window.nextFolder=p,picked);await click('#savePathBtn');
      await wait(async()=>(await config()).savePath===path.join(picked,'听墨成品'));
      assert.ok((await t('#savePathDisplay')).endsWith('听墨成品'));
      assert.deepEqual(await page.evaluate(()=>pickerCalls),[{folder:true,modal:false},{folder:true,modal:false}]);
      await click('#savePathDefault');await wait(async()=>(await config()).savePath==='');
      await wait(async()=>await t('#savePathDisplay')===before);
    }

    if(scenario==='cards'){
      await ready();
      await page.evaluate(()=>{
        for(const [id,status] of [['one','done'],['two','done'],['failed','error'],['waiting','queued'],['live','running']]){
          addJobCard(id,'长文件名<原文>'.repeat(28)+'.mp4',{outputMode:'srt'});
          const done=status==='done',failed=status==='error';
          applyTaskState(id,{revision:1,status,phase:failed?'copy':'transcribe',output_mode:'srt',
            current_action:'正在听写 · 已完成 2 / 5 段 40%',display_message:failed?'目标盘空间不足。':'',
            actions:{recovery_actions:failed?['change_save_location','complete_delivery']:[]},
            result:{output_ready:done,can_show_output_folder:done||failed,output_in_products_folder:done,
              failure_kind:failed?'partial_delivery_failed':null,missing_outputs:failed?['srt']:[],
              delivery_status:done?'delivered':failed?'partial':'none',
              quality:{translation_summary:id==='two'?{name_mismatch:true}:null}}});
        }
      });
      for(const [width,height] of [[1100,620],[800,560]]){
        await page.setViewportSize({width,height});
        const cards=await el('.job-card').evaluateAll(nodes=>nodes.map(card=>{
          const rect=card.getBoundingClientRect(),name=card.querySelector('.job-card-name');
          return {id:card.id,w:rect.width,h:rect.height,y:rect.top,ellipsis:name.scrollWidth>name.clientWidth&&
            getComputedStyle(name).textOverflow==='ellipsis'};
        }).sort((a,b)=>a.y-b.y));
        assert.deepEqual(cards.map(c=>c.id),['card-live','card-waiting','card-one','card-two','card-failed']);
        assert.equal(new Set(cards.map(c=>c.w+':'+c.h)).size,1);
        assert.ok(cards.every(c=>c.ellipsis));
        for(const id of ['one','two']){
          const positions=await el('#card-'+id).evaluate(card=>{
            const rect=s=>card.querySelector(s).getBoundingClientRect();
            const close=rect('.job-card-stop'),reveal=rect('.job-card-result button');
            return close.left>rect('.job-card-name').left&&close.bottom<reveal.top&&
              reveal.left>rect('.job-card-step').left&&rect('.job-card-check').width>0;
          });
          assert.ok(positions);assert.equal(await t('#stop-'+id),'×');
        }
        assert.equal(await el('#err-failed button').count(),3);
        await noProgressNumber();
      }
      await click('#stop-two');await click('#stop-one');
      assert.equal(await el('.job-card-done').count(),0);
      assert.equal(await el('#card-live').count(),1);
      assert.equal(posts.length,0);
    }

    if(scenario==='keys'){
      await page.setViewportSize({width:800,height:560});
      await page.route('**/api/llm-models',r=>r.fulfill({json:{models:[{id:'main',name:'常用型号'}],
        other_models:[{id:'other',name:'<img>备用型号'}]}}));
      await page.route('**/api/llm-test',r=>r.fulfill({json:{ok:true}}));
      await ready();await click('#settingsBtn');await click('[data-acc="smart-translate"] .acc-head');
      await el('#apiPlatform').selectOption('custom');
      const help=el('#keyHelpBtn'),bubble=el('#keyGuide');
      assert.ok(!await bubble.isVisible());
      await help.hover();assert.ok(await bubble.isVisible());
      await help.click();await page.mouse.move(760,400);assert.ok(await bubble.isVisible());
      await page.keyboard.press('Escape');assert.ok(!await bubble.isVisible());
      await help.focus();await page.keyboard.press('Enter');assert.ok(await bubble.isVisible());
      await click('#apiKeyInput');assert.ok(!await bubble.isVisible());
      assert.equal(await el('#apiPlatform').inputValue(),'custom');
      await el('#apiEndpoint').fill('https://offline.invalid/v1');
      await el('#apiKeyInput').fill('fake-test-only');await el('#apiKeyInput').press('Tab');
      await el('#apiModel').waitFor();
      assert.equal(await el('#apiModel').inputValue(),'main');
      assert.equal(await el('#apiModel optgroup').getAttribute('label'),'其他模型…');
      assert.equal(await el('#apiModel optgroup option').textContent(),'<img>备用型号');
      assert.equal(await el('#apiModel img').count(),0);
      await el('#apiModel').selectOption('other');await click('#apiAddBtn');
      await wait(async()=>(await config()).apiKeys.some(k=>k.model==='other'));
      for(const selector of ['#apiPlatform','#apiKeyInput','#apiAddBtn','#apiKeyList li']){
        assert.ok(await el(selector).first().evaluate(e=>e.getBoundingClientRect().bottom<=innerHeight),selector);
      }
      await click('#apiKeyList li');await el('#apiModel').waitFor();
      assert.equal(await el('#apiModel').inputValue(),'other');
    }
"""

_BROWSER += r"""
    if(['txt','foreign','chinese','waiting','recovery'].includes(scenario)){
      let job='live',ws,rev=0,action='rebuild',mode=scenario==='txt'?'txt':'srt',status='running',lost=false;
      const regular=['准备视频','识别语音',mode==='txt'?'整理文稿':'检查字幕',mode==='txt'?'无需翻译':'按需翻译',mode==='txt'?'保存文稿':'生成文件'];
      const state=(changes={})=>({job_id:job,run_id:'offline-run',revision:++rev,status,
        output_mode:mode,phase:'transcribe',stage_labels:regular,stage_index:1,current_action:'正在加载听写模型',
        display_message:'旧进度 88%',percent:88,actions:{},result:{},...changes});
      let snapshot=state();
      const body=()=>({state:snapshot,details:{config:{outputMode:mode,source_language:'ko'},video_filename:'原片<文字>.mp4'}});
      await page.routeWebSocket('**/ws/*',socket=>{ws=socket});
      const publish=async changes=>{
        snapshot=state(changes);ws.send(JSON.stringify({type:'state',state:snapshot}));
        await wait(async()=>(await t('#step-'+job))===(changes.current_action||'正在加载听写模型'));
      };
      await page.route(/\/api\/jobs\/[^/?]+(?:\?.*)?$/,async r=>{
        const id=new URL(r.request().url()).pathname.split('/').pop();
        if(id==='finished'||['waiting','recovery'].includes(scenario))return r.continue();
        job=id;snapshot.job_id=id;
        // 失联用缺少状态的应答模拟，两端都没有可用的任务消息。
        const response=body();
        if(snapshot.status==='done'&&r.request().headers()['x-video-subber-action']==='job-output-directory'){
          response.details.output_directory=path.join(home,'本轮成品');
        }
        return r.fulfill({json:lost?{}:response});
      });
      const resumed=[];page.on('response',r=>{if(r.url().endsWith('/resume'))resumed.push(r)});
      await page.route('**/api/llm-models',r=>r.fulfill({json:{models:[{id:'offline',name:'离线测试型号'}]}}));
      await page.route('**/api/llm-test',r=>r.fulfill({json:{ok:true}}));
      const saveKey=async()=>{
        await el('#apiPlatform').selectOption('deepseek');
        await el('#apiKeyInput').fill('stage-four-test-only');
        await el('#apiKeyInput').press('Tab');
        await wait(()=>el('#apiModel').isVisible());
        await click('#apiAddBtn');
        await wait(async()=>(await config()).apiKeys.some(k=>k.key==='stage-four-test-only'));
      };
      await ready();
      if(['txt','foreign','chinese'].includes(scenario)){
        await click('#dz');await el('#languageLine').waitFor();
        if(scenario==='foreign'){
          await click('#startBtn');await el('#infoModalOverlay.active').waitFor();assert.equal(await t('#infoModalTitle'),'填写翻译密钥');
          assert.equal(posts.filter(p=>p.url==='/api/jobs').length,0);
          await page.getByRole('button',{name:'取消',exact:true}).filter({visible:true}).first().click();
          await click('#autoBtn');
        }else if(scenario==='chinese')await selectLang('zh');
        await choose(mode);
        if(scenario!=='foreign')assert.equal(await el('#keyHint').isVisible(),false);
        await click('#startBtn');await wait(async()=>!!ws&&await el('.job-card-step').innerText()==='正在加载听写模型');
        const submitted=JSON.parse(payloads('/api/jobs')[0].config);
        assert.equal(submitted.outputMode,mode);
        assert.equal(submitted.source_language,{txt:'en',foreign:'auto',chinese:'zh'}[scenario]);
        assert.equal(submitted.apiKeys,undefined);
        assert.equal(posts.filter(p=>/llm-(test|gate|models)/.test(p.url)).length,0);
        await publish({current_action:'正在听写首段'});
        await publish({substage:'recognizing_speech',current_action:'正在听写 · 已完成 2 / 5 段',
          completed_segments:2,total_segments:5});
        assert.deepEqual(await el('.milestone span').allTextContents(),regular);
        assert.equal(await el('.milestone.active span').innerText(),'识别语音');
        const links=await el('.milestone:not(:last-child)').evaluateAll(ms=>ms.map(m=>{
          const s=getComputedStyle(m,'::after');return [s.height,s.borderStyle,s.backgroundColor];
        }));
        assert.equal(links.length,4);assert.ok(links.every(([h,b,c])=>h==='3px'&&!b.includes('dashed')&&c!=='rgba(0, 0, 0, 0)'));
        const language=scenario==='chinese'?'zh':'en';
        const labels=[...regular];labels[3]=scenario==='foreign'?'翻译字幕':'无需翻译';
        await publish({stage_labels:labels,stage_index:2,current_action:'正在核对每个词的时间',recognized_language:language});
        assert.equal(await el('.milestone.active span').innerText(),labels[2]);
        await noProgressNumber();
        assert.equal(await el('.job-card-connection').isVisible(),false);
        if(scenario==='foreign'){
          await el('.job-key-hint button').click();
          assert.ok(await el('#apiKeyInput').isVisible());
          for(const id of ['voice','output'])assert.ok(await el('[data-acc="'+id+'"]').evaluate(e=>e.inert));
          assert.ok(await el('#edgeHoverToggle').evaluate(e=>e.inert));
          await saveKey();assert.ok(payloads('/api/config').at(-1).apiKeys[0].key);
          await click('#settingsClose');assert.ok(!payloads('/resume').length);
          await publish({phase:'translate',stage_labels:labels,stage_index:3,current_action:'正在翻译字幕'});
          assert.equal(await el('.milestone.active span').innerText(),'翻译字幕');
        }
        if(scenario==='txt'){
          await page.clock.install();lost=true;ws.close();
          for(let i=0;i<6;i++){await page.clock.runFor(3000);await new Promise(r=>setTimeout(r,25))}
          await wait(()=>el('.job-card-connection').isVisible());
          lost=false;await page.clock.runFor(3200);await wait(async()=>!await el('.job-card-connection').isVisible());
          assert.equal(await el('.milestone.active span').innerText(),'整理文稿');
        }
        snapshot=state({status:'done',stage_index:4,stage_labels:labels,percent:scenario==='txt'?null:100,
          result:{output_ready:true,delivery_status:'delivered',can_show_output_folder:true}});
        if(scenario==='txt')await page.clock.runFor(3500);
        else ws.send(JSON.stringify({type:'state',state:snapshot}));
        await wait(()=>el('#card-'+job+'.job-card-done').isVisible());
        await el('#dz').waitFor();await el('#urlInput').waitFor();
        assert.equal(await t('#stop-'+job),'×');
        assert.equal(await el('#videoBox').isVisible(),false);
        await wait(async()=>await el('#result-'+job+' button').getAttribute('title')===path.join(home,'本轮成品'));
        assert.equal(await t('#result-'+job),'在文件夹中显示');
        await noProgressNumber();
        // 重开已交付的任务。目录必须来自当前轮磁盘记录，经过本机请求头。
        await page.evaluate(()=>localStorage.setItem('activeJobs','["finished"]'));
        await page.route('**/api/active-jobs',r=>r.fulfill({json:{jobs:[]}}));
        await ready();await el('#card-finished').waitFor();
        await wait(async()=>!!(await el('#result-finished button').getAttribute('title')));
        const response=await context.request.get(endpoint('jobs/finished'),{headers:{'x-video-subber-action':'job-output-directory','x-tingmo-desktop':'stage-four-offline'}});
        const data=await response.json();assert.ok(data.state.result.output_ready);
        assert.ok(fs.statSync(data.details.output_directory).isDirectory());
        assert.equal(await el('#result-finished button').getAttribute('title'),data.details.output_directory);
        assert.ok(!(await t('#result-finished')).includes(data.details.output_directory));
        assert.ok(lookups.some(url=>url.endsWith('/finished')));
        assert.equal((await (await context.request.get(endpoint('jobs/finished'))).json()).details.output_directory,undefined);
        await click('#stop-finished');assert.equal(await el('#card-finished').count(),0);
        await noProgressNumber();
      }else{
        // 只恢复本例待测的卡片，前一例仍在模拟运行的任务不参与下例。
        await page.route('**/api/active-jobs',r=>r.fulfill({json:{jobs:[]}}));
        const restore=async(id)=>{
          job=id;ws=null;
          await page.evaluate(id=>localStorage.setItem('activeJobs',JSON.stringify([id])),id);await ready();
          await el('#err-'+id).waitFor();
          assert.equal(await el('#err-'+id).getByRole('button',{name:'打开日志文件'}).count(),1);
          await noProgressNumber();
        };
        const confirmedResume=async action=>{
          await wait(()=>resumed.some(r=>r.url()===endpoint('jobs/'+action+'/resume')));
          const reply=resumed.find(r=>r.url()===endpoint('jobs/'+action+'/resume'));
          const result=await reply.json();assert.ok(reply.ok()&&result.ok,JSON.stringify(result));
        };
        if(scenario==='waiting'){
          for(const next of ['fill_key','export_original']){
            await restore(next);
            if(next==='fill_key'){
              await page.getByRole('button',{name:'去填密钥继续'}).click();await saveKey();
            }else await page.getByRole('button',{name:'改导出原语言文稿'}).click();
            await wait(()=>payloads('/resume').some(p=>p.action===next));
            assert.deepEqual(payloads('/resume').at(-1),{action:next});await confirmedResume(next);
          }
        }else{
          for(const [key,label] of Object.entries({change_save_location:'换位置继续保存',rebuild:'继续整理文稿',
            repair_record:'补写任务记录',complete_delivery:'补齐字幕文件',retranscribe:'重新听写'})){
            await restore(key);
            const before=payloads('/resume').length,button=el('#err-'+key).getByRole('button',{name:label,exact:true});
            const expected={action:key};
            if(key==='change_save_location'){
              await button.click();assert.equal(payloads('/resume').length,before);
              await page.evaluate(p=>window.nextFolder=p,path.join(home,'用户选择'));
              expected.savePath=path.join(home,'用户选择','听墨成品');
            }
            if(key==='complete_delivery')assert.match(await t('#card-'+key),/只保存了部分成品.*[\s\S]*尚缺字幕文件/);
            await button.click();
            if(key==='retranscribe'){
              assert.equal(payloads('/resume').length,before);
              await el('#infoModalActions').getByRole('button',{name:'取消'}).click();
              assert.equal(payloads('/resume').length,before);
              await button.click();await page.getByRole('button',{name:'确认重新听写'}).click();
            }
            await wait(()=>payloads('/resume').length===before+1);
            assert.deepEqual(payloads('/resume').at(-1),expected);await confirmedResume(key);
          }
          for(const [key,hint] of [['locate_source','重新选择原片'],['inspect_files','核对已保存的文件']]){
            await restore(key);assert.ok((await t('#err-'+key)).includes(hint));
            assert.equal(await el('#err-'+key+' button').count(),1);
          }
          assert.equal((await config()).source_language,'en');
          assert.equal((await config()).outputMode,'burn');
        }
      }
    }
    assert.deepEqual(unexpected,[]);assert.deepEqual(errors,[]);
    console.log(scenario+' Chromium '+browser.version()+'；控制台错误 0，未捕获异常 0');
  }catch(error){if(inspectedPage)console.error((await inspectedPage.locator('body').innerText()).slice(-1300));throw error}
  finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


@pytest.mark.parametrize("scenario", ["home", "prepare", "location", "cards", "keys",
                                      "txt", "foreign", "chinese", "waiting", "recovery"])
def test_chromium(browser_backend, scenario):
    home, port = browser_backend
    chrome = os.environ.get("CHROMIUM_EXECUTABLE") or shutil.which("chromium")
    if not chrome and sys.platform == "darwin":
        installed = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        chrome = str(installed) if installed.is_file() else None
    env = os.environ.copy()
    local_tools = Path.home() / ".agents/skills/gstack/node_modules"
    if local_tools.is_dir():
        env["NODE_PATH"] = os.pathsep.join(filter(None, [env.get("NODE_PATH"), str(local_tools)]))
    env["TINGMO_UI_FIXTURE"] = json.dumps(dict(home=str(home), port=port, scenario=scenario, chrome=chrome))
    result = subprocess.run(["node", "-"], input=_BROWSER, cwd=V3, env=env,
                            capture_output=True, text=True, timeout=65)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout.strip())
