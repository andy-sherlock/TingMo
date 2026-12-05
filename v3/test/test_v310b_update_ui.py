"""Use the desktop page's actual lifecycle code with isolated, simulated replies."""

from pathlib import Path
import subprocess


HTML = (Path(__file__).resolve().parents[1] / "frontend/index.html").read_text(encoding="utf-8")


def run_lifecycle(scenario):
    assert "// ============ Desktop Lifecycle ============" in HTML
    source = HTML.split("// ============ Desktop Lifecycle ============", 1)[1].split(
        "// ============ End Desktop Lifecycle ============", 1
    )[0]
    harness = """
const assert=require('node:assert/strict');
const nodes={}, calls=[], replies=[], timers=[];
const $=id=>nodes[id]??={open:false,hidden:true,disabled:false,dataset:{},showModal(){this.open=true},close(){this.open=false}};
let desktopWrites=0, desktopClosing=false;
let nativeStatus={phase:'ready'}, allowFinish=true, startupPhase='starting', intent=0;
const toasts=[];
const showToast=text=>toasts.push(text);
const desktopInvoke=async (command,args)=>{
  calls.push([command,args]);
  if(command==='desktop_update_status')return nativeStatus;
  if(command==='desktop_take_intent'){const taken=intent;intent=0;return taken;}
  if(command==='desktop_read_busy')return replies.shift()?.busy??null;
  if(command==='desktop_finish'){
    if(allowFinish instanceof Error)throw allowFinish;
    return allowFinish;
  }
};
const setTimeout=callback=>{timers.push(callback);return timers.length;};
const clearTimeout=()=>{};
"""
    result = subprocess.run(
        ["node", "-e", harness + source + "\n(async()=>{" + scenario + "})().catch(e=>{console.error(e);process.exitCode=1})"],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_update_banner_only_offers_install_when_download_is_verified():
    run_lifecycle("""
      for(const phase of ['checking','downloading','none','disabled','failed']){
        renderDesktopUpdate({phase});
        assert.equal($('desktopUpdateBanner').hidden,true);
      }
      renderDesktopUpdate({phase:'ready'});
      assert.equal($('desktopUpdateBanner').hidden,false);
    """)


def test_close_uses_busy_and_requires_consent_when_status_is_unknown():
    run_lifecycle("""
      replies.push({jobs:[]});
      await requestDesktopFinish('exit');
      assert.equal($('desktopLifecycle').open,true);
      assert.equal($('desktopWaitUpdate').hidden,true);
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      cancelDesktopFinish();
      replies.push({busy:false,jobs:[{state:{status:'interrupted'}}]});
      await requestDesktopFinish('exit');
      assert.deepEqual(calls.at(-1),['desktop_finish',{update:false,force:false}]);
    """)


def test_wait_cancels_without_shutting_down_or_touching_tasks():
    run_lifecycle("""
      replies.push({busy:true},{busy:true});
      await requestDesktopFinish('update');
      await waitForDesktopUpdate();
      assert.equal($('desktopLifecycle').open,false);
      cancelDesktopWait();
      await timers.at(-1)();
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      assert.equal(desktopClosing,false);
    """)


def test_wait_checks_again_after_save_and_native_recheck_can_hold_it():
    run_lifecycle("""
      replies.push({busy:true},{busy:true},null,{busy:false},{busy:false});
      await requestDesktopFinish('update');
      await waitForDesktopUpdate();
      await timers.at(-1)();
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      allowFinish=false;
      await timers.at(-1)();
      assert.deepEqual(calls.at(-1),['desktop_finish',{update:true,force:false}]);
      allowFinish=true;
      await timers.at(-1)();
      assert.equal(calls.filter(c=>c[0]==='desktop_finish').length,2);
    """)


def test_immediate_update_is_explicit_and_failure_recovers_the_page():
    run_lifecycle("""
      replies.push({busy:true});
      await requestDesktopFinish('update');
      assert.equal($('desktopWaitUpdate').hidden,false);
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      await finishDesktop(true);
      assert.deepEqual(calls.at(-1),['desktop_finish',{update:true,force:true}]);
    """)


def test_install_error_can_be_retried_and_blocks_no_new_work():
    run_lifecycle("""
      replies.push({busy:false});
      await requestDesktopFinish('update');
      allowFinish=Error('坏包');
      await finishDesktop(false);
      assert.equal(desktopClosing,false);
      assert.equal($('desktopUpdateBanner').hidden,true);
      assert.equal($('desktopFinishRetry').hidden,false);
      assert.equal($('desktopLifecycle').open,true);
    """)


def test_install_success_waits_for_the_normal_desktop_ready_state():
    run_lifecycle("""
      intent=4;
      await drainDesktopIntent();
      assert.equal($('desktopLifecycle').open,false);
      assert.deepEqual(toasts,[]);
      startupPhase='failed';
      showDesktopUpdateReady();
      assert.deepEqual(toasts,[]);
      startupPhase='ready';
      showDesktopUpdateReady();
      showDesktopUpdateReady();
      assert.equal(toasts.length,1);
      assert.match(toasts[0],/已更新/);
    """)


def test_maintenance_lists_paths_only_after_opt_in_and_requires_confirmation():
    page = (Path(__file__).resolve().parents[1] / "frontend/desktop-maintenance.html").read_text(encoding="utf-8")
    source = page.split("<script>", 1)[1].split("</script>", 1)[0]
    script = r"""
const assert=require('node:assert/strict');
const elements={}, calls=[];
const node=()=>({tagName:'SPAN',children:[],hidden:true,checked:false,textContent:'',addEventListener(){},
    focus(){},replaceChildren(){this.children=[]},append(el){this.children.push(el)}});
const document={getElementById:id=>elements[id]??=node(),createElement:node};
const localStorage={clear:()=>calls.push(['clear-isolated-page-state'])};
const plan={available:true,output_dirs:['D:\\用户目录\\听墨成品'],feedback_email:null};
const window={__TAURI_INTERNALS__:{invoke:async(command,args)=>{
  calls.push([command,args]);
  if(command==='maintenance_inventory')return plan;
  if(command==='maintenance_cleanup')return {available:true,notices:[{path:'D:\\任务\\唯一成品',reason:'已保留'}]};
}}};
""" + source + r"""
setImmediate(async()=>{
  try{
    assert.equal($('outputDetails').hidden,true);
    assert.equal($('outputPaths').children.length,0);
    assert.equal($('feedback').tagName,'SPAN');
    $('update').onclick();
    $('cancel').onclick();
    assert.deepEqual(calls.map(call=>call[0]),['maintenance_inventory','maintenance_update','maintenance_cancel']);
    $('deleteOutputs').checked=true;
    $('deleteOutputs').onchange();
    assert.equal($('outputDetails').hidden,false);
    assert.equal($('outputPaths').children[0].textContent,plan.output_dirs[0]);
    $('uninstall').onclick();
    assert.equal($('confirm').hidden,false);
    assert.equal(calls.length,3);
    await $('confirmUninstall').onclick();
    assert.deepEqual(calls[3],['maintenance_cleanup',{deleteOutputs:true}]);
    assert.equal($('report').hidden,false);
    assert.match($('reportPaths').children[0].textContent,/唯一成品.*已保留/);
    assert.equal(calls.some(call=>call[0]==='maintenance_finish'),false);
    $('done').onclick();
    assert.equal(calls.at(-1)[0],'maintenance_finish');
  }catch(e){console.error(e);process.exitCode=1}
});
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_output_display_uses_the_directory_reported_by_the_backend():
    source = HTML.split("// ============ Save Path ============", 1)[1].split(
        "// ============ Subtitle ============", 1
    )[0]
    script = r"""
const assert=require('node:assert/strict');
const display={textContent:'',addEventListener(){}};
const $=()=>display;
const State={settings:{savePath:''}};
const localStorage={getItem:()=>null};
const requests=[];
const fetchWithTimeout=path=>{assert.equal(path,'/api/data-directory');return new Promise(resolve=>requests.push(resolve))};
""" + source + r"""
(async()=>{
  updateSavePathDisplay();
  assert.equal(display.textContent,'成品（数据目录内）');
  const old=loadActualOutputDirectory(), current=loadActualOutputDirectory();
  requests[1]({ok:true,json:async()=>({output:'D:\\选择的文件夹\\听墨成品'})});
  await current;
  requests[0]({ok:true,json:async()=>({output:'C:\\TingMo-data\\成品'})});
  await old;
  assert.equal(display.textContent,'D:\\选择的文件夹\\听墨成品');
})().catch(e=>{console.error(e);process.exitCode=1});
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
