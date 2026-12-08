"""Use the desktop page's actual lifecycle code with isolated, simulated replies."""

from pathlib import Path
import re
import subprocess

from test.test_d1b_frontend import _function_source


HTML = (Path(__file__).resolve().parents[1] / "frontend/index.html").read_text(encoding="utf-8")


def run_lifecycle(scenario, page_source=""):
    assert "// ============ Desktop Lifecycle ============" in HTML
    source = HTML.split("// ============ Desktop Lifecycle ============", 1)[1].split(
        "// ============ End Desktop Lifecycle ============", 1
    )[0]
    harness = """
const assert=require('node:assert/strict');
const nodes={}, calls=[], replies=[], timers=[];
let dialogOpens=0;
const window={addEventListener(){}};
const $=id=>nodes[id]??={open:false,hidden:true,disabled:false,addEventListener(){},showModal(){dialogOpens++;this.open=true},close(){this.open=false}};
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
    if(typeof allowFinish==='string')throw allowFinish;
    return allowFinish;
  }
};
const setTimeout=callback=>{timers.push(callback);return timers.length;};
const clearTimeout=()=>{};
"""
    script = "\n".join((
        harness, page_source, source, "(async()=>{", scenario,
        "})().catch(e=>{console.error(e);process.exitCode=1})",
    ))
    result = subprocess.run(
        ["node", "-e", script],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_update_pills_are_hidden_by_default_at_the_top_right():
    header = HTML.split('<div class="header-update-actions">', 1)
    assert len(header) == 2
    assert re.search(r'<button [^>]*id="desktopUpdateBtn"[^>]* hidden>更新</button>', header[1])
    assert re.search(r'<div [^>]*id="desktopUpdateWaiting"[^>]* hidden>', header[1])
    assert "任务完成后更新" in header[1]
    assert re.search(r'<button [^>]*id="desktopWaitCancel"[^>]*>✕</button>', header[1])
    assert ".update-pill[hidden]{display:none}" in HTML
    assert ".desktop-update-banner" not in HTML


def test_update_pill_only_offers_install_when_download_is_verified():
    run_lifecycle("""
      for(const phase of ['checking','downloading','none','disabled','failed']){
        renderDesktopUpdate({phase});
        assert.equal($('desktopUpdateBtn').hidden,true);
        assert.equal($('desktopUpdateWaiting').hidden,true);
      }
      renderDesktopUpdate({phase:'ready'});
      assert.equal($('desktopUpdateBtn').hidden,false);
      assert.equal($('desktopUpdateWaiting').hidden,true);
    """)


def test_clicking_the_window_close_button_while_work_is_running_opens_no_dialog():
    processing_page = """
const activeJobs={job:{lastState:{status:'running'}}};
const document={querySelector:()=>({classList:{contains:name=>name==='scene-processing'}})};
""" + "\n".join(
        _function_source(name) for name in ("currentScene", "findRunningJob")
    )
    run_lifecycle("""
      startupPhase='ready';
      assert.equal(currentScene(),'scene-processing');
      const busy=Boolean(findRunningJob());
      assert.equal(busy,true);
      replies.push({busy});

      const listeners={};
      window.addEventListener=(name,listener)=>{listeners[name]=listener};
      mountDesktopLifecycle();
      await new Promise(setImmediate);
      calls.length=0;
      // 模拟网页收到旧版桌面壳发来的关窗事件。
      intent=1;
      await listeners['tingmo-desktop-intent']();
      assert.equal(dialogOpens,0,'任务运行中点窗口关闭不应弹确认或后台关闭提示');
      assert.equal($('desktopLifecycle').open,false);
      const prompts=[$('desktopLifecycleTitle').textContent,$('desktopLifecycleText').textContent,...toasts];
      assert.doesNotMatch(prompts.join(' '),/还有任务在排队|正在关闭后台/);
      assert.deepEqual(calls,[['desktop_take_intent',undefined]]);
    """, page_source=processing_page)


def test_idle_update_runs_without_confirmation():
    run_lifecycle("""
      replies.push({busy:false});
      const updating=requestDesktopFinish();
      assert.equal($('desktopLifecycle').open,false);
      await updating;
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:false}]);
      assert.equal(dialogOpens,0);
    """)


def test_native_recheck_can_still_open_confirmation_when_work_has_started():
    run_lifecycle("""
      replies.push({busy:false});
      allowFinish=false;
      await requestDesktopFinish();
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:false}]);
      assert.equal($('desktopLifecycle').open,true);
      assert.equal(dialogOpens,1);
      assert.equal($('desktopWaitUpdate').hidden,false);
    """)


def test_a_stale_close_intent_does_not_change_an_open_update_confirmation():
    run_lifecycle("""
      mountDesktopLifecycle();
      replies.push({busy:true},{busy:true});
      await requestDesktopFinish();
      assert.equal($('desktopLifecycle').open,true);
      intent=1;
      await drainDesktopIntent();
      assert.equal($('desktopLifecycleTitle').textContent,'安装听墨更新');
      await $('desktopFinishNow').onclick();
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:true}]);
    """)


def test_a_stale_close_intent_does_not_submit_or_interrupt_a_waiting_update():
    run_lifecycle("""
      mountDesktopLifecycle();
      replies.push({busy:true},{busy:true});
      await requestDesktopFinish();
      await waitForDesktopUpdate();
      assert.equal($('desktopUpdateWaiting').hidden,false);

      let completePoll;
      replies.push({busy:new Promise(resolve=>{completePoll=resolve})});
      const pendingPoll=timers.at(-1)();

      intent=1;
      await drainDesktopIntent();
      assert.equal($('desktopLifecycle').open,false);
      assert.equal($('desktopUpdateWaiting').hidden,false);
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);

      completePoll(false);
      await pendingPoll;
      assert.equal($('desktopLifecycle').open,false);
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:false}]);
    """)


def test_wait_cancels_without_shutting_down_or_touching_tasks():
    run_lifecycle("""
      replies.push({busy:true},{busy:true});
      renderDesktopUpdate({phase:'ready'});
      await requestDesktopFinish();
      await waitForDesktopUpdate();
      assert.equal($('desktopLifecycle').open,false);
      assert.equal($('desktopUpdateBtn').hidden,true);
      assert.equal($('desktopUpdateWaiting').hidden,false);
      cancelDesktopWait();
      assert.equal($('desktopUpdateBtn').hidden,false);
      assert.equal($('desktopUpdateWaiting').hidden,true);
      await timers.at(-1)();
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      assert.equal(desktopClosing,false);
    """)


def test_wait_checks_again_after_save_and_native_recheck_can_hold_it():
    run_lifecycle("""
      replies.push({busy:true},{busy:true},null,{busy:false},{busy:false});
      await requestDesktopFinish();
      await waitForDesktopUpdate();
      await timers.at(-1)();
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      allowFinish=false;
      await timers.at(-1)();
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:false}]);
      assert.equal($('desktopUpdateWaiting').hidden,false);
      allowFinish=true;
      await timers.at(-1)();
      assert.equal(calls.filter(c=>c[0]==='desktop_finish').length,2);
      assert.equal(dialogOpens,1);
    """)


def test_waiting_update_cannot_be_cancelled_after_submission_and_resumes_if_held():
    run_lifecycle("""
      replies.push({busy:true},{busy:true},{busy:false});
      renderDesktopUpdate({phase:'ready'});
      await requestDesktopFinish();
      await waitForDesktopUpdate();
      assert.equal($('desktopUpdateWaiting').hidden,false);

      let completeFinish;
      allowFinish=new Promise(resolve=>{completeFinish=resolve});
      const updating=timers.at(-1)();
      await new Promise(setImmediate);
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:false}]);
      assert.equal($('desktopUpdateWaiting').hidden,true);
      cancelDesktopWait();
      assert.equal(desktopWaitActive,true);

      completeFinish(false);
      await updating;
      assert.equal(desktopClosing,false);
      assert.equal($('desktopUpdateWaiting').hidden,false);
      assert.equal($('desktopLifecycle').open,false);
      assert.equal(dialogOpens,1);
    """)


def test_busy_update_offers_wait_finish_or_cancel():
    run_lifecycle("""
      replies.push({busy:true});
      const checking=requestDesktopFinish();
      assert.equal($('desktopLifecycle').open,false);
      await checking;
      assert.equal($('desktopLifecycle').open,true);
      assert.match($('desktopLifecycleText').textContent,/还有任务/);
      assert.equal($('desktopWaitUpdate').hidden,false);
      assert.equal($('desktopFinishNow').hidden,false);
      assert.equal($('desktopFinishNow').textContent,'立即更新');
      assert.equal($('desktopFinishCancel').textContent,'取消');
      assert.equal($('desktopFinishRetry').hidden,true);
      assert.equal(calls.some(c=>c[0]==='desktop_finish'),false);
      const updating=finishDesktop(true);
      assert.equal($('desktopLifecycleText').textContent,'正在复核安装包并关闭后台…');
      assert.equal($('desktopFinishCancel').disabled,true);
      await updating;
      assert.deepEqual(calls.at(-1),['desktop_finish',{force:true}]);
    """)


def test_install_error_can_be_retried_and_blocks_no_new_work():
    run_lifecycle("""
      replies.push({busy:false});
      allowFinish='安装包校验失败';
      await requestDesktopFinish();
      assert.equal(desktopClosing,false);
      assert.equal($('desktopUpdateBtn').hidden,true);
      assert.equal($('desktopFinishRetry').hidden,false);
      assert.equal($('desktopLifecycle').open,true);
      assert.equal($('desktopLifecycleText').textContent,'安装包校验失败');
      assert.equal($('desktopUpdateWaiting').hidden,true);
      assert.equal($('desktopFinishCancel').textContent,'关闭');
      assert.equal($('desktopFinishCancel').disabled,false);
      assert.equal(dialogOpens,1);

      allowFinish=true;
      replies.push({busy:false});
      await openDesktopUpdate();
      assert.deepEqual(calls.slice(-3),[
        ['desktop_update_status',{retry:true}],
        ['desktop_read_busy',undefined],
        ['desktop_finish',{force:false}],
      ]);
    """)


def test_closing_update_error_during_retry_cancels_the_pending_request():
    run_lifecycle("""
      replies.push({busy:false});
      allowFinish='安装包校验失败';
      await requestDesktopFinish();
      assert.equal($('desktopLifecycle').open,true);

      let completeBusy;
      replies.push({busy:new Promise(resolve=>{completeBusy=resolve})});
      allowFinish=true;
      const retrying=openDesktopUpdate();
      await new Promise(setImmediate);
      assert.equal(calls.at(-1)[0],'desktop_read_busy');
      cancelDesktopFinish();
      completeBusy(false);
      await retrying;

      assert.equal($('desktopLifecycle').open,false);
      assert.equal(calls.filter(c=>c[0]==='desktop_finish').length,1);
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


def run_maintenance_panel(scenario):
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
""" + source + "\nsetImmediate(async()=>{\n" + scenario + "\n});\n"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_maintenance_lists_paths_only_after_opt_in_and_requires_confirmation():
    run_maintenance_panel(r"""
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
    assert.deepEqual(calls[3],['maintenance_cleanup',{deleteOutputs:true,deleteSettings:false}]);
    assert.equal($('report').hidden,false);
    assert.match($('reportPaths').children[0].textContent,/唯一成品.*已保留/);
    assert.equal(calls.some(call=>call[0]==='maintenance_finish'),false);
    $('done').onclick();
    assert.equal(calls.at(-1)[0],'maintenance_finish');
""")


def test_maintenance_can_delete_personal_settings_even_without_outputs():
    run_maintenance_panel(r"""
    plan.output_dirs=[];
    await loadInventory();
    assert.equal($('deleteOutputs').disabled,true);
    assert.equal($('deleteSettings').disabled,false);
    assert.equal($('deleteSettings').checked,false);
    $('deleteSettings').checked=true;
    $('uninstall').onclick();
    assert.equal($('deleteSettings').disabled,true);
    assert.match($('confirmText').textContent,/个人设置.*删除/);
    await $('confirmUninstall').onclick();
    assert.deepEqual(calls.find(call=>call[0]==='maintenance_cleanup'),
        ['maintenance_cleanup',{deleteOutputs:false,deleteSettings:true}]);
""")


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
  assert.equal(display.textContent,'默认成品文件夹');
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
