"""Use the desktop page's actual lifecycle code with isolated, simulated replies."""

import json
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
    """只执行维护页自身的脚本。用内存数据模拟界面、桌面调用和本地存储。"""
    page = (Path(__file__).resolve().parents[1] / "frontend/desktop-maintenance.html").read_text(encoding="utf-8")
    markup, source = page.split("<script>", 1)
    script = r"""
const assert=require('node:assert/strict');
const elements={}, calls=[];
function element(tag){
  const attrs={}, classes=new Set();
  let value='';
  return {tagName:tag.toUpperCase(),children:[],checked:false,disabled:false,hidden:false,scrollTop:0,
    get textContent(){return value+this.children.map(item=>item.textContent).join('')},
    set textContent(text){value=String(text);this.children=[]},
    set innerHTML(_){throw Error('文件名和路径只能按文本显示')},
    setAttribute(k,v){attrs[k]=String(v)},getAttribute(k){return attrs[k]},
    classList:{toggle(k,on){if(on)classes.add(k);else classes.delete(k)}},
    append(...children){this.children.push(...children)},
    replaceChildren(...children){this.textContent='';this.append(...children)},
    showModal(){this.open=true}, close(){this.open=false}, scrollIntoView(){}, focus(){}};
}
for(const [,tag,attrs,id] of MARKUP.matchAll(/<(\w+)([^>]*\bid="([^"]+)"[^>]*)>/g)){
  const el=elements[id]=element(tag);
  el.disabled=/\bdisabled\b/.test(attrs);
  el.hidden=/\bhidden\b/.test(attrs);
}
const document={getElementById:id=>elements[id],createElement:element};
const root='D:\\听墨\\Data\\', draft=root+'jobs\\0123456789\\访谈文稿.txt';
const product=root+'成品\\听写稿.txt', config=root+'settings\\config.json';
const item=(key,kind,path,size,risks=[])=>({id:key.repeat(64),kind,path,size,risks});
const job=item('a','jobs',root+'jobs\\0123456789',1024,[{path:draft,peer:null}]);
const output=item('b','output',product,2048,[{path:product,peer:null}]);
const settings=item('c','settings',config,40), keys=item('d','keys',config,20);
const inventory={available:true,cleanup_targets:[job,output,settings,keys],
  unresolved:[{path:root+'成品\\个人文件.txt',reason:'归属不明'}],feedback_email:null};
const storage=new Map([
  ['activeJobs','["0123456789","aaaaabbbbb"]'],['partialJobIgnores','{"0123456789":{},"aaaaabbbbb":{}}'],
  ['partialPrompt:0123456789','0'],['partialPrompt:aaaaabbbbb','2'],['partialPrompt:unrelated','3'],
  ['video-subber-config','{"model":"large-v2","apiKeys":["offline"]}'],
  ['resumeSavePathChoice','D:\\用户成品'],['tingmo-cuda-ignored-version','3.10'],['foreign','keep']
]);
const before=new Map(storage);
const localStorage={get length(){return storage.size},key:i=>[...storage.keys()][i],
  getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,String(v)),removeItem:k=>storage.delete(k)};
let cleanup={changed:false,notices:[]}, finishFailure=false;
const window={__TAURI_INTERNALS__:{invoke:async(command,args)=>{
  calls.push([command,args]);
  if(command==='maintenance_inventory')return inventory;
  if(command==='maintenance_cleanup')return cleanup;
  if(command==='maintenance_finish'&&finishFailure)throw '尚未退出';
}}};
const commands=()=>calls.map(([name])=>name);
function check(input,checked=true){input.checked=checked;input.onchange()}
function inputs(parent){return parent.children.flatMap(el=>el.tagName==='INPUT'?[el]:inputs(el))}
function click(id){
  const button=elements[id];
  assert.ok(button&&!button.disabled&&!button.hidden,'按钮不可点击 '+id);
  return button.onclick();
}
""".replace("MARKUP", json.dumps(markup)) + source.split("</script>", 1)[0] + """
setImmediate(async()=>{try{
""" + scenario + """
console.log("ok");
}catch(error){console.error(error);process.exitCode=1}});
"""
    result = subprocess.run(["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


def test_maintenance_only_removes_program_when_inventory_cannot_be_verified():
    run_maintenance_panel(r"""
    inventory.available=false;inventory.cleanup_targets=[];
    await loadInventory();
    assert.ok($('custom').disabled&&$('full').disabled);
    assert.match($('inventoryStatus').textContent,/保留/);
    assert.equal($('feedback').hidden,true);
    await click('update');await click('cancel');await click('program');
    assert.deepEqual(commands(),['maintenance_inventory','maintenance_inventory',
      'maintenance_update','maintenance_cancel','maintenance_program']);
    assert.deepEqual(storage,before);
""")


def test_maintenance_full_warns_before_the_single_click_and_keeps_foreign_storage():
    run_maintenance_panel(r"""
    assert.equal($('customPanel').hidden,true);
    assert.match($('inventoryStatus').textContent,/永久删除 1 份未保存.*\n.*访谈文稿.*无法恢复/);
    assert.deepEqual(commands(),['maintenance_inventory']);
    await click('full');
    assert.deepEqual(calls[1],['maintenance_cleanup',{mode:'full',selected:[],consent:[]}]);
    assert.deepEqual(commands(),['maintenance_inventory','maintenance_cleanup','maintenance_finish']);
    assert.deepEqual(storage,new Map([['partialPrompt:unrelated','3'],['foreign','keep']]));
""")


def test_custom_select_all_protects_last_copies_without_separate_consent():
    run_maintenance_panel(r"""
    click('custom');
    assert.equal($('choices').hidden,true);
    assert.equal($('customPanel').hidden,false);
    assert.equal($('size').textContent,'0 B');
    click('selectAll');
    assert.equal($('size').textContent,'60 B');
    assert.equal(inputs($('risks')).length,2);
    assert.ok(inputs($('risks')).every(input=>!input.checked));
    assert.ok($('risks').textContent.includes(draft)&&$('risks').textContent.includes(product));
    click('details');
    assert.equal($('dialog').open,true);
    assert.match($('detailList').textContent,/将移除.*2 项.*保留.*2 项.*个人文件.*归属不明/);
    click('closeDetails');
    assert.deepEqual(commands(),['maintenance_inventory']);
    await click('run');
    assert.deepEqual(calls[1],['maintenance_cleanup',{mode:'custom',
      selected:inventory.cleanup_targets.map(item=>item.id),consent:[]}]);
    assert.equal(commands().at(-1),'maintenance_finish');
    assert.equal(storage.get('activeJobs'),before.get('activeJobs'));
    assert.equal(storage.get('partialPrompt:0123456789'),'0');
    assert.ok(!storage.has('video-subber-config')&&storage.has('foreign'));
""")


def test_custom_last_copy_consent_changes_only_the_selected_jobs_interface_data():
    run_maintenance_panel(r"""
    click('custom');
    const group=$('groups').children[0];
    const expand=group.children[0].children[1];
    assert.equal(group.children[1].hidden,true);
    expand.onclick();
    assert.equal(group.children[1].hidden,false);
    check(inputs(group)[0]);
    assert.equal($('size').textContent,'0 B');
    check(inputs($('risks'))[0]);
    assert.equal($('size').textContent,'1 KB');
    click('back');click('custom');
    assert.equal(inputs($('risks')).length,0);
    check(inputs($('groups'))[0]);
    assert.equal(inputs($('risks'))[0].checked,false);
    check(inputs($('risks'))[0]);
    await click('run');
    assert.deepEqual(calls[1],['maintenance_cleanup',{mode:'custom',selected:[job.id],consent:[job.id]}]);
    assert.deepEqual(JSON.parse(storage.get('activeJobs')),['aaaaabbbbb']);
    assert.deepEqual(JSON.parse(storage.get('partialJobIgnores')),{aaaaabbbbb:{}});
    assert.equal(storage.has('partialPrompt:0123456789'),false);
    assert.equal(storage.get('partialPrompt:aaaaabbbbb'),'2');
    assert.equal(storage.get('video-subber-config'),before.get('video-subber-config'));
""")


def test_custom_cleanup_rechecks_last_copy_when_its_other_copy_is_selected():
    run_maintenance_panel(r"""
    inventory.cleanup_targets=[job,output];
    job.risks=[];output.risks[0].peer=job.id;
    await loadInventory();click('custom');
    const [jobGroup,outputGroup]=$('groups').children;
    check(inputs(outputGroup)[0]);
    assert.equal($('size').textContent,'2 KB');
    assert.equal(inputs($('risks')).length,0);
    check(inputs(jobGroup)[0]);
    assert.equal($('size').textContent,'1 KB');
    assert.equal(inputs($('risks')).length,1);
    check(inputs($('risks'))[0]);
    assert.equal($('size').textContent,'3 KB');
    check(inputs(jobGroup)[0],false);
    check(inputs(jobGroup)[0]);
    assert.equal(inputs($('risks'))[0].checked,false);
    assert.equal($('size').textContent,'1 KB');
    await click('run');
    assert.deepEqual(calls[2],['maintenance_cleanup',{mode:'custom',selected:[output.id,job.id],consent:[]}]);
""")


def test_maintenance_can_remove_only_keys_without_outputs_or_other_preferences():
    run_maintenance_panel(r"""
    inventory.cleanup_targets=[settings,keys];
    await loadInventory();click('custom');
    const section=$('groups').children[0];
    section.children[0].children[1].onclick();
    check(inputs(section).find(el=>el.getAttribute('aria-label').includes('API Key')));
    assert.equal($('size').textContent,'20 B');
    assert.equal(inputs(section)[0].indeterminate,true);
    await click('run');
    assert.deepEqual(calls[2],['maintenance_cleanup',{mode:'custom',selected:[keys.id],consent:[]}]);
    assert.deepEqual(JSON.parse(storage.get('video-subber-config')),{model:'large-v2'});
    assert.equal(storage.get('resumeSavePathChoice'),before.get('resumeSavePathChoice'));
""")


def test_maintenance_changes_or_cleanup_errors_block_exit_and_allow_a_new_review():
    run_maintenance_panel(r"""
    for(const changed of [true,false]){
      cleanup={changed,notices:[{path:product,reason:'已修改，保留原位'}]};
      await click('full');
      assert.ok($('full').disabled&&$('custom').disabled);
      assert.equal($('error').hidden,false);
      assert.ok($('error').textContent.includes(product));
      assert.match($('error').textContent,/已修改，保留原位/);
      assert.equal(commands().includes('maintenance_finish'),false);
      assert.deepEqual(storage,before);
      await click('retry');
    }
    assert.equal(commands().filter(c=>c==='maintenance_cleanup').length,2);
""")


def test_maintenance_finish_retry_does_not_repeat_cleanup():
    run_maintenance_panel(r"""
    finishFailure=true;
    await click('full');
    assert.equal($('choices').hidden,true);
    assert.equal($('finish').hidden,false);
    finishFailure=false;
    await click('finish');
    assert.deepEqual(commands(),['maintenance_inventory','maintenance_cleanup',
      'maintenance_finish','maintenance_finish']);
""")


def test_output_display_uses_the_directory_reported_by_the_backend():
    source = HTML.split("// ============ Save Path ============", 1)[1].split(
        "// ============ Subtitle ============", 1
    )[0]
    script = r"""
const assert=require('node:assert/strict');
const controls={},modelDownloads={required_bytes:3200000000,prepare:{model_dir:'D:/实际模型目录'}};
const $=id=>controls[id]??={textContent:'',addEventListener(){},classList:{toggle(){}}};
const display=$('savePathDisplay');
const State={settings:{savePath:''}};
const localStorage={getItem:()=>null};
const requests=[];
const fetchWithTimeout=path=>{assert.equal(path,'/api/data-directory');return new Promise(resolve=>requests.push(resolve))};
""" + source + r"""
(async()=>{
  updateSavePathDisplay();
  assert.equal(display.textContent,'默认成品文件夹');
  const old=loadActualOutputDirectory(), current=loadActualOutputDirectory();
  requests[1]({ok:true,json:async()=>({fixed_root:true,root:'D:\\听墨\\Data',
    models:'D:\\听墨\\Data\\models',output:'D:\\选择的文件夹\\听墨成品'})});
  await current;
  requests[0]({ok:true,json:async()=>({fixed_root:false,root:'C:\\TingMo-data',output:'C:\\TingMo-data\\成品'})});
  await old;
  assert.equal(display.textContent,'D:\\选择的文件夹\\听墨成品');
  assert.equal($('prepareSavePath').textContent,'需要约 3.2 GB 空间');
  assert.equal($('prepareDataLocation').hidden,true);
  assert.equal($('prepareDataLocation').onclick,null);
})().catch(e=>{console.error(e);process.exitCode=1});
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
