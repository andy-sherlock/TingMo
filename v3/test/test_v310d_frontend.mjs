import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('../frontend/index.html', import.meta.url), 'utf8');

function page(functions, body, globals = {}) {
  const source = functions.map(name => {
    const match = html.match(new RegExp('^(?:async )?function ' + name + '\\(.*?^}', 'ms'));
    assert.ok(match, '找不到页面函数 ' + name);
    return match[0];
  }).join('\n');
  return vm.runInNewContext(source + '\n' + body, {assert, ...globals});
}

function element() {
  return {
    children: [], textContent: '', style: {},
    classList: {add() {}, remove() {}, toggle() {}},
    appendChild(child) { this.children.push(child); },
    addEventListener(_, handler) { this.onclick = handler; },
    querySelectorAll() { return this.children.filter(c => c.className === 'job-error-action'); },
    set innerHTML(markup) { this.markup = markup; this.children.length = 0; },
  };
}

test('任务卡的准备和修复按钮只认查询响应里的动作', () => {
  const error = element(), opened = [];
  page(['taskStateView', 'renderErrorActions'], `
    const state = {status:'error',display_message:'我们改写了这句报错',
                   actions:{error_actions:['prepare','repair']}};
    renderErrorActions(error,taskStateView(state));
    assert.deepEqual(Array.from(error.children,b=>b.textContent),['一键准备','一键修复']);
    error.children.forEach(b=>b.onclick());
    assert.deepEqual(Array.from(opened),['prepare','repair']);

    const ordinary = {...state,display_message:'用户的文件名是「一键准备，一键修复」',actions:{}};
    error.children.length = 0;
    renderErrorActions(error,taskStateView(ordinary));
    assert.equal(error.children.length,0);

    renderErrorActions(error,taskStateView({...state,display_message:'',
      actions:{error_actions:['unknown','prepare']}}));
    assert.deepEqual(Array.from(error.children,b=>b.textContent),['一键准备']);
  `, {error, opened, document: {createElement: element},
       openPrepareModal: () => opened.push('prepare'), openRepairModal: () => opened.push('repair')});
});

test('进度按步骤和真实输出方式显示，原提示怎么写都不影响', () => {
  page(['formatJobProgressText'], `
    const inconsistentText = '正在封装视频，字幕润色中';
    const stage = {phase:'transcribe',display_message:inconsistentText};
    assert.equal(formatJobProgressText({...stage,substage:'recognizing_speech'}),'正在识别语音');
    assert.equal(formatJobProgressText({...stage,substage:'checking_speech_timing'}),'正在校准人声时间');
    assert.equal(formatJobProgressText({...stage,substage:'checking_subtitles'}),'正在检查字幕文字');
    assert.equal(formatJobProgressText(stage),inconsistentText);
    const video = {phase:'burn',display_message:inconsistentText,percent:92};
    assert.match(formatJobProgressText({...video,output_mode:'burn'}),/生成带字幕的视频.*固定在画面上/);
    assert.match(formatJobProgressText({...video,output_mode:'mux'}),/生成带字幕的视频.*播放器里开关/);
    assert.match(formatJobProgressText({...video,substage:'video_ready',output_mode:'mux'}),/带字幕的视频已生成/);
    assert.equal(formatJobProgressText({...video,percent:100}),'处理完成');
  `);
});

test('5% 启动阶段显示统一的语音引擎文案', () => {
  page(['formatJobProgressText'], `
    assert.equal(formatJobProgressText({phase:'transcribe',substage:'preparing_recognition',
      percent:5,display_message:'旧版后台文案'}),'正在启动语音引擎，加载后马上开始…');
  `);
});

test('任务卡保持语音识别进度、处理器重跑、里程碑和久等提示', () => {
  const nodes = { 'step-job': element(), 'fill-job': element(), 'pct-job': element() };
  const dots = Array.from({length: 5}, () => {
    const states = new Set();
    return {states, classList: {
      remove: name => states.delete(name),
      toggle: (name, enabled) => enabled ? states.add(name) : states.delete(name),
    }};
  });
  nodes['ms-job'] = {querySelectorAll: () => dots};
  const activeJobs = {job: {filename: '视频.mp4'}};
  page(['formatJobProgressText', 'normalizeJobPercent', 'applyWorkflowProgress',
    'setJobProgress', 'updateMilestones', 'shouldApplyState', 'updateJobWait', 'applyTaskState'], `
    const wait={hidden:true,textContent:''};
    let now=1000, revision=0;
    Date.now=()=>now;
    activeJobs.job.updateWait=()=>updateJobWait(activeJobs.job,wait);
    const push=(percent,transcription_progress_revision,whisper_attempt=1,substage='recognizing_speech')=>
      applyTaskState('job',{revision:++revision,run_id:'same-run',status:'running',phase:'transcribe',
        percent,transcription_progress_revision,whisper_attempt,substage,display_message:'没有任何旧进度用词'});
    push(5,1);
    assert.equal($('pct-job').textContent,'5%');
    assert.equal($('step-job').textContent,'正在识别语音');
    assert.ok(dots[1].states.has('active'));
    now+=120000;
    activeJobs.job.updateWait();
    assert.match(wait.textContent,/已等待 2 分钟/);
    assert.equal(wait.hidden,false);
    push(5,2);
    assert.equal(wait.hidden,true);
    push(19,3);
    assert.equal($('pct-job').textContent,'19%');
    push(5,4,2);
    assert.equal($('pct-job').textContent,'5%');
    push(32,5,2,'completed');
    assert.equal($('pct-job').textContent,'32%');
    now+=120000;
    activeJobs.job.updateWait();
    push(33,5,2,'checking_speech_timing');
    assert.equal(wait.hidden,true);
    assert.equal($('step-job').textContent,'正在校准人声时间');
    assert.ok(dots[2].states.has('active'));
  `, {activeJobs, dots, $: id => nodes[id]});
});

test('安装版缺少视频组件时请重装，源码版安装命令放在详情', () => {
  const nodes = {envBanner: element(), envBannerTitle: element()};
  page(['renderEnvBanner'], `
    const _prepareFailure=null;
    const show=(bundled)=>renderEnvBanner({ffmpeg:{installed:false,bundled}},[{}],
      {},'',false,false,'');
    show(true);
    assert.match($('envBanner').markup,/视频处理组件缺失，请重新安装听墨/);
    assert.doesNotMatch($('envBanner').markup,/brew install|full build/);
    show(false);
    assert.match($('envBanner').markup,/<details[\\s\\S]*brew install ffmpeg-full[\\s\\S]*<\\/details>/);
  `, {$: id => nodes[id]});
});

test('成品一直在复制时，任务总进度 99% 不会触发久等提示', () => {
  page(['updateJobWait'], `
    let now=1000;
    Date.now=()=>now;
    const job={lastState:{status:'running',run_id:'copy-run',phase:'copy',percent:99,
      display_message:'正在保存成品到目标文件夹…',activity:'10%'}};
    const note={hidden:true,textContent:''};
    updateJobWait(job,note);
    for(const activity of ['20%','30%','40%']){
      now+=60000;
      job.lastState={...job.lastState,activity};
      updateJobWait(job,note);
      assert.equal(note.hidden,true);
    }
    now+=120000;
    updateJobWait(job,note);
    assert.equal(note.hidden,false);
    assert.match(note.textContent,/已等待 2 分钟/);
    job.lastState={...job.lastState,activity:'41%'};
    updateJobWait(job,note);
    assert.equal(note.hidden,true);
  `);
});

test('只有翻译过的句子算译好，原文句数、名称和排版都说清楚', () => {
  const quality = element();
  page(['hasNameWarning', 'aiUnusedText', 'renderTranslationSummary', 'partialReason', 'partialCopy'], `
    const warning = renderTranslationSummary('job',{
      translation_summary:{requested_tier:'api_context',api_success_count:8,api_total_count:10,
        kept_original_count:2,reference_missing:true,name_mismatch:true},export_layout_notice:true});
    assert.equal(warning,true);
    assert.match(quality.textContent,/译好了 8 句/);
    assert.match(quality.textContent,/2 句.*保留了原文/);
    assert.equal(quality.textContent.split('人名地名可能不一致，请检查字幕').length,2);
    assert.match(quality.textContent,/字幕已保存，换行和显示时长可能与此前不同/);
    assert.doesNotMatch(quality.textContent,/API|逐屏排版|全片参考/);
    const retry=partialCopy({segment_count:10,failed_count:2,retry_status:'completed'});
    assert.equal(retry.title,'还剩 2 句没翻译');
    assert.doesNotMatch(retry.body,/已解决/);
  `, {quality, $: () => quality});
});

test('三种中断操作显示对应按钮，保存和补翻仍走各自入口', () => {
  const error = element(), resumed = [];
  page(['renderInterruptedCard'], `
    for (const [action,label,exportOnly,recheck] of [
      ['download','继续下载',false,false],
      ['save','继续保存成品',true,false],
      ['retry','从上次保存的进度继续',false,true],
    ]) {
      renderInterruptedCard('job',action);
      const button=error.children.find(node=>node.onclick);
      assert.equal(button.textContent,label);
      button.onclick();
      assert.deepEqual(Array.from(resumed.at(-1)),[exportOnly,recheck]);
    }
  `, {error, resumed, $: id => id === 'err-job' ? error : null,
       document: {createElement: element},
       resumeInterruptedJob: (_, __, options) => resumed.push([options.exportOnly, options.recheck])});
});

test('任务恢复运行后，先前打开的删除确认走运行中取消', () => {
  const classes = new Set(['job-card-interrupted']);
  const card = {classList: {contains: name => classes.has(name)},
                querySelector: () => ({textContent: '视频.mp4'})};
  const activeJobs = {};
  const cancelled = [], discarded = [];
  let confirm;
  page(['cancelCard'], `
    cancelCard('job');
    classes.delete('job-card-interrupted');
    activeJobs.job = {filename:'视频.mp4',lastState:{status:'running'}};
    confirmDelete();
  `, {classes, activeJobs, cancelled, discarded,
       $: id => id === 'card-job' ? card : null,
       setInfoModal: (_, __, actions) => { confirm = actions.find(action => action.danger).onClick; },
       confirmDelete: () => confirm(),
       requestCancelCard: jid => cancelled.push(jid),
       discardInterruptedCard: jid => discarded.push(jid)});
  assert.deepEqual(cancelled, ['job']);
  assert.deepEqual(discarded, []);
});

test('翻译检测使用 API Key，并区分账号和网络问题', () => {
  page(['modelFetchHint', 'gateReasonText'], `
    const auth='API Key 不对或已过期';
    const offline='暂时连不上翻译平台，请检查网络后重试';
    assert.equal(modelFetchHint('other','http_401'),auth);
    assert.equal(gateReasonText('auth'),auth);
    assert.equal(gateReasonText('no_key'),'请先填写 API Key');
    assert.equal(gateReasonText('connection'),offline);
    assert.equal(gateReasonText('timeout'),offline);
  `);
});
