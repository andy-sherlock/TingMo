import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('../frontend/index.html', import.meta.url), 'utf8');

function page(functions, body, globals = {}) {
  const source = functions.map(name => {
    const match = html.match(new RegExp('^(?:async )?function ' + name + '\\([^\\n]*\\)\\{(?:[^\\n]*}$|.*?^})', 'ms'));
    assert.ok(match, '找不到页面函数 ' + name);
    return match[0];
  }).join('\n');
  return vm.runInNewContext(source + '\n' + body, {assert, ...globals});
}

function element() {
  const classes = new Set();
  return {
    children: [], style: {}, offsetWidth: 120,
    classList: {
      add: (...names) => names.forEach(name => classes.add(name)),
      remove: (...names) => names.forEach(name => classes.delete(name)),
      contains: name => classes.has(name),
      toggle(name, enabled) { enabled ? classes.add(name) : classes.delete(name); },
    },
    appendChild(child) { child.parentNode = this; this.children.push(child); },
    addEventListener(_, handler) { this.onclick = handler; },
    querySelectorAll() { return this.children.filter(c => c.className === 'job-error-action'); },
    get textContent() { return this.text ?? ''; },
    set textContent(value) { this.text = value; this.children.length = 0; },
    set innerHTML(markup) { this.markup = markup; this.children.length = 0; },
  };
}

const css = html.split('<style>', 2)[1].split('</style>', 1)[0];
const compact = value => value.replace(/\s/g, '');

function cssRule(selector) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const match = css.match(new RegExp('^' + escaped + '\\s*\\{([^}]+)\\}', 'm'));
  assert.ok(match, '找不到样式 ' + selector);
  return match[1];
}

test('五盏自检灯使用 7 像素深浅色圆点，同步呼吸 1.1 秒', () => {
  const bar = html.split('id="envPill"', 2)[1].split('id="envBanner"', 1)[0];
  assert.equal(bar.match(/class="env-dot checking"/g).length, 5);
  assert.match(cssRule('.env-dot'), /width:7px;height:7px;border-radius:50%;flex:0 0 7px/);
  assert.match(compact(cssRule(':root')), /--check:#0071e3;/i);
  assert.match(compact(css), /@media\(prefers-color-scheme:dark\)\{:root\{[^}]*--check:#56a9ff;/i);
  assert.equal(compact(cssRule('.env-dot.checking')),
    'background:var(--check);box-shadow:none;animation:pulseDot1.1sease-in-outinfinite');
  assert.ok(compact(css).includes('@keyframespulseDot{0%,100%{opacity:.25}50%{opacity:1}}'));
  assert.ok(compact(css).includes('@media(prefers-reduced-motion:reduce){.env-dot.checking{animation:none}}'));
});

const configCode = html.split('// ============ Config Persistence ============', 2)[1]
  .split('// ============ Job ============', 1)[0];
const startupCode = html.split('// ============ Init ============', 2)[1]
  .split('// ============ Desktop Lifecycle ============', 1)[0];
const pageLoadCode = html.slice(html.indexOf("document.addEventListener('DOMContentLoaded'"))
  .split('</script>', 1)[0];

function runStartup(body) {
  return page(['fetchWithTimeout', 'renderBackendUnreachable'], configCode + startupCode + `
    let now=1000, healthy=true, stage='checking', healthDelay=0, _backendReachable=true;
    Date.now=()=>now;
    const timers=new Map(), nodes={};
    const setTimeout=(fn,ms)=>{const id=Symbol();timers.set(id,{fn,due:now+ms});return id};
    const clearTimeout=id=>timers.delete(id);
    const $=id=>nodes[id]??={hidden:true,textContent:'',close(){},addEventListener(){}};
    const sbtn={toggleAttribute(){},setAttribute(){}};
    let desktopPort=0, desktopToken='', desktopLogPath='';
    const frames=[],commands=[];
    const requestAnimationFrame=fn=>frames.push(fn);
    const desktopInvoke=async cmd=>{commands.push(cmd);return [8766,'test-token','','']};
    const envNeedsPrepare=()=>false, envRuntimeBlocked=()=>false, getSimulateParam=()=>'';
    const renderEnv=()=>{}, updateBackendLists=()=>{}, loadActualOutputDirectory=()=>{};
    const checkLicenseStatus=()=>{}, fetchModelStatus=()=>{}, restoreActiveJobsAtStartup=()=>{};
    const showDesktopUpdateReady=()=>false, showToast=()=>{};
    const State={settings:{model:'large-v2',outputMode:'burn',style:{size:72},apiKeys:[]}};
    const DEFAULT_SUBTITLE_FONT='Sarasa UI SC', syncUI=()=>{}, updateSavePathDisplay=()=>{};
    const storage=new Map();
    const localStorage={getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)};
    const savedKeys=[{platform:'deepseek',key:'fake-key-on-disk'}], writes=[];
    let configReads=0, configFailures=0;
    const response=data=>({ok:true,json:async()=>data});
    const fetch=async(path,{method,body,signal})=>{
      if(path.startsWith('/api/health')){
        if(healthDelay){
          await new Promise((resolve,reject)=>{
            const timer=setTimeout(resolve,healthDelay);
            signal.addEventListener('abort',()=>{clearTimeout(timer);reject(signal.reason)},{once:true});
          });
        }
        if(!healthy)throw new Error('模拟掉线');
        return response({ok:true,desktop:true,version:'3.10',startup:stage,environment:{}});
      }
      if(path==='/api/config'){
        if(method==='POST'){writes.push(JSON.parse(body));return response({});}
        configReads++;
        if(configReads<=configFailures)return {ok:false};
        return response({model:'large-v2',outputMode:'burn',apiKeys:savedKeys,style:{size:68}});
      }
      return response({});
    };
    async function advance(ms){
      const end=now+ms;
      for(;;){
        const [next]=[...timers].sort((a,b)=>a[1].due-b[1].due);
        if(!next||next[1].due>end)break;
        const [id,{fn,due}]=next;
        now=due;timers.delete(id);void fn();
        await new Promise(resolve=>setImmediate(resolve));
      }
      now=end;
    }
    async function tick(){
      const next=timers.get(backendPollTimer);
      assert.ok(next,'应继续轮询');
      await advance(next.due-now);
    }
    function startPage(){
      const showLicenseModal=()=>{}, submitLicense=()=>{}, mountSettingsDrawer=()=>{}, mountDesktopLifecycle=()=>{};
      const document={addEventListener(event,handler){assert.equal(event,'DOMContentLoaded');handler()}};
      ${pageLoadCode}
    }
    backendDeadline=now+SERVICE_START_LIMIT;
    (async()=>{${body}})();
  `, {AbortController, setImmediate});
}

test('I-12 后台仍未连接时，首页画过两帧就通知外壳，后续轮询不重复通知', () => runStartup(`
  healthy=false;
  startPage();
  const marks=()=>commands.filter(c=>c==='desktop_mark_first_frame_ready').length;
  assert.equal(marks(),0);
  assert.equal(frames.length,1);
  frames.shift()();
  assert.equal(marks(),0);
  frames.shift()();
  assert.equal(marks(),1);
  assert.equal(startupPhase,'starting');
  await new Promise(resolve=>setImmediate(resolve));
  await advance(5000);
  assert.equal(marks(),1);
`));

test('第 4 项 冷启动 65 秒保护期覆盖最长 60 秒的显卡预检', () => runStartup(`
  healthy=false;
  startPage();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(startupPhase,'starting');
  await advance(20000);
  assert.equal($('backendReconnect').hidden,true,'第 20 秒仍在显卡预检窗口，不应报断连');
  await advance(40000);
  assert.equal($('backendReconnect').hidden,true,'完整 60 秒预检期间不应报断连');
  await advance(4999);
  assert.equal($('backendReconnect').hidden,true);
  await advance(1);
  assert.equal($('backendReconnect').hidden,false,'满 65 秒仍无法连接时显示提示');
  healthy=true;stage='complete';
  await tick();
  assert.equal(startupPhase,'ready');
  assert.equal($('backendReconnect').hidden,true);
`));

test('第 4 项 切进自检后健康接口用 2.5 秒恢复，不闪过断连提示', () => runStartup(`
  await pollStartup();
  assert.equal(startupPhase,'checking');
  healthDelay=2500;stage='complete';
  await tick();
  await advance(1800);
  assert.equal($('backendReconnect').hidden,true,'2.5 秒的健康响应不应在 1.8 秒时报断连');
  await advance(700);
  assert.equal(startupPhase,'ready');
  assert.equal($('backendReconnect').hidden,true);
`));

test('第 4 项 自检期限内持续失败也不弹横幅，就绪后连续三次失败才提示', () => runStartup(`
  await pollStartup();
  healthy=false;
  for(let i=0;i<3;i++)await tick();
  assert.equal($('backendReconnect').hidden,true,'自检期限内隐藏断连提示');
  stage='complete';healthy=true;
  await tick();
  assert.equal(startupPhase,'ready');
  renderBackendUnreachable();
  assert.equal($('backendReconnect').hidden,true,'单个其他请求不能报健康轮询掉线');
  healthy=false;
  await tick();await tick();
  assert.equal($('backendReconnect').hidden,true,'连续只失败两次');
  assert.equal(_backendReachable,true);
  healthy=true;
  await tick();
  healthy=false;
  await tick();await tick();
  assert.equal($('backendReconnect').hidden,true,'成功一轮后连续次数从头累计');
  await tick();
  assert.equal($('backendReconnect').hidden,false);
  assert.equal(_backendReachable,false);
  healthy=true;
  await tick();
  assert.equal($('backendReconnect').hidden,true);
`));

test('第 5③ 项 配置连续两次拉取失败，轮询补拉时保留原有 Key', () => runStartup(`
  loadLocalConfig();
  stage='complete';configFailures=2;
  await pollStartup();
  assert.equal(startupPhase,'checking');
  assert.equal(configReads,1);
  State.settings.outputMode='srt';
  assert.equal(await saveConfig(),false);
  assert.deepEqual(writes,[],'配置失败时不可把空 Key 列表写到磁盘');
  await tick();
  assert.equal(configReads,2);
  assert.equal(await saveConfig(),false);
  assert.deepEqual(writes,[]);
  assert.equal(_backendReachable,true,'配置失败时健康接口仍然在线');
  assert.equal($('backendReconnect').hidden,true);
  await tick();
  assert.equal(startupPhase,'ready');
  assert.equal(configReads,3);
  assert.equal(writes.length,1);
  assert.equal(writes[0].outputMode,'srt');
  assert.deepEqual(writes[0].apiKeys,savedKeys);
  assert.doesNotMatch(storage.get('video-subber-config'),/fake-key-on-disk/);
`));

for (const {label, choice, card} of [
  {label: '开始', choice: '继续生成', card: false},
  {label: '继续', choice: '去设置 Key', card: true},
  {label: '重试', choice: '继续生成', card: true},
]) {
  test(`第 6 项 无 Key 时点${label}，等用户点「${choice}」才结束检测`, async () => {
    const nodes = {startBtn: element(), gatePanel: element(), infoModalOverlay: element()};
    const holder = element();
    const btn = card ? element() : nodes.startBtn;
    holder.appendChild(btn);
    btn.textContent = label;
    const opened = [];
    await page(['gatePanelFor', 'closeGatePanel', 'openGatePanel', 'startGate'], `
      (async()=>{
        let settled=false, pending=${card};
        const run=startGate(btn,${card} ? ()=>{pending=false} : undefined);
        void run.then(()=>{settled=true});
        await new Promise(resolve=>setImmediate(resolve));
        const panel=${card} ? holder.children[1] : $('gatePanel');
        assert.ok(panel?.classList.contains('open'),'无 Key 时应展开提示条');
        assert.equal(settled,false);
        assert.equal(pending,false,'询问期间恢复卡片的挂起状态');
        assert.equal(btn.textContent,${JSON.stringify(label)});
        assert.equal(btn.style.width,'');
        assert.equal(panel.children[0].textContent,'未配置 API Key：中文视频可直接生成；外语视频需要 Key 才能翻译。');
        const buttons=panel.children[1].children;
        assert.deepEqual(Array.from(buttons,b=>b.textContent),['去设置 Key','继续生成']);
        assert.equal(buttons[0].className,'primary');
        assert.notEqual(buttons[1].className,'primary');
        const action=buttons.find(b=>b.textContent===${JSON.stringify(choice)});
        if(${card})$('infoModalOverlay').classList.add('active');
        action.onclick();
        const result=await run;
        assert.equal(panel.classList.contains('open'),false);
        if(action===buttons[0]){
          assert.equal(result,null);
          assert.equal(btn.disabled,false);
          assert.deepEqual(Array.from(opened),['api']);
          assert.equal($('infoModalOverlay').classList.contains('active'),false);
        }else{
          assert.equal(JSON.stringify(result),'{}');
          assert.deepEqual(Array.from(opened),[]);
        }
      })();
    `, {btn, holder, opened, setImmediate, $: id => nodes[id], sbtn: nodes.startBtn,
      document: {createElement: element}, testGate: async () => ({kind: 'no_key', translate_only: false}),
      gateMark() {}, _gateMinShown: async () => {}, refreshStartBtn() {},
      openSettingsDrawer: tab => opened.push(tab),
      closeInfoModal: () => nodes.infoModalOverlay.classList.remove('active')});
  });
}

test('阶段线始终是实线，链接提交后立即显示真实动作', () => {
  assert.match(cssRule('.milestone:not(:last-child)::after'), /height:3px/);
  assert.doesNotMatch(cssRule('.milestone:not(:last-child)::after'), /dashed|dotted/);
  const cards = element(), step=element();
  page(['addJobCard','formatJobProgressText','setJobProgress'], `
    addJobCard('job','在线视频',{},true);
    assert.match(cards.children[0].markup,/正在解析并连接视频/);
    assert.doesNotMatch(cards.children[0].markup,/job-card-percent/);
    setJobProgress('job',{phase:'download',percent:22,current_action:'正在下载视频 22%'});
    assert.equal($('step-job').textContent,'正在下载视频');
  `, {cards,activeJobs:{}, $:id=>id==='jobCards'?cards:id==='step-job'?step:null,
    document:{createElement:element},_MILESTONES:[],updateMilestones(){}});
});

test('第 8 项 开始处理时输入卡在 0.3 秒内收起，任务卡按 Demo 上浮', () => {
  const collapsed = cssRule('.app.scene-processing.scene-locked #mainInputCard');
  assert.doesNotMatch(collapsed, /display:\s*none/);
  assert.match(collapsed, /opacity:\s*0\b/);
  assert.match(collapsed, /transform:\s*translateY\(-\d+px\)/);
  assert.match(collapsed, /grid-template-rows:\s*0fr/);
  const input = cssRule('#mainInputCard');
  assert.match(input, /grid-template-rows:\s*1fr/);
  const transition = input.match(/transition:([^;}]+)/)?.[1] ?? '';
  for (const property of ['opacity', 'transform', 'grid-template-rows']) {
    const duration = Number(transition.match(new RegExp(`${property}\\s+(\\d*\\.\\d+)s`))?.[1]);
    assert.ok(duration > 0 && duration <= 0.3, `应过渡 ${property}`);
  }
  const entry = cssRule('.app.scene-processing.scene-locked #jobCards');
  assert.match(entry, /animation:\s*job-card-enter\s+\.2s ease-out/);
  assert.ok(compact(css).includes('@keyframesjob-card-enter{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}'));
  assert.doesNotMatch(collapsed + entry, /(?:box-shadow|filter)\s*:/);
});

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
    assert.equal(formatJobProgressText({...stage,substage:'recognizing_speech'}),'正在听写');
    const position='正在听写 · 已处理 3 分钟音频';
    assert.equal(formatJobProgressText({...stage,substage:'recognizing_speech',display_message:position}),'正在听写');
    assert.equal(formatJobProgressText({...stage,substage:'checking_speech_timing'}),'正在校准人声时间');
    assert.equal(formatJobProgressText({...stage,substage:'checking_subtitles'}),'正在检查字幕文字');
    assert.equal(formatJobProgressText(stage),inconsistentText);
    const video = {phase:'burn',display_message:inconsistentText,percent:92};
    assert.match(formatJobProgressText({...video,output_mode:'burn'}),/生成带字幕的视频.*固定在画面上/);
    assert.match(formatJobProgressText({...video,output_mode:'mux'}),/生成带字幕的视频.*播放器里开关/);
    assert.match(formatJobProgressText({...video,substage:'video_ready',output_mode:'mux'}),/带字幕的视频已生成/);
    assert.equal(formatJobProgressText({...video,percent:100}),'正在生成带字幕的视频');
  `);
});

test('I-15 已知和未知段数、首段、切换到整理阶段都只显示当前动作', () => {
  page(['formatJobProgressText'], `
    const speech={phase:'transcribe',substage:'recognizing_speech',percent:100};
    const old='正在听写 · 已处理 3 分钟 2 秒音频';
    const show=fields=>formatJobProgressText({...speech,...fields});
    assert.equal(show({display_message:'正在听写 · 已完成 2 / 5 段',current_action:'正在听写'}),'正在听写 · 已完成 2 / 5 段');
    assert.equal(show({display_message:old,current_action:'正在听写 · 第 1 / 5 段 20%'}),'正在听写 · 第 1 / 5 段');
    assert.equal(show({current_action:old,completed_segments:3,total_segments:8}),'正在听写 · 已完成 3 / 8 段');
    assert.equal(show({completed_segments:3,total_segments:null,activity:old}),'正在听写 · 已完成 3 段');
    assert.equal(show({completed_segments:0,total_segments:5}),'正在听写 · 第 1 / 5 段');
    assert.equal(show({completed_segments:null,total_segments:null,current_action:old}),'正在听写');
    assert.equal(show({substage:'organizing',completed_segments:3,total_segments:8}),'正在整理字幕');
  `);
});

test('准备听写阶段覆盖旧文案', () => {
  page(['formatJobProgressText'], `
    assert.equal(formatJobProgressText({phase:'transcribe',substage:'preparing_recognition',
      percent:null,display_message:'旧版后台文案'}),'正在准备听写');
  `);
});

test('长片、处理器重试和最后保存均沿用本轮动作',()=>{
  const step=element(),phases=[];
  page(['formatJobProgressText','setJobProgress'], `
    for(const [i,text,percent] of [[1,'正在听写首段',5],[1,'正在重新加载听写模型',0],[2,'正在整理文稿',33],[4,'正在保存文稿',100]]){
      setJobProgress('j',{output_mode:'txt',stage_index:i,current_action:text,percent,activity:'100%'});
      assert.equal($('step-j').textContent,text);
    }
  `, {$:id=>id==='step-j'?step:null, updateMilestones:(_,state)=>phases.push(state.stage_index)});
  assert.deepEqual(phases,[1,1,2,4]);
});

test('安装版缺少视频组件时请重装，源码版保留安装方法',()=>{
  const nodes={};
  page(['renderEnvBanner'], `
    const _prepareFailure=null, updatePrepareSavePath=()=>{},repairFlow=()=>{};
    const show=bundled=>renderEnvBanner({ffmpeg:{installed:false,bundled}},{phase:'failed',issues:[]},'repair');
    show(true);assert.match($('prepareReason').textContent,/请重新安装听墨/);
    assert.equal($('envBanner').children.length,0);
    show(false);assert.match($('envBanner').children[0].markup,/brew install ffmpeg-full/);
  `, {$:id=>nodes[id]??=element(),document:{createElement:element}});
});

test('保存中的百分比不能冒充交付成功',()=>{
  const step=element();
  page(['formatJobProgressText','setJobProgress'], `
    for(const activity of ['20%','99%','100%']){
      setJobProgress('j',{status:'running',phase:'copy',output_mode:'txt',activity,percent:100});
      assert.equal($('step-j').textContent,'正在保存文稿');
    }
  `, {$:id=>id==='step-j'?step:null,updateMilestones(){}});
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
  page(['clearCardProgress','updateMilestones','renderInterruptedCard'], `
    const activeJobs={job:{}};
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

test('第 11 项 任务恢复运行后，先前打开的删除确认走运行中取消', () => {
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

test('第 11 项 继续后已生成成品，旧删除确认按最新卡片状态收起任务', async () => {
  const card = element();
  card.classList.add('job-card-interrupted');
  card.querySelector = () => ({textContent: '视频.mp4'});
  const activeJobs = {}, dismissed = [], writes = [];
  let confirm;
  await page(['cancelCard', 'requestCancelCard', 'discardInterruptedCard'], `
    cancelCard('job');
    card.classList.remove('job-card-interrupted');
    card.classList.add('job-card-done');
    confirmDelete();
  `, {card, activeJobs, $: id => id === 'card-job' ? card : null,
    setInfoModal: (_, __, actions) => { confirm = actions.find(action => action.danger).onClick; },
    confirmDelete: () => confirm(),
    dismissTerminalCard: jid => dismissed.push(jid),
    fetchWithTimeout: async url => { writes.push(url); return {ok: false}; }});
  assert.deepEqual(writes, []);
  assert.deepEqual(dismissed, ['job']);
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
