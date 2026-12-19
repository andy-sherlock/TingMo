"""P571：任务卡 addJobCard 文件名纯文本渲染与防 DOM XSS 回归测试。"""

from html.parser import HTMLParser
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "frontend" / "index.html"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read_index_html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def _extract_fn(html: str, name: str) -> str:
    m = re.search(rf"(?:async\s+)?function {name}\([^)]*\)\{{", html)
    assert m, f"未找到前端函数 {name}"
    start = m.start()
    depth = 0
    in_str = None
    escaped = False
    for idx in range(m.end() - 1, len(html)):
        ch = html[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return html[start : idx + 1]
    raise AssertionError(f"前端函数 {name} 花括号未闭合")


class _TagCollector(HTMLParser):
    """用 Python 标准 HTML5 解析器检查 card.innerHTML 是否意外生成注入标签或事件属性。"""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.tags: list[tuple[str, list[tuple[str, str | None]]]] = []
        self.in_name_span = False
        self.name_span_depth = 0
        self.name_span_child_tags: list[str] = []
        self.name_span_text_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag.lower(), [(k.lower(), v) for k, v in attrs]))
        attr_dict = {k.lower(): v for k, v in attrs}
        if not self.in_name_span and tag.lower() == "span" and attr_dict.get("class") == "job-card-name":
            self.in_name_span = True
            self.name_span_depth = 1
            return
        if self.in_name_span:
            self.name_span_child_tags.append(tag.lower())
            if tag.lower() not in {"img", "br", "hr", "input", "meta", "link"}:
                self.name_span_depth += 1

    def handle_endtag(self, tag):
        if self.in_name_span:
            self.name_span_depth -= 1
            if self.name_span_depth <= 0:
                self.in_name_span = False

    def handle_data(self, data):
        if self.in_name_span:
            self.name_span_text_parts.append(data)


def _parse_card_markup(markup: str) -> _TagCollector:
    parser = _TagCollector()
    parser.feed(markup)
    parser.close()
    return parser


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node 执行失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"Node 无输出:\nSTDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


# 带有真实标签解析语义的轻量 DOM 替身：
# - 写入 innerHTML 时，解析 <span class="job-card-name"> 内部内容：任何 <tag ...> 会被当作子标签吃掉并检测 on* 事件；
# - 写入 textContent 时，直接记录纯文本且清空内部子标签（与浏览器原生行为一致）。
_HTML_AWARE_HARNESS = r"""
const nodes = {};
const window = {};

function parseNameSpanInner(html) {
  const m = String(html).match(/<span\b[^>]*class="job-card-name"[^>]*>([\s\S]*?)<\/span>/i);
  if (!m) return { found: false, text: '', childTags: [], injectedEvents: [] };
  const inner = m[1];
  const childTags = [];
  const injectedEvents = [];
  let text = '';
  // 按 HTML5 规则：以 <[A-Za-z] 开头的标签会被当成 HTML 元素解析并吞掉可见文本
  const tokenRe = /<(\/?)([A-Za-z][A-Za-z0-9-]*)([^>]*)>|([^<]+|<)/g;
  let tok;
  while ((tok = tokenRe.exec(inner)) !== null) {
    if (tok[2]) {
      const isClose = tok[1] === '/';
      const tag = tok[2].toLowerCase();
      const attrs = tok[3] || '';
      if (!isClose) {
        childTags.push(tag);
        if (/\bon[a-z]+\s*=/i.test(attrs)) {
          injectedEvents.push({ tag, attrs: attrs.trim() });
          window.__p571 = 'triggered:' + tag;
        }
        if (tag === 'script') {
          window.__p571 = 'triggered:script';
        }
      }
    } else if (tok[4]) {
      text += tok[4];
    }
  }
  return { found: true, text, childTags, injectedEvents };
}

function makeEl(id = '') {
  const classes = new Set();
  let _id = id;
  let _markup = '';
  let _nameSpan = null;
  const el = {
    style: {},
    children: [],
    textContent: '',
    disabled: false,
    dataset: {},
    classList: {
      add(...cs) { cs.forEach(c => classes.add(c)); },
      remove(...cs) { cs.forEach(c => classes.delete(c)); },
      contains(c) { return classes.has(c); },
      toggle(c, on) { if (on === undefined) on = !classes.has(c); on ? classes.add(c) : classes.delete(c); return on; },
    },
    appendChild(child) { this.children.push(child); return child; },
    querySelector(sel) {
      if (sel === '.job-card-name') return _nameSpan;
      return null;
    },
    querySelectorAll() { return []; },
    scrollIntoView() {},
    remove() { if (_id) delete nodes[_id]; },
    addEventListener() {},
    setAttribute() {},
    removeAttribute() {},
    _getNameSpan() { return _nameSpan; },
  };
  Object.defineProperty(el, 'id', {
    get() { return _id; },
    set(v) { _id = v; if (v) nodes[v] = el; },
  });
  Object.defineProperty(el, 'className', {
    get() { return [...classes].join(' '); },
    set(v) { classes.clear(); String(v).split(/\s+/).filter(Boolean).forEach(c => classes.add(c)); },
  });
  Object.defineProperty(el, 'innerHTML', {
    get() { return _markup; },
    set(v) {
      _markup = String(v);
      for (const m of _markup.matchAll(/id="([^"]+)"/g)) {
        const c = makeEl(m[1]);
        nodes[m[1]] = c;
      }
      const parsed = parseNameSpanInner(_markup);
      if (parsed.found) {
        let _text = parsed.text;
        let _childTags = [...parsed.childTags];
        let _injectedEvents = [...parsed.injectedEvents];
        let _setViaTextContent = false;
        _nameSpan = {
          get textContent() { return _text; },
          set textContent(val) {
            _text = val == null ? '' : String(val);
            _childTags = [];
            _injectedEvents = [];
            _setViaTextContent = true;
          },
          get childTags() { return _childTags; },
          get injectedEvents() { return _injectedEvents; },
          get setViaTextContent() { return _setViaTextContent; },
        };
      }
    },
  });
  if (id) nodes[id] = el;
  return el;
}

const document = {
  getElementById: id => nodes[id] || null,
  createElement: () => makeEl(),
  querySelectorAll: () => [],
};
const $ = id => document.getElementById(id);
makeEl('jobCards');
makeEl('shortfallWarn');
makeEl('vbName');
makeEl('vbSub');
makeEl('infoModalTitle');
makeEl('infoModalBody');
makeEl('infoModalActions');
makeEl('infoModalOverlay');
const sbtn = makeEl('startBtn');
const lpi = { value: '' };
const uri = makeEl('urlInput');
const df = makeEl('dzFile');
const storage = new Map();
const localStorage = {
  getItem: k => storage.has(k) ? storage.get(k) : null,
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: k => storage.delete(k),
};
const State = { settings: { model: 'large-v2' }, videoFile: null, sourceUrl: null, localPath: null, doneJobConfig: null };
const activeJobs = {};
let settingsLocked = false;
const _MILESTONES = ['准备视频', '识别语音', '检查字幕', '翻译', '生成文件'];
const lockUI = () => {};
const unlockUI = () => {};
const refreshStartBtn = () => {};
const syncUI = () => {};
const setScene = () => {};
const showToast = () => {};
const showVideoBox = (name, sub) => { $('vbName').textContent = name || ''; $('vbSub').textContent = sub || ''; };
const connectCard = () => {};
const setJobProgress = () => {};
const hideMilestones = () => {};
const failMilestones = () => {};
const renderErrorActions = () => {};
const showTranscriptionShortfall = () => {};
const showRecoveryModelMissingModal = () => {};
const isOriginalModelReady = () => true;
const isPartialIgnored = () => false;
const clearPartialIgnore = () => {};
const handlePartialState = () => {};
const _settingsMatchDone = () => true;
const mergeableJobSettings = c => ({ ...(c || {}) });
const terminalJobReason = () => 'error';
const terminalVideoSubtitle = () => '处理失败';
const errorStageText = () => '处理任务失败';
const formatJobErrorText = m => m || '处理失败';
const renderOutputFolder = () => {};
const renderTranslationSummary = () => false;
const dismissRestoredCard = () => {};
const dismissTerminalCard = () => {};
const discardInterruptedCard = () => {};
const requestCancelCard = () => {};
const checkAllDone = () => {};
const resumeInterruptedJob = () => {};
const openJobLog = () => {};
"""


def test_add_job_card_source_does_not_interpolate_filename_into_innerhtml():
    html = _read_index_html()
    fn = _extract_fn(html, "addJobCard")
    assert "${filename}" not in fn, "addJobCard 不得再将 ${filename} 直接拼入 innerHTML"
    assert '<span class="job-card-name"></span>' in fn, "任务卡标题容器应先渲染为空 span"
    assert "textContent" in fn, "addJobCard 应通过 textContent 写入纯文本文件名"
    assert "stop.onclick=()=>cancelCard(jid)" in fn, "删除操作应绑定本卡编号，不能拼成事件代码"


@pytest.mark.parametrize(
    "filename",
    [
        "会议录像<v2>.mp4",
        "会议录像<v2>&\"终版\"'备份'.mp4",
        "课程<part1>_讲义<raw>.mkv",
        "demo.mp4",
    ],
)
def test_display_only_angle_brackets_and_symbols_preserved_verbatim(filename: str):
    html = _read_index_html()
    add_fn = _extract_fn(html, "addJobCard")
    result = _run_node(
        _HTML_AWARE_HARNESS
        + "\n"
        + add_fn
        + f"\naddJobCard('job001', {json.dumps(filename)});\n"
        + r"""
const card = $('card-job001');
const span = card.querySelector('.job-card-name');
console.log(JSON.stringify({
  markup: card.innerHTML,
  displayed: span.textContent,
  childTags: span.childTags,
  setViaTextContent: span.setViaTextContent,
  storedFilename: activeJobs.job001.filename,
  xssFlag: window.__p571 || null,
}));
"""
    )
    parsed = _parse_card_markup(result["markup"])
    assert result["displayed"] == filename, f"任务卡应原样显示 {filename!r}，实际得到 {result['displayed']!r}"
    assert result["storedFilename"] == filename
    assert result["setViaTextContent"] is True
    assert result["childTags"] == []
    assert parsed.name_span_child_tags == []
    assert result["xssFlag"] is None


@pytest.mark.parametrize(
    "payload",
    [
        "clip<img src=x onerror=window.__p571=1>.mp4",
        "a<script>window.__p571=2</script>.mp4",
        'x"><svg onload=window.__p571=3>.mp4',
        '</span><iframe src="javascript:window.__p571=4">.mp4',
        "entity&lt;img src=x onerror=alert(1)&gt;.mp4",
    ],
)
def test_xss_payload_filenames_render_as_plain_text_without_tags_or_handlers(payload: str):
    html = _read_index_html()
    add_fn = _extract_fn(html, "addJobCard")
    result = _run_node(
        _HTML_AWARE_HARNESS
        + "\n"
        + add_fn
        + f"\naddJobCard('xss001', {json.dumps(payload)});\n"
        + r"""
const card = $('card-xss001');
const span = card.querySelector('.job-card-name');
console.log(JSON.stringify({
  markup: card.innerHTML,
  displayed: span.textContent,
  childTags: span.childTags,
  injectedEvents: span.injectedEvents,
  storedFilename: activeJobs.xss001.filename,
  xssFlag: window.__p571 || null,
}));
"""
    )
    parsed = _parse_card_markup(result["markup"])
    tag_names = {tag for tag, _ in parsed.tags}
    assert tag_names.isdisjoint({"img", "script", "svg", "iframe"}), f"card.innerHTML 意外生成危险标签: {tag_names}"
    for tag, attrs in parsed.tags:
        for attr_name, _ in attrs:
            assert attr_name not in {"onerror", "onload", "onmouseover"}, f"意外生成事件属性: {tag}.{attr_name}"
    assert parsed.name_span_child_tags == []
    assert result["childTags"] == []
    assert result["injectedEvents"] == []
    assert result["xssFlag"] is None
    assert result["displayed"] == payload
    assert result["storedFilename"] == payload


def test_null_undefined_empty_and_numeric_filename_normalized_consistently():
    html = _read_index_html()
    add_fn = _extract_fn(html, "addJobCard")
    result = _run_node(
        _HTML_AWARE_HARNESS
        + "\n"
        + add_fn
        + r"""
addJobCard('n1', null);
addJobCard('n2', undefined);
addJobCard('n3', '');
addJobCard('n4', 0);
console.log(JSON.stringify({
  n1: { dom: $('card-n1').querySelector('.job-card-name').textContent, mem: activeJobs.n1.filename },
  n2: { dom: $('card-n2').querySelector('.job-card-name').textContent, mem: activeJobs.n2.filename },
  n3: { dom: $('card-n3').querySelector('.job-card-name').textContent, mem: activeJobs.n3.filename },
  n4: { dom: $('card-n4').querySelector('.job-card-name').textContent, mem: activeJobs.n4.filename },
}));
"""
    )
    assert result == {
        "n1": {"dom": "", "mem": ""},
        "n2": {"dom": "", "mem": ""},
        "n3": {"dom": "", "mem": ""},
        "n4": {"dom": "0", "mem": "0"},
    }


def test_all_entry_paths_apply_task_state_and_cancel_modal_preserve_filename_safely():
    html = _read_index_html()
    fn_names = [
        "addJobCard",
        "taskStateView",
        "hasNameWarning",
        "shouldApplyState",
        "applyTaskState",
        "readJobResponse",
        "readActiveJobIds",
        "writeActiveJobIds",
        "addActiveJobIds",
        "saveActiveJobs",
        "removeActiveJobId",
        "markRestoredCard",
        "openInfoModal",
        "setInfoModal",
        "renderCardDone",
        "clearCardProgress",
        "updateMilestones",
        "renderCardError",
        "renderInterruptedCard",
        "showMissingJobCard",
        "handleFoundJob",
        "reconnectJobs",
        "cancelCard",
    ]
    funcs = "\n".join(_extract_fn(html, name) for name in fn_names)
    result = _run_node(
        _HTML_AWARE_HARNESS
        + "\n"
        + funcs
        + r"""
const displayName = '会议录像<v2>.mp4';
const xssName = 'clip<img src=x onerror=window.__p571=1>.mp4';
const responses = {
  '/api/jobs/rec001': {
    state: {
      schema_version: 1, job_id: 'rec001', run_id: 'r1', revision: 1,
      status: 'interrupted', phase: 'transcribe', percent: 30,
      display_message: '任务已中断', activity: '',
      actions: { can_resume: true, can_retry: false, resume_action: 'resume' },
      progress: { total: 10, succeeded: 3, failed: 0 },
      result: { output_ready: false, can_show_output_folder: false, quality: {} },
    },
    details: { video_filename: xssName, config: { model: 'large-v2' } },
  },
};
function fetch(url) {
  const body = responses[url];
  return Promise.resolve(body ? { ok: true, status: 200, json: async () => body } : { ok: false, status: 404, json: async () => ({}) });
}

(async () => {
  // 1. handleFoundJob（重选/重拖已有任务）
  handleFoundJob({
    found: true,
    state: {
      schema_version: 1, job_id: 'found01', run_id: 'r2', revision: 1,
      status: 'running', phase: 'transcribe', percent: 15,
      display_message: '正在识别语音', activity: '',
      video_filename: displayName,
      actions: { can_resume: false, can_retry: false, resume_action: null },
      progress: { total: 10, succeeded: 1, failed: 0 },
      result: { output_ready: false, can_show_output_folder: false, quality: {} },
    },
    details: { video_filename: displayName, config: { model: 'large-v2' } },
  }, displayName, true);

  // applyTaskState 推回同文件名 & 推回新带尖括号文件名
  applyTaskState('found01', {
    schema_version: 1, job_id: 'found01', run_id: 'r2', revision: 2,
    status: 'running', phase: 'transcribe', percent: 40,
    display_message: '正在识别语音', activity: '',
    video_filename: displayName,
    actions: { can_resume: false, can_retry: false, resume_action: null },
    progress: { total: 10, succeeded: 4, failed: 0 },
    result: { output_ready: false, can_show_output_folder: false, quality: {} },
  });
  const afterSamePush = $('card-found01').querySelector('.job-card-name').textContent;

  applyTaskState('found01', {
    schema_version: 1, job_id: 'found01', run_id: 'r2', revision: 3,
    status: 'running', phase: 'transcribe', percent: 55,
    display_message: '正在识别语音', activity: '',
    video_filename: '会议录像<v3>.mp4',
    actions: { can_resume: false, can_retry: false, resume_action: null },
    progress: { total: 10, succeeded: 5, failed: 0 },
    result: { output_ready: false, can_show_output_folder: false, quality: {} },
  });
  const afterUpdatedPush = $('card-found01').querySelector('.job-card-name').textContent;

  // 2. showMissingJobCard（后台丢失兜底卡）
  showMissingJobCard('miss01', displayName);
  const missingDisplayed = $('card-miss01').querySelector('.job-card-name').textContent;

  // 3. reconnectJobs（刷新恢复中断卡）+ 点 × cancelCard 弹窗验证
  localStorage.setItem('activeJobs', JSON.stringify(['rec001']));
  reconnectJobs();
  await new Promise(r => setTimeout(r, 20));
  const restoredCard = $('card-rec001');
  const restoredSpan = restoredCard.querySelector('.job-card-name');
  cancelCard('rec001');

  console.log(JSON.stringify({
    afterSamePush,
    afterUpdatedPush,
    missingDisplayed,
    restoredDisplayed: restoredSpan.textContent,
    restoredChildTags: restoredSpan.childTags,
    modalTitle: $('infoModalTitle').textContent,
    modalBody: $('infoModalBody').textContent,
    xssFlag: window.__p571 || null,
  }));
})();
"""
    )
    assert result["afterSamePush"] == "会议录像<v2>.mp4"
    assert result["afterUpdatedPush"] == "会议录像<v3>.mp4"
    assert result["missingDisplayed"] == "会议录像<v2>.mp4"
    assert result["restoredDisplayed"] == "clip<img src=x onerror=window.__p571=1>.mp4"
    assert result["restoredChildTags"] == []
    assert result["modalTitle"] == "确定删除这个任务？"
    assert "clip<img src=x onerror=window.__p571=1>.mp4" in result["modalBody"]
    assert result["xssFlag"] is None


def test_legacy_mock_dom_without_query_selector_does_not_throw():
    """兼容 test_p347_p348_c4_tauri_stall.py 那样未实现 querySelector 的假 DOM。"""
    html = _read_index_html()
    add_fn = _extract_fn(html, "addJobCard")
    result = _run_node(
        r"""
const els = {};
class LegacyEl {
  constructor(id = '') {
    this.id = id;
    this.children = [];
    this._html = '';
    if (id) els[id] = this;
  }
  set innerHTML(v) { this._html = String(v); }
  get innerHTML() { return this._html; }
  appendChild(c) { this.children.push(c); if (c.id) els[c.id] = c; return c; }
}
new LegacyEl('jobCards');
const document = { createElement: () => new LegacyEl() };
const $ = id => els[id] || null;
const State = { settings: { model: 'large-v2' } };
const activeJobs = {};
const _MILESTONES = ['准备视频', '识别语音', '检查字幕', '翻译', '生成文件'];
"""
        + "\n"
        + add_fn
        + r"""
addJobCard('legacy1', '会议录像<v2>.mp4');
console.log(JSON.stringify({
  appended: els.jobCards.children.length,
  storedFilename: activeJobs.legacy1.filename,
  markupHasRawFilename: els['card-legacy1'].innerHTML.includes('会议录像<v2>.mp4'),
}));
"""
    )
    assert result["appended"] == 1
    assert result["storedFilename"] == "会议录像<v2>.mp4"
    assert result["markupHasRawFilename"] is False


def test_backend_safe_upload_name_preserves_display_filename():
    from backend.main import _safe_upload_name

    assert _safe_upload_name("会议录像<v2>.mp4") == "会议录像<v2>.mp4"
    assert _safe_upload_name("dir/会议录像<v2>.mp4") == "会议录像<v2>.mp4"
