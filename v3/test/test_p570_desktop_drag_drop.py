"""P570：桌面原生拖放、导航保护和浏览器文件落点的回归测试。"""

import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAIN_RS = ROOT / "src-tauri" / "src" / "main.rs"
INDEX_HTML = ROOT / "frontend" / "index.html"


def _read_main_rs() -> str:
    return MAIN_RS.read_text(encoding="utf-8")


def _read_index_html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def _extract_upload_drag_script(html: str) -> str:
    """提取真实页面中 Upload/拖放/选片/防跳转代码块并结合事件冒泡桩运行。"""
    start_marker = "// ============ Upload ============"
    end_marker = "function _settingsMatchDone(){"
    start = html.index(start_marker)
    end = html.index(end_marker, start)
    block = html[start:end]

    svb_match = re.search(r"function showVideoBox\([^)]*\)\{.*?\n\}", html, re.S)
    assert svb_match, "缺少 showVideoBox 函数"
    return svb_match.group(0) + "\n" + block


def _run_drag_scenario(scenario_js: str, desktop_setup: str = "") -> dict:
    html = _read_index_html()
    real_code = _extract_upload_drag_script(html)
    harness = r"""
const nodes = {};
const winListeners = {};
const window = {
  addEventListener(name, fn) {
    (winListeners[name] ||= []).push(fn);
  },
};
function makeEl(id = '', tagName = 'DIV', parent = null) {
  const classes = new Set();
  const listeners = {};
  const el = {
    id,
    tagName: tagName.toUpperCase(),
    nodeType: 1,
    parentElement: parent,
    textContent: '',
    value: '',
    disabled: false,
    style: {},
    files: [],
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
      contains: c => classes.has(c),
    },
    addEventListener(name, fn) {
      (listeners[name] ||= []).push(fn);
    },
    click() {
      this._clicked = (this._clicked || 0) + 1;
      for (const fn of (listeners.click || [])) fn({});
    },
    closest(selector) {
      const tags = selector.split(',').map(s => s.trim().toUpperCase());
      let cur = this;
      while (cur) {
        if (cur.nodeType === 1 && tags.includes(cur.tagName)) return cur;
        cur = cur.parentElement;
      }
      return null;
    },
    _listeners: listeners,
  };
  return el;
}
function makeEvent(type, target, dataTransfer) {
  return {
    type,
    target,
    dataTransfer,
    defaultPrevented: false,
    preventDefault() { this.defaultPrevented = true; },
  };
}
function dispatchBubble(target, event) {
  let cur = target;
  while (cur) {
    if (cur._listeners && cur._listeners[event.type]) {
      for (const fn of cur._listeners[event.type]) fn(event);
    }
    cur = cur.parentElement;
  }
  for (const fn of (winListeners[event.type] || [])) fn(event);
  return event;
}

const appRoot = makeEl('app', 'DIV', null);
const headerP = makeEl('', 'P', appRoot);
nodes.dz = makeEl('dz', 'DIV', appRoot);
nodes.dzIcon = makeEl('dz-icon', 'DIV', nodes.dz);
nodes.fileInput = makeEl('fileInput', 'INPUT', appRoot);
nodes.dzFile = makeEl('dzFile', 'DIV', nodes.dz);
nodes.startBtn = makeEl('startBtn', 'BUTTON', appRoot);
nodes.localPathInput = makeEl('localPathInput', 'INPUT', appRoot);
nodes.urlInput = makeEl('urlInput', 'INPUT', appRoot);
nodes.videoBox = makeEl('videoBox', 'DIV', appRoot);
nodes.vbName = makeEl('vbName', 'DIV', nodes.videoBox);
nodes.vbSub = makeEl('vbSub', 'DIV', nodes.videoBox);
nodes.videoChangeBtn = makeEl('videoChangeBtn', 'BUTTON', nodes.videoBox);

const $ = id => nodes[id] || null;
const State = { settings: { outputMode: 'srt' }, videoFile: null, localPath: null, sourceUrl: null, doneJobConfig: null };
const activeJobs = {};
let settingsLocked = false;
let scene = 'first';
const toasts = [];
const setScene = s => { scene = s; };
const refreshStartBtn = () => {};
const showToast = msg => { toasts.push(msg); };
"""
    script = "\n".join([harness, desktop_setup, real_code, scenario_js])
    result = subprocess.run(["node", "-e", script], text=True, capture_output=True)
    assert result.returncode == 0, f"Node 执行失败:\n{result.stderr}"
    return json.loads(result.stdout.strip().splitlines()[-1])


# ---------- C1: 桌面外壳窗口开关与原生导航保护精确断言 ----------


def test_main_window_keeps_native_drop_handler_and_blocks_external_navigation():
    source = _read_main_rs()
    main_match = re.search(
        r'desktop_webview\s*\(\s*app\s*,\s*"main".*?\.build\(\)\?;',
        source,
        re.S,
    )
    assert main_match, '未找到 "main" 主窗口构建代码块'
    shared = source.split("fn desktop_webview", 1)[1].split("\n}", 1)[0]
    assert "WebviewWindowBuilder::new(app, label, url)" in shared
    assert ".disable_drag_drop_handler()" not in shared
    block = main_match.group(0)
    assert ".disable_drag_drop_handler()" not in block
    assert ".on_navigation(" in block, (
        '主窗口 "main" 必须通过 .on_navigation(...) 物理阻断 file:// 等非本机导航跳转'
    )
    assert 'local_desktop_page(url, "/index.html")' in block


def test_startup_error_window_keeps_default_drag_drop_handler():
    source = _read_main_rs()
    err_match = re.search(
        r'desktop_webview\s*\(\s*app\s*,\s*"startup-error".*?\.build\(\)',
        source,
        re.S,
    )
    assert err_match, '未找到 "startup-error" 报错窗口构建代码块'
    assert ".disable_drag_drop_handler()" not in err_match.group(0), (
        '报错窗口 "startup-error" 不应关闭默认拖放拦截，避免误拖冲走报错页'
    )


# ---------- C3: 空白处外部文件与外部链接防跳转（含 dragenter，且不设 dropEffect=none 触发 wry 怪癖） ----------


def test_blank_area_file_drag_prevents_enter_over_drop_without_none_drop_effect():
    res = _run_drag_scenario(r"""
nodes.dz.classList.add('active');
const dtEnter = { types: ['Files'], files: [], dropEffect: 'copy' };
const evEnter = dispatchBubble(headerP, makeEvent('dragenter', headerP, dtEnter));
const dtOver = { types: ['Files'], files: [], dropEffect: 'copy' };
const evOver = dispatchBubble(headerP, makeEvent('dragover', headerP, dtOver));
const dtDrop = { types: ['Files'], files: [{ name: 'test.mp4', size: 1024 }], dropEffect: 'copy' };
const evDrop = dispatchBubble(headerP, makeEvent('drop', headerP, dtDrop));
console.log(JSON.stringify({
  enterPrevented: evEnter.defaultPrevented,
  overPrevented: evOver.defaultPrevented,
  overDropEffect: dtOver.dropEffect,
  dropPrevented: evDrop.defaultPrevented,
  dzActiveAfterDrop: nodes.dz.classList.contains('active'),
  selected: State.videoFile ? State.videoFile.name : null,
  scene,
}));
""")
    assert res == {
        "enterPrevented": True,
        "overPrevented": True,
        "overDropEffect": "copy",
        "dropPrevented": True,
        "dzActiveAfterDrop": False,
        "selected": None,
        "scene": "first",
    }


def test_blank_area_drop_with_files_list_but_empty_types_is_still_blocked():
    res = _run_drag_scenario(r"""
const dtDrop = { types: [], files: [{ name: 'fallback.mp4', size: 2048 }] };
const evDrop = dispatchBubble(appRoot, makeEvent('drop', appRoot, dtDrop));
console.log(JSON.stringify({ dropPrevented: evDrop.defaultPrevented }));
""")
    assert res["dropPrevented"] is True


def test_blank_area_external_uri_drag_is_blocked():
    res = _run_drag_scenario(r"""
const dtEnter = { types: ['text/uri-list'], files: [] };
const evEnter = dispatchBubble(headerP, makeEvent('dragenter', headerP, dtEnter));
const dtOver = { types: ['text/uri-list'], files: [], dropEffect: 'link' };
const evOver = dispatchBubble(headerP, makeEvent('dragover', headerP, dtOver));
const dtDrop = { types: ['text/uri-list'], files: [] };
const evDrop = dispatchBubble(headerP, makeEvent('drop', headerP, dtDrop));
console.log(JSON.stringify({
  enterPrevented: evEnter.defaultPrevented,
  overPrevented: evOver.defaultPrevented,
  overDropEffect: dtOver.dropEffect,
  dropPrevented: evDrop.defaultPrevented,
}));
""")
    assert res == {
        "enterPrevented": True,
        "overPrevented": True,
        "overDropEffect": "link",
        "dropPrevented": True,
    }


# ---------- C4: 输入框拖链接与纯文本拖拽放行 ----------


def test_uri_drag_into_url_input_and_text_node_is_allowed():
    res = _run_drag_scenario(r"""
const dt1 = { types: ['text/uri-list'], files: [], dropEffect: 'link' };
const evInput = dispatchBubble(nodes.urlInput, makeEvent('drop', nodes.urlInput, dt1));
const textNode = { nodeType: 3, parentElement: nodes.urlInput };
const dt2 = { types: ['text/uri-list'], files: [], dropEffect: 'link' };
const evTextNode = dispatchBubble(textNode, makeEvent('dragover', textNode, dt2));
const dtPlain = { types: ['text/plain'], files: [], dropEffect: 'copy' };
const evPlainBlank = dispatchBubble(headerP, makeEvent('drop', headerP, dtPlain));
console.log(JSON.stringify({
  inputPrevented: evInput.defaultPrevented,
  textNodePrevented: evTextNode.defaultPrevented,
  plainBlankPrevented: evPlainBlank.defaultPrevented,
}));
""")
    assert res == {
        "inputPrevented": False,
        "textNodePrevented": False,
        "plainBlankPrevented": False,
    }


# ---------- C2: 首屏 #dz 拖入选片 + 点击选片 + 格式拒绝 + 空 dataTransfer 安全 ----------


def test_dropzone_selects_video_and_window_does_not_overwrite_drop_effect():
    res = _run_drag_scenario(r"""
const dtOver = { types: ['Files'], files: [], dropEffect: 'copy' };
const evOver = dispatchBubble(nodes.dzIcon, makeEvent('dragover', nodes.dzIcon, dtOver));
const dtDrop = { types: ['Files'], files: [{ name: 'demo.mp4', size: 90603 }] };
const evDrop = dispatchBubble(nodes.dzIcon, makeEvent('drop', nodes.dzIcon, dtDrop));
console.log(JSON.stringify({
  overPrevented: evOver.defaultPrevented,
  overDropEffect: dtOver.dropEffect,
  dropPrevented: evDrop.defaultPrevented,
  selected: State.videoFile ? State.videoFile.name : null,
  scene,
  dzActive: nodes.dz.classList.contains('active'),
}));
""")
    assert res == {
        "overPrevented": True,
        "overDropEffect": "copy",
        "dropPrevented": True,
        "selected": "demo.mp4",
        "scene": "selected",
        "dzActive": False,
    }


def test_click_file_picker_and_unsupported_format_still_work():
    res = _run_drag_scenario(r"""
nodes.dz.click();
nodes.fileInput.files = [{ name: 'picked.mp4', size: 1048576 }];
for (const fn of nodes.fileInput._listeners.change) fn({});
const afterPick = { selected: State.videoFile.name, scene, clicked: nodes.fileInput._clicked };

const dtBad = { types: ['Files'], files: [{ name: 'notes.srt', size: 120 }] };
dispatchBubble(nodes.dz, makeEvent('drop', nodes.dz, dtBad));
console.log(JSON.stringify({
  afterPick,
  selectedAfterBad: State.videoFile.name,
  toastCount: toasts.length,
  lastToast: toasts[toasts.length - 1] || '',
}));
""")
    assert res["afterPick"] == {"selected": "picked.mp4", "scene": "selected", "clicked": 1}
    assert res["selectedAfterBad"] == "picked.mp4"
    assert res["toastCount"] == 1
    assert "字幕文件" in res["lastToast"]


def test_null_data_transfer_does_not_throw():
    res = _run_drag_scenario(r"""
dispatchBubble(nodes.dz, makeEvent('drop', nodes.dz, null));
dispatchBubble(nodes.videoBox, makeEvent('drop', nodes.videoBox, null));
dispatchBubble(headerP, makeEvent('dragenter', headerP, null));
dispatchBubble(headerP, makeEvent('dragover', headerP, null));
dispatchBubble(headerP, makeEvent('drop', headerP, null));
console.log(JSON.stringify({ ok: true, selected: State.videoFile }));
""")
    assert res == {"ok": True, "selected": None}


# ---------- C5: P569 独立继续 (#videoBox 未锁) vs 运行锁定 (#videoBox 已锁) ----------


def test_videobox_drop_when_unlocked_for_p569_solo_resume_keeps_old_job():
    res = _run_drag_scenario(r"""
activeJobs.old = { filename: 'old.mp4', config: {} };
settingsLocked = false;
scene = 'processing';
const dtOver = { types: ['Files'], files: [], dropEffect: 'copy' };
const evOver = dispatchBubble(nodes.videoBox, makeEvent('dragover', nodes.videoBox, dtOver));
const dtDrop = { types: ['Files'], files: [{ name: 'new-video.mp4', size: 90603 }] };
const evDrop = dispatchBubble(nodes.videoBox, makeEvent('drop', nodes.videoBox, dtDrop));
console.log(JSON.stringify({
  overPrevented: evOver.defaultPrevented,
  overDropEffect: dtOver.dropEffect,
  dropPrevented: evDrop.defaultPrevented,
  selected: State.videoFile ? State.videoFile.name : null,
  scene,
  oldJobKept: Boolean(activeJobs.old),
}));
""")
    assert res == {
        "overPrevented": True,
        "overDropEffect": "copy",
        "dropPrevented": True,
        "selected": "new-video.mp4",
        "scene": "selected",
        "oldJobKept": True,
    }


def test_videobox_drop_when_locked_blocks_navigation_without_replacing_file():
    res = _run_drag_scenario(r"""
State.videoFile = { name: 'running.mp4', size: 100 };
settingsLocked = true;
scene = 'processing';
const dtOver = { types: ['Files'], files: [], dropEffect: 'copy' };
const evOver = dispatchBubble(nodes.videoBox, makeEvent('dragover', nodes.videoBox, dtOver));
const dtDrop = { types: ['Files'], files: [{ name: 'intruder.mp4', size: 90603 }] };
const evDrop = dispatchBubble(nodes.videoBox, makeEvent('drop', nodes.videoBox, dtDrop));
console.log(JSON.stringify({
  overPrevented: evOver.defaultPrevented,
  overDropEffect: dtOver.dropEffect,
  dropPrevented: evDrop.defaultPrevented,
  selected: State.videoFile.name,
  scene,
}));
""")
    assert res == {
        "overPrevented": True,
        "overDropEffect": "copy",
        "dropPrevented": True,
        "selected": "running.mp4",
        "scene": "processing",
    }


def test_native_selection_hook_keeps_path_only_for_current_file():
    result = _run_drag_scenario(r"""
const f = {name:'原片.mp4',size:1024};
selectFile(f,'D:\\片源\\原片.mp4');
const native = State.desktopSourcePath;
nodes.fileInput.files = [f];
for (const fn of nodes.fileInput._listeners.change) fn({});
const browser = State.desktopSourcePath;
selectFile(f,'/片源/原片.mp4');
nodes.videoChangeBtn.click();
console.log(JSON.stringify({native,browser,reset:State.desktopSourcePath}));
""")
    assert result == {"native": r"D:\片源\原片.mp4", "browser": None, "reset": None}



def test_native_drop_respects_target_zoom_and_running_state():
    result = _run_drag_scenario(r"""
const drop = path => nativeDrop({payload:{paths:[path],position:{x:120,y:90}}});
drop('C:\\媒体\\拖偏.mp4');
const blank = State.videoFile;
isDropZone = true;
drop('D:\\原片\\片段.mp4');
const selected = State.desktopSourcePath;
settingsLocked = true;
drop('D:\\原片\\运行中.mp4');
console.log(JSON.stringify({blank,selected,final:State.desktopSourcePath,coordinates,copy:nodes.vbSub.textContent}));
""", r"""
let nativeDrop, isDropZone=false, coordinates=[];
const navigator={userAgent:'Windows'};
window.devicePixelRatio=1.5;
window.__TAURI__={event:{listen:(name,fn)=>{if(name==='tauri://drag-drop')nativeDrop=fn;return Promise.resolve()}}};
const document={elementFromPoint:(x,y)=>{coordinates=[x,y];return {closest:()=>isDropZone}}};
""")
    assert result == {"blank": None, "selected": r"D:\原片\片段.mp4",
                      "final": r"D:\原片\片段.mp4", "coordinates": [80, 60], "copy": "视频文件"}


def test_native_picker_keeps_selection_when_cancelled():
    result = _run_drag_scenario(r"""
(async()=>{
  const click=nodes.dz._listeners.click[0];
  await click();
  path=null;
  await click();
  console.log(JSON.stringify({path:State.desktopSourcePath,uploads:nodes.fileInput._clicked||0}));
})();
""", r"""
let path='/Volumes/原片/测试.mov';
window.__TAURI_INTERNALS__={invoke:async (cmd,args)=>cmd==='desktop_pick_video'&&!args.folder?path:null};
""")
    assert result == {"path": "/Volumes/原片/测试.mov", "uploads": 0}
