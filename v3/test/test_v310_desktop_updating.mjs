import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('../frontend/desktop-updating.html', import.meta.url), 'utf8');
const installing = '正在安装新版本，完成后将自动打开…';
const slow = '文件较大，仍在安装中，请再稍候…';
const timedOut = '安装包较大，仍在后台安装。关闭此窗口不会中断安装，安装完成后可重新打开听墨。';

function updatingPage(t) {
  t.mock.timers.enable({apis: ['setTimeout']});
  const message = {textContent: html.match(/<p\b[^>]*>([^<]+)<\/p>/)[1]};
  const close = {hidden: true};
  const invocations = [];
  const window = {__TAURI_INTERNALS__: {invoke: async command => invocations.push(command)}};
  const nodes = {message, close};
  const document = {getElementById: id => nodes[id]};
  const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1] ?? '';
  vm.runInNewContext(script, {window, document, setTimeout, clearTimeout});
  return {message, close, invocations, window, tick: elapsed => t.mock.timers.tick(elapsed)};
}

test('更新页实底铺到窗口边缘', () => {
  const body = html.match(/\bbody\{([^}]+)\}/)[1];
  assert.match(body, /background:var\(--card\)/);
  assert.doesNotMatch(body, /padding:1px|transparent/);
});

test('更新页主卡片以直角贴合窗口四角', () => {
  const main = html.match(/\bmain\s*\{([^}]+)\}/)[1];
  assert.doesNotMatch(main, /\bborder-radius\s*:/);
});

test('Windows 更新等满 45 秒才切换到慢安装提示', t => {
  const {message, close, tick} = updatingPage(t);
  assert.equal(message.textContent, installing);
  tick(44_999);
  assert.equal(message.textContent, installing);
  tick(1);
  assert.equal(message.textContent, slow);
  assert.equal(close.hidden, true);
});

test('Windows 更新满 180 秒才显示关闭，点击交给桌面窗口处理', async t => {
  const {message, close, invocations, tick} = updatingPage(t);
  tick(179_999);
  assert.equal(close.hidden, true);
  tick(1);
  assert.equal(message.textContent, timedOut);
  assert.equal(close.hidden, false);
  assert.match(html, /<button\b[^>]*id="close"[^>]*\bhidden\b[^>]*>关闭<\/button>/);
  await close.onclick();
  assert.deepEqual(invocations, ['close_update_window']);
});

test('重试从本轮安装重新计时', t => {
  const {message, close, window, tick} = updatingPage(t);
  tick(45_000);
  assert.equal(message.textContent, slow);
  window.beginInstallWait();
  assert.equal(message.textContent, installing);
  tick(134_999);
  assert.equal(message.textContent, slow);
  tick(1);
  assert.equal(close.hidden, true);
  tick(45_000);
  assert.equal(message.textContent, timedOut);
});
