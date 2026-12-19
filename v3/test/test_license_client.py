import base64
import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from fastapi.testclient import TestClient

from backend import device_id, license_client, license_store, license_verify, main
from backend.license_verify import DEFAULT_PUBLIC_KEY_B64 as EMBEDDED_PUBLIC_KEY_B64


CODE = "STEP4-TEST-CODE"
DEVICE = "cd" * 32
ROUTES = ("/api/jobs", "/api/jobs/abc/resume", "/api/download-video")


@pytest.mark.parametrize("platform,tag,expected_ioreg", [
    ("darwin", "macos", "/usr/sbin/ioreg"),
    ("darwin", "macos", "ioreg"),
    ("win32", "windows", None),
])
def test_native_identifiers(monkeypatch, platform, tag, expected_ioreg):
    monkeypatch.setattr(sys, "platform", platform)
    if tag == "macos":
        monkeypatch.setenv("PATH", "/usr/bin:/bin")
        monkeypatch.setattr(os.path, "isfile", lambda path: path == expected_ioreg)

        def run(command, **kwargs):
            assert command == [expected_ioreg, "-rd1", "-c", "IOPlatformExpertDevice"]
            return SimpleNamespace(stdout=b'    "IOPlatformUUID" = "  AB-CD  "')
        monkeypatch.setattr(subprocess, "run", run)
    else:
        def open_key(root, path, reserved, view):
            assert (root, path, reserved, view) == (7, r"SOFTWARE\Microsoft\Cryptography", 0, 0x20119)
            return nullcontext("key")

        def query(key, name):
            assert (key, name) == ("key", "MachineGuid")
            return " AB-CD ", 1
        winreg = SimpleNamespace(HKEY_LOCAL_MACHINE=7, KEY_READ=0x20019, KEY_WOW64_64KEY=0x100,
                                 OpenKey=open_key, QueryValueEx=query)
        monkeypatch.setitem(sys.modules, "winreg", winreg)
    assert device_id.get_raw_device_id() == (tag, "ab-cd")
    expected = hashlib.sha256(f"video-subber:v3.09.5:device-v1:{tag}:ab-cd".encode()).hexdigest()
    assert device_id.get_device_hash() == expected


@pytest.mark.parametrize("platform,output", [("darwin", b""), ("darwin", None), ("win32", None),
                                             ("linux", None)])
def test_device_failure(monkeypatch, platform, output):
    monkeypatch.setattr(sys, "platform", platform)

    def read(*args, **kwargs):
        if output is None:
            raise PermissionError
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(subprocess, "run", read)
    monkeypatch.setitem(sys.modules, "winreg", SimpleNamespace(
        HKEY_LOCAL_MACHINE=0, KEY_READ=1, KEY_WOW64_64KEY=2, OpenKey=read))
    with pytest.raises(device_id.DeviceIdError):
        device_id.get_device_hash()


@pytest.mark.parametrize("platform,appdata,subdir", [
    ("darwin", "", "Library/Application Support"), ("win32", "custom", "custom"),
    ("win32", "", "AppData/Roaming"), ("linux", "", ".config")])
def test_store_paths(monkeypatch, tmp_path, platform, appdata, subdir):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("APPDATA", str(tmp_path / appdata) if appdata else "")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert license_store.default_license_path() == tmp_path / subdir / "TingMo/license.json"
    assert license_store.legacy_license_path() == tmp_path / subdir / "VideoSubber/license.json"


def test_atomic_store(monkeypatch):
    envelope = dict(format="fmt", payload_b64="payload", signature="sig")
    target = license_store.save_license_data(dict(envelope, activation_code=CODE))
    assert json.loads(target.read_text()) == envelope
    if os.name == "posix":
        assert target.stat().st_mode & 0o777 == 0o600

    def fail_replace(source, dest):
        assert dest == target and source.parent == dest.parent and source != dest
        assert json.loads(source.read_text())["signature"] == "new"
        raise PermissionError

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(PermissionError):
        license_store.save_license_data(dict(envelope, signature="new"))
    assert json.loads(target.read_text()) == envelope
    assert list(target.parent.iterdir()) == [target]
    assert license_verify.verify_license_file(target.parent, DEVICE).reason == "io_error"


def test_key_policy_and_invalid_input(monkeypatch):
    monkeypatch.setenv("VSUB_LICENSE_PUBLIC_KEY", "")
    monkeypatch.setattr(license_verify, "DEFAULT_PUBLIC_KEY_B64", "")
    assert license_client.get_license_status() == dict(enforced=False, activated=True, reason="not_enforced")
    monkeypatch.setattr(license_verify, "DEFAULT_PUBLIC_KEY_B64", "invalid-key")
    assert license_client.is_license_enforced()
    monkeypatch.setattr(license_client, "get_device_hash", lambda: DEVICE)
    assert not license_client.get_license_status()["activated"]
    for code in (None, 1234, "   ", "abc", "x" * 129):
        assert license_client.activate_license(code)[0] == 400

    def unavailable():
        raise device_id.DeviceIdError
    monkeypatch.setattr(license_client, "get_device_hash", unavailable)
    assert license_client.get_license_status()["reason"] == "device_id_error"


def test_embedded_default_public_key_is_valid_and_enforces_gate(monkeypatch):
    monkeypatch.setattr(main, "LICENSE_GATE_ENABLED", True)
    assert EMBEDDED_PUBLIC_KEY_B64
    raw_key = base64.b64decode(EMBEDDED_PUBLIC_KEY_B64, validate=True)
    assert len(raw_key) == 32
    Ed25519PublicKey.from_public_bytes(raw_key)

    monkeypatch.setattr(license_verify, "DEFAULT_PUBLIC_KEY_B64", EMBEDDED_PUBLIC_KEY_B64)
    monkeypatch.setattr(license_client, "get_device_hash", lambda: DEVICE)
    assert not license_store.get_license_path().exists()
    assert license_client.is_license_enforced() is True
    status = license_client.get_license_status()
    assert status["activated"] is False
    assert status["reason"] == "not_found"

    response = TestClient(main.app).post("/api/jobs", json={})
    assert response.status_code == 403
    assert response.json()["error"] == "license_required"


@pytest.mark.parametrize("env_url,custom_url,expected_url", [
    (None, "", "https://video-subber-license-prod.weiaini0519.workers.dev"),
    ("  ", " https://license.example.com/// ", "https://license.example.com"),
    (" https://override.example.com/// ", "https://license.example.com", "https://override.example.com"),
])
def test_activation_url_priority(monkeypatch, env_url, custom_url, expected_url):
    monkeypatch.delenv("VSUB_LICENSE_API_URL", raising=False)
    if env_url is not None:
        monkeypatch.setenv("VSUB_LICENSE_API_URL", env_url)
    if custom_url:
        monkeypatch.setattr(license_client, "CUSTOM_LICENSE_API_URL", custom_url)
    monkeypatch.setattr(license_client, "get_device_hash", lambda: DEVICE)
    requested_urls = []

    def urlopen(request, *, timeout):
        requested_urls.append(request.full_url)
        raise ConnectionRefusedError

    monkeypatch.setattr(license_client.urllib.request, "urlopen", urlopen)
    license_client.activate_license(CODE)
    assert requested_urls == [expected_url + "/v1/activate"]


def test_activation_without_configured_url(monkeypatch):
    monkeypatch.setenv("VSUB_LICENSE_API_URL", " ")
    monkeypatch.setattr(license_client, "CUSTOM_LICENSE_API_URL", " ")
    monkeypatch.setattr(license_client, "DEFAULT_WORKERS_DEV_URL", " ")
    monkeypatch.setattr(license_client, "get_device_hash", lambda: pytest.fail("没有激活地址时读取了设备标识"))
    assert license_client.activate_license(CODE) == (503, {"error": "激活服务地址尚未配置。"})


def b64url(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@pytest.fixture
def activation(monkeypatch):
    monkeypatch.setattr(main, "LICENSE_GATE_ENABLED", True)
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes_raw()
    monkeypatch.setenv("VSUB_LICENSE_PUBLIC_KEY", base64.b64encode(public).decode())
    monkeypatch.setattr(license_client, "get_device_hash", lambda: DEVICE)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            code = body["activation_code"]
            errors = {"invalid": (404, "invalid_code"), "disabled": (403, "code_disabled"),
                      "quota": (409, "quota_full")}
            status, error = errors.get(code, (200, None))
            if error:
                data = {"error": error}
            else:
                payload = dict(version=1, product="video-subber", code_label="内测",
                               device_hash=DEVICE if code != "other" else "00" * 32,
                               activated_at="2026-12-01", issued_at="2026-12-01")
                encoded = b64url(json.dumps(payload).encode())
                signature = private.sign(("vsub-license-v1." + encoded).encode())
                data = dict(already_activated=True, license=dict(
                    format="vsub-license-v1", payload_b64=encoded, activation_code=code,
                    signature=b64url(bytes(64) if code == "forged" else signature)))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            pass

    @contextmanager
    def serve():
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler, bind_and_activate=False)
        thread = None
        try:
            try:
                server.server_bind()
            except PermissionError:
                # 沙箱禁止监听 TCP 时，仍由同一 HTTP 服务器处理真实字节流。
                port = 1

                def connect(conn):
                    assert conn.host == "127.0.0.1" and conn.port == port
                    if server.fileno() == -1:
                        raise ConnectionRefusedError
                    conn.sock, peer = socket.socketpair()
                    server.process_request(peer, ("127.0.0.1", 0))
                monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)
            else:
                server.server_activate()
                port = server.server_port
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
            monkeypatch.setenv("no_proxy", "127.0.0.1")
            monkeypatch.setenv("VSUB_LICENSE_API_URL", f"http://127.0.0.1:{port}/")
            yield
        finally:
            if thread:
                server.shutdown()
                thread.join()
            server.server_close()

    return TestClient(main.app), serve, calls


def test_offline_activation_and_tamper(activation, monkeypatch):
    client, serve, calls = activation
    status = client.get("/api/license/status").json()
    assert status["enforced"] and not status["activated"]
    for route in ROUTES:
        result = client.post(route, json={})
        assert result.status_code == 403 and result.json()["error"] == "license_required"
    with serve():
        result = client.post("/api/license/activate", json={"activation_code": " " + CODE + " "})
    assert calls == [("/v1/activate", dict(activation_code=CODE, device_hash=DEVICE,
                                            app_version=main._detect_version()))]
    assert result.status_code == 200 and result.json() == dict(ok=True, activated=True,
            already_activated=True, code_label="内测", activated_at="2026-12-01")
    path = license_store.get_license_path()
    assert CODE not in path.read_text()
    monkeypatch.setattr(license_client.urllib.request, "urlopen",
                        lambda *args, **kwargs: pytest.fail("离线检查尝试联网"))
    assert client.get("/api/license/status").json()["activated"]
    assert client.post("/api/jobs", json={}).status_code == 400
    envelope = json.loads(path.read_text())
    path.write_text(json.dumps(dict(envelope, signature=b64url(bytes(64)))))
    status = client.get("/api/license/status").json()
    assert not status["activated"] and status["reason"] == "invalid_signature"
    assert client.post("/api/jobs", json={}).status_code == 403


def test_legacy_file_remains_activated_offline_and_new_activation_uses_tingmo(
        activation, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    client, serve, _ = activation
    with serve():
        assert license_client.activate_license(CODE)[0] == 200
    signed = json.loads(license_store.get_license_path().read_text(encoding="utf-8"))
    monkeypatch.setattr(license_store, "LICENSE_FILE_PATH", None)
    legacy = license_store.legacy_license_path()
    license_store.save_license_data(signed, legacy)
    branded = license_store.default_license_path()
    with monkeypatch.context() as offline:
        offline.setattr(license_client.urllib.request, "urlopen",
                        lambda *_a, **_kw: pytest.fail("离线检查尝试联网"))
        assert client.get("/api/license/status").json()["activated"]
        assert not branded.exists()
    with serve():
        status, result = license_client.activate_license(CODE)
    assert status == 200 and result["already_activated"]
    assert license_store.get_license_path() == branded
    assert branded.is_file() and legacy.is_file()


@pytest.mark.parametrize("code,status,error", [
    ("invalid", 404, "激活码无效，请检查是否输入正确。"), ("disabled", 403, "该激活码已停用。"),
    ("quota", 409, "本轮内测名额已满。"), ("forged", 502, "这台电脑没能确认激活结果，请重试。"),
    ("other", 502, "这台电脑没能确认激活结果，请重试。")])
def test_activation_rejected(activation, code, status, error):
    client, serve, _ = activation
    with serve():
        result = client.post("/api/license/activate", json={"activation_code": code})
    assert result.status_code == status and result.json()["error"] == error
    assert not license_store.get_license_path().exists()


def test_network_unavailable(activation):
    client, serve, _ = activation
    with serve():
        pass
    result = client.post("/api/license/activate", json={"activation_code": CODE})
    assert result.status_code == 503 and result.json()["error"] == "无法连接激活服务器，请检查网络或开启代理后重试。"
    assert not license_store.get_license_path().exists()


def test_modal_and_inline_scripts():
    html = (Path(__file__).resolve().parents[1] / "frontend/index.html").read_text()
    modal = re.search(r'<dialog\b[^>]*id="licenseModal".*?</dialog>', html, re.S).group()

    class Inputs(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "input":
                inputs.append(dict(attrs))
    inputs = []
    Inputs().feed(modal)
    assert len(inputs) == 1 and inputs[0]["id"] == "licenseCodeInput"
    assert inputs[0].get("type", "text") == "text"
    assert '<button id="licenseEntryBtn" type="button" hidden>内测激活</button>' in html
    assert '<button id="licenseCancelBtn" type="button">稍后再说</button>' in modal
    for name in ("licenseSubmitBtn", "licenseErrorMsg"):
        assert f'id="{name}"' in modal
    scripts = re.findall(r"<script\b(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    assert scripts
    for script in scripts:
        subprocess.run(["node", "--check"], input=script, text=True, check=True)


def test_license_entry_job_gate_and_activation():
    html = (Path(__file__).resolve().parents[1] / "frontend/index.html").read_text()
    start_job = html[html.index("async function startJob()"):
                     html.index("sbtn.addEventListener('click',()=>{")]
    license_script = html[html.index("function showLicenseModal()"):
                          html.index("</script>", html.index("function showLicenseModal()"))]
    script = """
const assert = require('node:assert/strict');
const document = new EventTarget(), form = new EventTarget(), cancel = new EventTarget();
const entry = Object.assign(new EventTarget(), {hidden:true});
const modal = Object.assign(new EventTarget(), {open:false,showModal(){this.open=true},close(){this.open=false}});
const input = Object.assign(new EventTarget(), {value:' test ',focus(){}});
const button = {disabled:false};
const message = {set innerHTML(value){throw Error('需要用纯文本显示')}};
const box = {}, sbtn = {toggleAttribute(){},setAttribute(){}}, video = {name:'已选视频.mp4'};
const State = {videoFile:video,settings:{outputMode:'burn'}};
const genericNode = Object.assign(new EventTarget(),{close(){}});
const $ = id => ({licenseModal:modal,licenseEntryBtn:entry,licenseCancelBtn:cancel,licenseForm:form,
  licenseCodeInput:input,licenseSubmitBtn:button,licenseErrorMsg:message,vbSub:box})[id]||genericNode;
const selectedLanguage=()=>'en',effectiveOutputMode=()=>'burn';
const envRuntimeBlocked=()=>false, envNeedsPrepare=()=>false;
const desktopInvoke=null, startupSettingsBaseline=null, configNeedsSave=false;
let _backendReachable, desktopClosing=false;
const mountSettingsDrawer=()=>{},loadLocalConfig=()=>{},getSimulateParam=()=>'';
const renderEnv=()=>{},fetchModelStatus=async()=>{},restoreActiveJobsAtStartup=()=>{};
const updateBackendLists=()=>{},fetchWithTimeout=(...args)=>global.fetch(...args);
let gateCalls=0;
const startGate=async()=>{gateCalls++;return null};
""" + start_job + license_script + """
(async()=>{
  let calls=0, requests=0, finish, status={license_gate_enabled:true,enforced:true,activated:false};
  global.fetch=async(path,opts)=>{
    requests++;
    if(path.startsWith('/api/health'))return {ok:true,json:async()=>({ok:true,version:'3.10',startup:'complete',environment:{}})};
    if(path==='/api/backends')return {ok:true,json:async()=>({llm:[]})};
    if(path==='/api/license/status'){
      assert.equal(opts.cache,'no-store');
      return {ok:true,json:async()=>status};
    }
    assert.equal(path,'/api/license/activate');
    assert.deepEqual(JSON.parse(opts.body),{activation_code:calls ? 'retry' : 'test'});
    calls++;
    return new Promise(resolve=>{finish=resolve});
  };
  document.dispatchEvent(new Event('DOMContentLoaded'));
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(modal.open,false);
  assert.equal(entry.hidden,false);
  assert.equal(licenseBlocked,true);
  for(const [enforced,activated,blocked] of [[true,true,false],[false,false,false],[true,false,true]]){
    status={license_gate_enabled:true,enforced,activated};
    await checkLicenseStatus();
    assert.equal(modal.open,false);
    assert.equal(entry.hidden,!blocked);
    assert.equal(licenseBlocked,blocked);
  }
  entry.dispatchEvent(new Event('click'));
  assert.equal(modal.open,true);
  assert.equal(modal.dispatchEvent(new Event('cancel',{cancelable:true})),true);
  const event={preventDefault(){}};
  const first=submitLicense(event);
  assert.equal(button.disabled,true);
  assert.equal(button.textContent,'激活中…');
  cancel.dispatchEvent(new Event('click'));
  assert.equal(modal.open,false);
  entry.dispatchEvent(new Event('click'));
  assert.equal(form.dispatchEvent(new Event('submit',{cancelable:true})),false);
  assert.equal(calls,1);
  const text='<b>服务器消息</b>';
  finish({ok:false,json:async()=>({error:text})});
  await first;
  assert.equal(message.textContent,text);
  assert.equal(button.disabled,false);
  assert.equal(button.textContent,'激活');
  assert.equal(modal.open,true);
  input.value='retry';
  input.dispatchEvent(new Event('input'));
  assert.equal(message.textContent,'');
  message.textContent=text; // 独立验证重新打开弹窗时也能清除旧报错。
  cancel.dispatchEvent(new Event('click'));
  assert.equal(modal.open,false);
  assert.equal(entry.hidden,false);
  const beforeStart=requests;
  await startJob();
  assert.equal(requests,beforeStart);
  assert.equal(gateCalls,0);
  assert.equal(box.videoChoice,undefined);
  assert.equal(modal.open,true);
  assert.equal(message.textContent,'');
  const retry=submitLicense(event);
  finish({ok:true,json:async()=>({activated:true})});
  await retry;
  assert.equal(button.disabled,false);
  assert.equal(button.textContent,'激活');
  assert.equal(modal.open,false);
  assert.equal(entry.hidden,true);
  assert.equal(licenseBlocked,false);
  assert.equal(input.value,'');
  assert.equal(State.videoFile,video);
  assert.deepEqual(State.settings,{outputMode:'burn'});
  await startJob();
  assert.equal(gateCalls,1);
  assert.equal(modal.open,false);
})().catch(err=>{console.error(err);process.exitCode=1});
"""
    subprocess.run(["node"], input=script, text=True, check=True)
