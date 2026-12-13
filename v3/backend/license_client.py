"""首次激活走网络，之后每次在本机核验。"""

import http.client
import json
import os
import urllib.error
import urllib.request

from . import license_verify
from .device_id import DeviceIdError, get_device_hash
from .license_store import get_license_path, save_license_data


CUSTOM_LICENSE_API_URL = ""  # 绑定自定义域名后填入完整的 HTTPS 地址。
DEFAULT_WORKERS_DEV_URL = "https://video-subber-license-prod.weiaini0519.workers.dev"


def get_effective_license_api_url() -> str:
    return (
        os.getenv("VSUB_LICENSE_API_URL", "").strip()
        or CUSTOM_LICENSE_API_URL.strip()
        or DEFAULT_WORKERS_DEV_URL.strip()
    ).rstrip("/")


def get_effective_public_key() -> str:
    return os.getenv("VSUB_LICENSE_PUBLIC_KEY") or license_verify.DEFAULT_PUBLIC_KEY_B64


def is_license_enforced() -> bool:
    return bool(get_effective_public_key())


def get_license_status() -> dict:
    if not is_license_enforced():
        return {"enforced": False, "activated": True, "reason": "not_enforced"}
    try:
        device = get_device_hash()
    except DeviceIdError:
        return {"enforced": True, "activated": False, "reason": "device_id_error"}
    try:
        path = get_license_path()
    except OSError:
        return {"enforced": True, "activated": False, "reason": "io_error"}
    result = license_verify.verify_license_file(path, device, get_effective_public_key())
    payload = result.payload or {}
    return {"enforced": True, "activated": result.valid, "reason": result.reason,
            "code_label": payload.get("code_label"), "activated_at": payload.get("activated_at")}


def activate_license(activation_code: str, app_version: str = "") -> tuple[int, dict]:
    code = activation_code.strip() if isinstance(activation_code, str) else ""
    if not 4 <= len(code) <= 128:
        return 400, {"error": "请输入 4～128 个字符的内测激活码。"}
    api_url = get_effective_license_api_url()
    if not api_url:
        return 503, {"error": "激活服务地址尚未配置。"}
    try:
        device = get_device_hash()
    except DeviceIdError:
        return 503, {"error": "暂时无法识别这台电脑，请重试。"}
    body = {"activation_code": code, "device_hash": device, "app_version": app_version}
    try:
        request = urllib.request.Request(api_url + "/v1/activate", method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "TingMo"},
                                         data=json.dumps(body).encode())
        with urllib.request.urlopen(request, timeout=12) as response:
            if response.status != 200:
                return 502, {"error": "激活服务器返回了异常响应。"}
            data = json.loads(response.read(65537))
    except urllib.error.HTTPError as exc:
        with exc:
            messages = {404: "激活码无效，请检查是否输入正确。", 403: "该激活码已停用。",
                        409: "本轮内测名额已满。"}
            if exc.code in messages:
                return exc.code, {"error": messages[exc.code]}
            return 502, {"error": "激活服务暂时不可用，请稍后重试。"}
    except (OSError, http.client.HTTPException):
        return 503, {"error": "无法连接激活服务器，请检查网络或开启代理后重试。"}
    except (ValueError, RecursionError):
        return 502, {"error": "激活服务地址或响应格式有误。"}

    envelope = data.get("license") if isinstance(data, dict) else None
    result = license_verify.verify_license_data(envelope, device, get_effective_public_key())
    if not result.valid:
        return 502, {"error": "这台电脑没能确认激活结果，请重试。"}
    try:
        save_license_data(envelope)
    except OSError:
        return 500, {"error": "没能保存激活结果，请检查磁盘空间和文件夹权限后重试。"}
    return 200, {"ok": True, "activated": True, "already_activated": bool(data.get("already_activated")),
                 "code_label": result.payload["code_label"], "activated_at": result.payload["activated_at"]}
