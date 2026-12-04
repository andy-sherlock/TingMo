"""读取设备标识，只对外使用加盐后的哈希。"""

import hashlib
import os
import re
import subprocess
import sys

from .runtime_paths import subprocess_no_window_kwargs


DEVICE_HASH_SALT = "video-subber:v3.09.5:device-v1:"


class DeviceIdError(RuntimeError):
    pass


def get_raw_device_id() -> tuple[str, str]:
    try:
        if sys.platform == "darwin":
            system_ioreg = "/usr/sbin/ioreg"
            ioreg = system_ioreg if os.path.isfile(system_ioreg) else "ioreg"
            result = subprocess.run(
                [ioreg, "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True, check=True, timeout=5,
                **subprocess_no_window_kwargs(),
            )
            match = re.search(rb'"IOPlatformUUID"\s*=\s*"([^"]+)"', result.stdout)
            raw = match.group(1).decode("ascii") if match else ""
            tag = "macos"
        elif sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
            ) as key:
                raw, _ = winreg.QueryValueEx(key, "MachineGuid")
            tag = "windows"
        else:
            raise DeviceIdError("当前平台不支持设备识别。")
    except (OSError, subprocess.SubprocessError, UnicodeError, ImportError):
        raise DeviceIdError("无法读取设备标识。") from None
    if not isinstance(raw, str) or not raw.strip():
        raise DeviceIdError("设备标识为空。")
    return tag, raw.strip().lower()


def compute_device_hash(platform_tag: str, raw_id: str) -> str:
    return hashlib.sha256(f"{DEVICE_HASH_SALT}{platform_tag}:{raw_id}".encode()).hexdigest()


def get_device_hash() -> str:
    return compute_device_hash(*get_raw_device_id())
