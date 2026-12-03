"""离线验证 Worker 签发的设备激活凭证。"""

import base64
import hmac
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


DEFAULT_PUBLIC_KEY_B64 = "5jEjZDE8r4adfoyDjBQYJoxKEi5xNsN3r3Z4fGIZBUI="
_FORMAT = "vsub-license-v1"
_DEVICE = re.compile(r"[0-9a-f]{64}")


@dataclass
class LicenseVerificationResult:
    valid: bool
    reason: str
    payload: dict | None = None


def _decode_url(value: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid base64url")
    raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") != value:
        raise ValueError("Noncanonical base64url")
    return raw


def verify_license_data(data, expected_device_hash: str,
                        public_key_b64: str | None = None) -> LicenseVerificationResult:
    if public_key_b64 is None:
        public_key_b64 = os.getenv("VSUB_LICENSE_PUBLIC_KEY", DEFAULT_PUBLIC_KEY_B64)
    try:
        raw_key = base64.b64decode(public_key_b64, validate=True)
        if base64.b64encode(raw_key).decode("ascii") != public_key_b64:
            raise ValueError("Noncanonical public key")
        key = Ed25519PublicKey.from_public_bytes(raw_key)
    except (TypeError, ValueError):
        return LicenseVerificationResult(False, "unconfigured_public_key")

    if not isinstance(data, dict) or data.get("format") != _FORMAT:
        return LicenseVerificationResult(False, "invalid_format")
    try:
        encoded = data["payload_b64"]
        raw_payload = _decode_url(encoded)
        signature = _decode_url(data["signature"])
        if len(signature) != 64:
            return LicenseVerificationResult(False, "invalid_format")
        key.verify(signature, (_FORMAT + "." + encoded).encode("ascii"))
        payload = json.loads(raw_payload.decode("utf-8"))
    except InvalidSignature:
        return LicenseVerificationResult(False, "invalid_signature")
    except (KeyError, ValueError, RecursionError):
        return LicenseVerificationResult(False, "invalid_format")

    if (not isinstance(payload, dict)
            or type(payload.get("version")) is not int or payload["version"] != 1
            or payload.get("product") != "video-subber"
            or not all(isinstance(payload.get(k), str)
                       for k in ("device_hash", "code_label", "activated_at", "issued_at"))
            or not _DEVICE.fullmatch(payload["device_hash"])):
        return LicenseVerificationResult(False, "invalid_format")
    if (not isinstance(expected_device_hash, str) or not _DEVICE.fullmatch(expected_device_hash)
            or not hmac.compare_digest(payload["device_hash"], expected_device_hash)):
        return LicenseVerificationResult(False, "device_mismatch")
    return LicenseVerificationResult(True, "ok", payload)


def verify_license_file(path: Path | str, expected_device_hash: str,
                        public_key_b64: str | None = None) -> LicenseVerificationResult:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return LicenseVerificationResult(False, "not_found")
    except OSError:
        return LicenseVerificationResult(False, "io_error")
    except (ValueError, RecursionError):
        return LicenseVerificationResult(False, "invalid_json")
    return verify_license_data(data, expected_device_hash, public_key_b64)
