import base64
import json
import subprocess
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from backend.license_verify import LicenseVerificationResult, verify_license_data, verify_license_file


ROOT = Path(__file__).resolve().parents[2]
DEVICE = "a1" * 32
FORMAT = "vsub-license-v1"
PAYLOAD = dict(version=1, product="video-subber", code_label="首轮内测", device_hash=DEVICE,
               activated_at="2026-12-01T01:00:00.000Z", issued_at="2026-12-01T02:00:00.000Z")


def b64url(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@pytest.fixture
def keys():
    private = Ed25519PrivateKey.generate()
    public = base64.b64encode(private.public_key().public_bytes_raw()).decode("ascii")
    return private, public


def issue(private, payload=PAYLOAD):
    encoded = b64url(json.dumps(payload, ensure_ascii=False).encode())
    sig = private.sign((FORMAT + "." + encoded).encode("ascii"))
    return dict(format=FORMAT, payload_b64=encoded, signature=b64url(sig))


def test_valid_file_and_environment_key(keys, tmp_path, monkeypatch):
    private, public = keys
    path = tmp_path / "license.json"
    path.write_text(json.dumps(issue(private)), encoding="utf-8")
    monkeypatch.setenv("VSUB_LICENSE_PUBLIC_KEY", public)
    assert verify_license_file(path, DEVICE) == LicenseVerificationResult(True, "ok", PAYLOAD)
    assert verify_license_file(path, DEVICE, "").reason == "unconfigured_public_key"


def test_real_worker_signature(keys):
    private, public = keys
    der = private.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    script = """
      import { readFileSync } from 'node:fs';
      import { signLicensePayload } from './license-server/src/worker.js';
      const { payload, key } = JSON.parse(readFileSync(0, 'utf8'));
      console.log(JSON.stringify(await signLicensePayload(payload, key)));
    """
    output = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT,
                            input=json.dumps(dict(payload=PAYLOAD, key=base64.b64encode(der).decode())),
                            text=True, capture_output=True, check=True)
    assert verify_license_data(json.loads(output.stdout), DEVICE, public) == LicenseVerificationResult(
        True, "ok", PAYLOAD)


@pytest.mark.parametrize("case,reason", [
    ("payload", "invalid_signature"), ("signature", "invalid_signature"),
    ("other_key", "invalid_signature"), ("other_device", "device_mismatch"),
    ("bad_key", "unconfigured_public_key"), ("short_key", "unconfigured_public_key"),
    ("empty_key", "unconfigured_public_key"),
])
def test_rejections(keys, case, reason):
    private, public = keys
    data = issue(private)
    expected = DEVICE
    if case == "payload":
        data["payload_b64"] = issue(private, {**PAYLOAD, "code_label": "另一轮"})["payload_b64"]
    elif case == "signature":
        sig = bytearray(base64.urlsafe_b64decode(data["signature"] + "=="))
        sig[0] ^= 1
        data["signature"] = b64url(sig)
    elif case == "other_device":
        expected = "f" * 64
    elif case == "other_key":
        public = base64.b64encode(Ed25519PrivateKey.generate().public_key().public_bytes_raw()).decode()
    else:
        public = {"bad_key": "!!!", "short_key": "YQ==", "empty_key": ""}[case]
    assert verify_license_data(data, expected, public) == LicenseVerificationResult(False, reason)


@pytest.mark.parametrize("overrides", [
    {"version": 2}, {"version": True}, {"version": 1.0}, {"product": "other"},
    {"device_hash": "F" * 64}, {"device_hash": "a" * 63}, {"code_label": None},
])
def test_signed_invalid_fields(keys, overrides):
    private, public = keys
    assert verify_license_data(issue(private, PAYLOAD | overrides), DEVICE, public).reason == "invalid_format"


@pytest.mark.parametrize("overrides", [
    {"format": "other"}, {"payload_b64": "YQ=="}, {"payload_b64": "YR"},
    {"signature": "+/8"}, {"signature": "YQ"}, {"signature": None},
])
def test_invalid_envelope(keys, overrides):
    private, public = keys
    assert verify_license_data(issue(private) | overrides, DEVICE, public).reason == "invalid_format"


def test_file_errors(keys, tmp_path):
    _, public = keys
    path = tmp_path / "license.json"
    assert verify_license_file(path, DEVICE, public).reason == "not_found"
    path.write_bytes(b"{")
    assert verify_license_file(path, DEVICE, public).reason == "invalid_json"
