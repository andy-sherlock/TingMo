"""P383: 版本号防分叉闸门（后端两段式 ↔ 桌面壳三段式，对应同一版本）。

后端保留两段式版本号。带前导零的次版本放到桌面壳末位（3.09 → 3.0.9）。
其余次版本保留在第二位，末位补零（3.10 → 3.10.0）。Cargo 与 Tauri 的版本必须字面一致。
"""
import json
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent


class VersionConsistencyTest(unittest.TestCase):
    def test_backend_and_desktop_shell_agree_on_version(self):
        with open(ROOT / "pyproject.toml", "rb") as f:
            py_ver = tomllib.load(f)["project"]["version"]
        with open(ROOT / "src-tauri" / "Cargo.toml", "rb") as f:
            cargo_ver = tomllib.load(f)["package"]["version"]
        with open(ROOT / "src-tauri" / "tauri.conf.json", encoding="utf-8") as f:
            tauri_ver = json.load(f)["version"]
        # 桌面壳两处都是 Rust/Tauri 元数据，必须字面一致
        self.assertEqual(cargo_ver, tauri_ver,
                         f"桌面壳 Cargo={cargo_ver} 与 tauri={tauri_ver} 分叉")
        parts = py_ver.split(".")
        self.assertEqual(len(parts), 2,
                         f"后端版本应为两段式 3.XX，实际 {py_ver}")
        minor = int(parts[1])
        if parts[1].startswith("0"):
            expected_shell = f"{parts[0]}.0.{minor}"
        else:
            expected_shell = f"{parts[0]}.{minor}.0"
        self.assertEqual(cargo_ver, expected_shell,
                         f"后端 {py_ver} 应对应桌面壳 {expected_shell}，实际 {cargo_ver}")


if __name__ == "__main__":
    unittest.main()
