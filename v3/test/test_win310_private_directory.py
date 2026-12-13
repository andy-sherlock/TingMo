"""Windows 安装资料目录：创建子目录时继承私有授权，不修改已存在的权限。"""

from pathlib import Path

import pytest

from backend import runtime_paths


_ACCOUNT = "S-1-5-21-123-456-789-1001"
_SYSTEM = "S-1-5-18"
_ADMIN = "S-1-5-32-544"
_OWNER_RIGHTS = "S-1-3-4"


def test_installed_child_inherits_checked_account_permissions(tmp_path, monkeypatch):
    data = tmp_path / "Data"
    data.mkdir()
    child = data / "jobs" / "item"
    created = {}
    mkdir = Path.mkdir

    def track_mkdir(path, mode=0o777, **kwargs):
        mkdir(path, mode, **kwargs)
        created[path] = mode

    def access(path):
        assert path.exists()
        # Python 3.12.4+ 的 0o700 使用 Owner Rights，而非安装器的账户规则。
        allowed = _OWNER_RIGHTS if created.get(path) == 0o700 else _ACCOUNT
        return _ACCOUNT, {allowed, _SYSTEM, _ADMIN}

    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    monkeypatch.setattr(runtime_paths, "_windows_account_sid", lambda: _ACCOUNT)
    monkeypatch.setattr(runtime_paths, "_windows_path_access", access)
    monkeypatch.setattr(Path, "mkdir", track_mkdir)

    runtime_paths.check_installed_directory(child, create=True)

    assert set(created) == {child.parent, child}


@pytest.mark.parametrize("owner, extra", [(_ADMIN, None), (_ACCOUNT, "S-1-1-0")])
def test_existing_untrusted_directory_does_not_get_new_files(tmp_path, monkeypatch, owner, extra):
    data = tmp_path / "Data"
    shared = data / "jobs"
    shared.mkdir(parents=True)
    original = shared / "已有资料.txt"
    original.write_text("保留", encoding="utf-8")
    monkeypatch.setattr(runtime_paths, "installed_data_dir", lambda: data)
    monkeypatch.setattr(runtime_paths, "_windows_account_sid", lambda: _ACCOUNT)
    allowed = {_ACCOUNT, _SYSTEM, _ADMIN}

    def access(path):
        if path == shared:
            return owner, (allowed | {extra}) if extra else allowed
        return _ACCOUNT, allowed

    monkeypatch.setattr(runtime_paths, "_windows_path_access", access)
    with pytest.raises(PermissionError, match="当前 Windows 账户"):
        runtime_paths.check_installed_directory(shared / "item", create=True)

    assert not (shared / "item").exists()
    assert original.read_text(encoding="utf-8") == "保留"
