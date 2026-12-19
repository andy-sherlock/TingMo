"""第 21 次内测。只使用隔离安装样本、离线模板和模拟的桌面窗口。"""

from pathlib import Path
import sys

from test.test_v310b_packaging_runtime import packaging_project


V3 = Path(__file__).resolve().parents[1]
SRC = V3 / "src-tauri/src"


def test_windows_packaging_only_prunes_torch_development_headers(packaging_project, monkeypatch, capsys):
    root, entry, build = packaging_project
    monkeypatch.setattr(sys, "platform", "win32")
    generate = build.side_effect
    headers = ["torch/include/api.h", "torch/include/sub/module.hpp", "torch/include/cuda/test.cuh"]
    runtime = ["torch/include/LICENSE", "torch/include/header.py", "torch/include/ops.dll",
               "torch/include/x.so", "torch/include/lib.pyd", "torch/__init__.py",
               "torch/lib/torch_cpu.dll", "torch-1.dist-info/METADATA", "other/include/api.h",
               "torch/runtime.h"]

    def generate_with_headers(cmd, **kwargs):
        generate(cmd, **kwargs)
        internal = Path(cmd[cmd.index("--distpath") + 1]) / "tingmo-backend/_internal"
        for name in headers + runtime:
            item = internal / name
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(b"test")

    build.side_effect = generate_with_headers
    entry()
    output = root / "src-tauri/resources/backend-dist/_internal"
    assert all(not (output / name).exists() for name in headers)
    assert all((output / name).read_bytes() == b"test" for name in runtime)
    log = capsys.readouterr().out
    assert "torch/include" in log and "3 个" in log and "12 字节" in log


def test_main_first_frame_and_wakeup_do_not_affect_auxiliary_windows():
    source = (SRC / "main.rs").read_text(encoding="utf-8")
    main = source.split("fn main() {", 1)[1].split("mod tests {", 1)[0]
    builder = main.split('desktop_webview(app, "main"', 1)[1].split(".build()?", 1)[0]
    assert ".visible(false)" in builder and ".background_color(" in builder
    assert "desktop_mark_first_frame_ready" in main.split("generate_handler![", 1)[1]
    assert "Duration::from_millis(2500)" in main
    assert ".visible(false)" not in main.split("claim_instance(intent", 1)[1].split("let claimed", 1)[0]
    wake = source.split('fn on_message(', 1)[1].split("pub(super) fn listen(", 1)[0]
    assert "SW_MAXIMIZE" not in wake and "foreground(&window)" in wake
    foreground = source.split("fn foreground(", 1)[1].split("\n}", 1)[0]
    assert foreground.index("FirstFrame") < foreground.index(".show()")
    assert foreground.index(".unminimize()") < foreground.index(".show()") < foreground.index(".set_focus()")
    assert ".maximize()" not in foreground


def test_installation_routes_subfolder_and_embeds_video_checksums(tmp_path):
    import hashlib
    from test.test_win310_stage1a_install_webview2 import installer

    template = installer()
    layout = template.LAYOUT.split("Function TingMoPrepareLayout\n")[1].split("FunctionEnd")[0]
    assert layout.index("--tingmo-setup prepare") < layout.index(r'$INSTDIR "$4\TingMo\App"')
    assert "$0 = 10" in layout
    assert "GetFullPathName" not in layout
    for name in ["ffmpeg.exe", "ffprobe.exe"]:
        (tmp_path / name).write_bytes(name.encode())
    publish = template.publish_script(tmp_path)
    for name in ["ffmpeg.exe", "ffprobe.exe"]:
        assert hashlib.sha256(name.encode()).hexdigest() in publish


def test_installer_honours_nested_location_even_when_selection_ends_in_tingmo():
    from test.test_win310_stage1a_install_webview2 import installer

    layout = installer().LAYOUT.split("Function TingMoPrepareLayout\n")[1].split("FunctionEnd")[0]
    # 原生助手返回 10 时，安装器只执行一次追加，不按父目录的名字裁掉一层。
    before, nested = layout.split("${AndIf} $0 = 10")
    assert r'StrCpy $4 "$INSTDIR" -4' in before
    assert '--tingmo-setup prepare "$INSTDIR" "$UpdateMode" "$TingMoExisting"' in before
    destination = nested.split('StrCpy $INSTDIR "', 1)[1].split('"', 1)[0]
    assert destination.replace("$4", r"G:\TingMo") == r"G:\TingMo\TingMo\App"
    assert nested.index("StrCpy $0 0") < nested.index("${EndIf}") < nested.index("TINGMO_CHECK_LAYOUT")


def test_installer_log_uses_one_local_start_time_and_process_id():
    hooks = (V3 / "src-tauri/windows/installer-hooks.nsh").read_text(encoding="utf-8")
    first = hooks.split('${If} $TingMoStartTick == ""', 1)[1].split("${EndIf}", 1)[0]
    assert '${GetTime} "" "L" $4 $5 $6 $1 $2 $7 $8' in first
    assert first.index("${GetTime}") < first.index("GetCurrentProcessId() i .r1")
    assert 'StrCpy $TingMoTraceName "$6-$5-$4_$2$7$8-$1"' in first
    assert '--tingmo-setup install-log "$INSTDIR" "$TingMoTraceName"' in hooks
    assert "utc_ms=$3" in hooks and "duration_ms=$2" in hooks


def test_full_removal_is_confirmed_by_native_code_before_registry_cleanup():
    from test.test_win310_stage1a_install_webview2 import installer

    template = installer()
    remove = template.LAYOUT.split("Function un.TingMoRemoveProgram\n")[1].split("FunctionEnd")[0]
    assert 'SetOutPath "$PLUGINSDIR"' in remove
    assert "$TingMoRemoval = 44" in remove
    assert '--tingmo-setup remove "$INSTDIR" "$TingMoRemoval"' in remove
    assert r'DeleteRegKey HKCU "Software\tingmo"' in template.REGISTRY_CLEANUP
    assert 'DeleteRegKey HKCU "${UNINSTKEY}"' in template.REGISTRY_CLEANUP
    assert 'DeleteRegKey HKCU "${MANUPRODUCTKEY}"' in template.REGISTRY_CLEANUP


def test_native_probe_and_main_choices_do_not_launch_an_inventory_process():
    maintenance = (SRC / "maintenance.rs").read_text(encoding="utf-8")
    assert "tasklist.exe" not in maintenance and "USERNAME eq" not in maintenance
    assert "CreateToolhelp32Snapshot" in maintenance and "QueryFullProcessImageNameW" in maintenance
    assert "wait_exclusive_instance_at(install, Duration::ZERO)" in maintenance
    assert "--uninstall-inventory" not in maintenance and "--uninstall-cleanup" not in maintenance
    assert "Duration::from_secs(1800)" not in maintenance
    assert ".background_color(" in maintenance
    assert "desktop_mark_first_frame_ready" not in maintenance


def test_full_needs_the_exact_displayed_root_and_a_second_click():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
    inventory.install_root='G:\\TingMo & <项目>';
    inventory.cleanup_targets=[];
    await loadInventory();
    assert.equal($('fullPath').textContent,inventory.install_root);
    const beforeFull = commands().length;
    cleanup={cancelled:true,changed:false,notices:[]};
    await click('full');
    assert.deepEqual(commands().slice(beforeFull),['maintenance_cleanup']);
    assert.deepEqual(storage,before);
    assert.equal($('main').hidden,false);
    cleanup={cancelled:false,changed:false,notices:[]};
    await Promise.all([click('full'),click('full')]);
    assert.deepEqual(calls.slice(beforeFull+1),[
      ['maintenance_cleanup',{mode:'full',selected:[],consent:[]}],
      ['maintenance_finish',undefined]
    ]);
    """)


def test_busy_process_error_keeps_heading_and_allows_immediate_retry():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
    inventory.install_root='G:\\TingMo';
    await loadInventory();
    cleanup={changed:false,notices:[{path:root,reason:'请先正常退出听墨'}]};
    await click('full');
    assert.equal($('main').scrollTop,0);
    assert.equal($('error').hidden,false);
    assert.ok($('error').textContent.includes('请先正常退出听墨'));
    assert.ok(!$('program').disabled);
    await click('retry');
    assert.ok(!$('full').disabled);
    assert.equal(commands().includes('maintenance_finish'),false);
    """)

def test_native_confirmation_defaults_to_cancel_and_is_bound_to_the_installation():
    maintenance = (SRC / "maintenance.rs").read_text(encoding="utf-8")
    assert "MB_DEFBUTTON2" in maintenance and "MB_OKCANCEL" in maintenance
    full = maintenance.split("if mode == Mode::Full {", 1)[1].split("let preview =", 1)[0]
    assert full.index("removal_root(") < full.index("confirm_full_removal(") < full.index("FULL_REMOVAL")
    assert "cancelled: true" in full
    assert "confirmed_root" not in maintenance


def test_real_template_allows_drive_selection_and_finishes_outside_the_installation(tmp_path):
    import hashlib
    import os
    import pytest
    from test.test_win310_stage1a_install_webview2 import installer

    if pinned := os.getenv("TINGMO_TEST_PINNED_INSTALLER"):
        raw = Path(pinned).read_bytes()
    else:
        for binary in (V3 / "node_modules/@tauri-apps").glob("cli-*/*.node"):
            content = binary.read_bytes()
            start = content.find(b"Unicode true\nManifestDPIAware true")
            if start >= 0:
                end = content.index(b"FunctionEnd\n", content.index(b"Function CreateOrUpdateDesktopShortcut\n", start))
                raw = content[start:end + len(b"FunctionEnd\n")]
                break
        else:
            pytest.skip("此机没有已缓存的原版 NSIS 模板")
    for tool in ["ffmpeg", "ffprobe"]:
        (tmp_path / f"{tool}.exe").write_bytes(tool.encode())
    rendered = installer().prepare(raw, tmp_path)
    assert rendered.index("AllowRootDirInstall true") < rendered.index("!insertmacro MUI_PAGE_DIRECTORY")
    assert "GetFullPathName" not in rendered.split("Function TingMoPrepareLayout")[1].split("FunctionEnd")[0]
    assert "@FFMPEG@" not in rendered and "@FFPROBE@" not in rendered
    assert hashlib.sha256(b"ffmpeg").hexdigest() in rendered
    for folder in ("$DESKTOP", "$SMPROGRAMS"):
        assert 'Delete "' + folder + r'\${PRODUCTNAME}.lnk"' in rendered
    uninstall = rendered.split("Call un.TingMoRemoveProgram", 1)[1]
    assert uninstall.index("NSIS_HOOK_POSTUNINSTALL") < uninstall.index("--tingmo-setup finish")
    assert uninstall.index("--tingmo-setup finish") < uninstall.index('DeleteRegKey HKCU "${UNINSTKEY}"')
    assert uninstall.index('SetOutPath "$TEMP"') < uninstall.index(r'Delete "$PLUGINSDIR\TingMo-layout.exe"')


def test_header_filter_skips_links_and_torch_paths_outside_staging(tmp_path):
    import os
    import runpy
    import pytest

    if os.name == "nt":
        pytest.skip("普通 Windows 账户不能保证具备创建符号链接的权限")
    prune = runpy.run_path(str(V3 / "scripts/build_backend.py"))["prune_torch_headers"]
    built = tmp_path / "build"
    include = built / "_internal/torch/include"
    include.parent.mkdir(parents=True)
    for target in (tmp_path / "other", built / "_internal/other"):
        target.mkdir()
        file = target / "preserve.h"
        file.write_bytes(b"untouched")
        include.symlink_to(target, target_is_directory=True)
        prune(built)
        assert file.read_bytes() == b"untouched"
        include.unlink()


def test_custom_index_is_requested_only_after_expanding_and_never_for_program_or_full():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
    inventory.install_root='D:\\听墨';
    inventory.cleanup_targets=[];
    await loadInventory();
    assert.equal(calls.at(-1)[1].custom,false);
    cleanup={changed:false,cancelled:true,notices:[]};
    await click('full');
    assert.equal(calls.filter(([cmd,body])=>cmd==='maintenance_inventory'&&body.custom).length,0);
    await click('custom');
    assert.deepEqual(calls.at(-1),['maintenance_inventory',{custom:true}]);
    assert.equal($('customPanel').hidden,false);
    click('back');
    await click('program');
    assert.equal(commands().at(-1),'maintenance_program');
    assert.deepEqual(storage,before);
    """)


def test_short_window_error_and_long_paths_keep_the_title_at_the_top():
    from test.test_v310b_update_ui import run_maintenance_panel

    html = (V3 / "frontend/desktop-maintenance.html").read_text(encoding="utf-8")
    assert html.index('id="title"') < html.index('id="error"') < html.index('id="choices"')
    assert "position:sticky;top:0" in html.split("#main>.compactHead{", 1)[1].split("}", 1)[0]
    assert "overflow:auto" in html.split(".bodyScroll{", 1)[1].split("}", 1)[0]
    assert "overflow:auto" in html.split("#error{", 1)[1].split("}", 1)[0]
    run_maintenance_panel(r"""
    inventory.install_root='F:\\'+('很长的安装位置'.repeat(32))+'\\TingMo';
    await loadInventory();
    $('main').scrollTop=120;
    error('权限不足，文件仍保留。'.repeat(25)+'<script-not-a-tag>');
    assert.equal($('main').scrollTop,0);
    assert.equal($('title').textContent,'卸载听墨');
    assert.equal($('fullPath').textContent,inventory.install_root);
    assert.ok($('error').textContent.includes('<script-not-a-tag>'));
    """)


def test_confirmation_may_not_start_an_unrelated_or_root_folder():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
    inventory.install_root=null;
    await loadInventory();
    assert.equal($('full').disabled,true);
    await execute('full');
    assert.deepEqual(commands(),['maintenance_inventory','maintenance_inventory']);
    assert.ok(!$('program').disabled);
    assert.deepEqual(storage,before);
    """)


def test_unavailable_custom_records_do_not_block_a_verified_full_removal():
    from test.test_v310b_update_ui import run_maintenance_panel

    run_maintenance_panel(r"""
    inventory.install_root='G:\\TingMo';
    inventory.available=false;
    inventory.cleanup_targets=[];
    await loadInventory(true);
    assert.ok($('custom').disabled);
    assert.ok(!$('full').disabled && !$('program').disabled);
    cleanup={cancelled:true};
    await click('full');
    assert.equal(commands().at(-1),'maintenance_cleanup');
    assert.deepEqual(storage,before);
    """)
