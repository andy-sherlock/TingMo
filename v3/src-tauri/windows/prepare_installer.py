"""Prepare the pinned Tauri NSIS template for TingMo."""

import argparse
import hashlib
from pathlib import Path
import urllib.request


URL = ("https://raw.githubusercontent.com/tauri-apps/tauri/tauri-cli-v2.9.5/"
       "crates/tauri-bundler/src/bundle/windows/nsis/installer.nsi")
SHA256 = "fe22026f68bdb3292fab376756035496ce0a35e3d580e06ebaa6a28295916eb3"
TARGET = Path(__file__).resolve().parents[1] / "target" / "tingmo-installer.nsi"

LANGUAGES = '''LangString tingmoCloseFirst ${LANG_ENGLISH} "Close TingMo before continuing."
LangString tingmoMaintenanceFailed ${LANG_ENGLISH} "TingMo could not open its maintenance window. Your files were kept."
LangString tingmoInstallUser ${LANG_ENGLISH} "Run the uninstaller from the Windows account that installed TingMo."
LangString tingmoSetupBusy ${LANG_ENGLISH} "Setup could not lock the installation folder. Close other setup windows and check the folder permissions."
LangString tingmoInstallFailed ${LANG_ENGLISH} "Setup could not finish writing the program files. Your data was kept. Run this installer again to repair TingMo."
LangString tingmoCloseFirst ${LANG_SIMPCHINESE} "请先退出听墨，再继续。"
LangString tingmoMaintenanceFailed ${LANG_SIMPCHINESE} "无法打开听墨维护面板。用户文件已保留。"
LangString tingmoInstallUser ${LANG_SIMPCHINESE} "请从安装听墨的 Windows 账户运行卸载。"
LangString tingmoSetupBusy ${LANG_SIMPCHINESE} "无法锁定安装目录。请关闭其他安装或卸载程序，并检查目录权限。"
LangString tingmoInstallFailed ${LANG_SIMPCHINESE} "程序文件未写完，用户资料已保留。请重新运行此安装包修复听墨。"'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Tauri NSIS 模板结构已变化，须重新检查安装和卸载入口")
    return source.replace(old, new)


def replace_section(source, start, end, replacement):
    first = source.index(start)
    last = source.index(end, first + len(start))
    return source[:first] + replacement + source[last:]


def prepare(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Tauri NSIS 模板校验失败")
    source = raw.decode("utf-8")
    # Solid mode stages all uncompressed resources in a size-limited NSIS block.
    source = replace_once(source, 'SetCompressor /SOLID "{{compression}}"',
                          'SetCompressor "{{compression}}"')
    source = replace_section(source, "; 4. Custom page to ask user", "; 5. Choose install directory page", "")
    # Keep an installed copy on the same disk, including when the installer is opened by hand.
    source = replace_once(source, "!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipIfPassive\n!insertmacro MUI_PAGE_DIRECTORY",
                          "!define MUI_PAGE_CUSTOMFUNCTION_PRE TingMoChooseInstallLocation\n!insertmacro MUI_PAGE_DIRECTORY")
    source = replace_once(source, "Function RestorePreviousInstallLocation\n", '''Function TingMoChooseInstallLocation
  ${IfThen} $PassiveMode = 1 ${|} Abort ${|}
  ReadRegStr $4 SHCTX "${MANUPRODUCTKEY}" ""
  ${If} $4 != ""
  ${AndIf} ${FileExists} "$4\\uninstall.exe"
    StrCpy $INSTDIR $4
    Abort
  ${EndIf}
FunctionEnd

Function RestorePreviousInstallLocation
''')
    # The maintenance panel is the only route that can authorize user-data cleanup.
    source = replace_section(source, "; 1. Confirm uninstall page", "!insertmacro MUI_UNPAGE_INSTFILES", "")
    source = replace_section(source, "  ; Delete app data if the checkbox is selected",
                             "  !ifmacrodef NSIS_HOOK_POSTUNINSTALL", "")
    start = source.index("Function un.onInit\n")
    end = source.index("FunctionEnd", start)
    source = source[:end] + "  !insertmacro TINGMO_UNINSTALL_PANEL\n" + source[end:]
    source = replace_once(source, "!insertmacro MUI_RESERVEFILE_LANGDLL\n", f"!insertmacro MUI_RESERVEFILE_LANGDLL\n{LANGUAGES}\n")
    check = '!insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"'
    install_start = source.index("Section Install\n")
    install_end = source.index("\nSectionEnd", install_start)
    install = source[install_start:install_end]
    install = replace_once(install, "  SetOutPath $INSTDIR\n", "  SetOutPath $INSTDIR\n  !insertmacro TINGMO_TAKE_LEASE\n")
    install = replace_once(install, check, "!insertmacro TINGMO_REQUIRE_CLOSED\n  !insertmacro TINGMO_BEGIN_INSTALL_WRITE")
    # NSIS File in try mode sets the error flag instead of letting users ignore a failed write.
    lines = []
    for line in install.splitlines():
        if line.lstrip().startswith(("File ", "CreateDirectory ", "WriteUninstaller ")):
            indent = line[:len(line) - len(line.lstrip())]
            lines.extend((indent + "ClearErrors", line, indent + "!insertmacro TINGMO_CHECK_INSTALL_WRITE"))
        else:
            lines.append(line)
    install = replace_once("\n".join(lines), '  WriteRegStr SHCTX "${UNINSTKEY}" "DisplayVersion" "${VERSION}"\n', "")
    # Delete the pending marker and register the version only after all program writes succeed.
    install += "\n  !insertmacro TINGMO_FINISH_INSTALL"
    source = source[:install_start] + install + source[install_end:]
    # The normal uninstaller already checked processes before data cleanup and still holds the lease.
    source = replace_once(source, f"  {check}\n", "")
    return replace_once(source, '  RMDir "$INSTDIR"\n', "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Use an already downloaded copy of the pinned template")
    parser.add_argument("--output", type=Path, default=TARGET)
    args = parser.parse_args()
    if args.upstream:
        raw = args.upstream.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=30) as response:
            raw = response.read(128 * 1024)
    installer = prepare(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(installer, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
