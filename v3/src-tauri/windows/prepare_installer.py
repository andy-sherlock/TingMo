"""Prepare the pinned Tauri NSIS template for TingMo."""

import argparse
import hashlib
from pathlib import Path
import urllib.request


URL = ("https://raw.githubusercontent.com/tauri-apps/tauri/tauri-cli-v2.9.5/"
       "crates/tauri-bundler/src/bundle/windows/nsis/installer.nsi")
SHA256 = "fe22026f68bdb3292fab376756035496ce0a35e3d580e06ebaa6a28295916eb3"
TARGET = Path(__file__).resolve().parents[1] / "target" / "tingmo-installer.nsi"

LANGUAGES = r'''LangString tingmoUnsafeLocation ${LANG_ENGLISH} "Could not verify the program or folder permissions. Choose another writable installation folder or check the installation at:$\r$\n$INSTDIR"
LangString tingmoUnsafeLocation ${LANG_SIMPCHINESE} "无法确认程序文件或目录权限。请检查下面的位置，或改选当前账户可写的空文件夹。$\r$\n$INSTDIR"
LangString tingmoLeftovers ${LANG_ENGLISH} "Some files or folders could not be safely removed. They were kept here:$\r$\n$4"
LangString tingmoLeftovers ${LANG_SIMPCHINESE} "部分文件或文件夹无法安全移除，已保留在下面的位置。$\r$\n$4"
LangString tingmoRunApp ${LANG_ENGLISH} "Run TingMo"
LangString tingmoRunApp ${LANG_SIMPCHINESE} "运行 TingMo"
LangString tingmoWebviewCheckFailed ${LANG_ENGLISH} "The maintenance helper could not verify the window data cleanup. Check these locations:$\r$\n$4"
LangString tingmoWebviewCheckFailed ${LANG_SIMPCHINESE} "维护助手未能核实窗口资料的清理结果，请检查下列位置。$\r$\n$4"
LangString tingmoWebviewKept ${LANG_ENGLISH} "Some TingMo window data was kept:$\r$\n$4"
LangString tingmoWebviewKept ${LANG_SIMPCHINESE} "部分听墨窗口资料已保留。$\r$\n$4"
LangString tingmoCloseFirst ${LANG_ENGLISH} "Close TingMo before continuing."
LangString tingmoMaintenanceFailed ${LANG_ENGLISH} "TingMo could not open its maintenance window. Your files were kept."
LangString tingmoInstallUser ${LANG_ENGLISH} "Run the uninstaller from the Windows account that installed TingMo."
LangString tingmoSetupBusy ${LANG_ENGLISH} "Setup could not lock the installation folder. Close other setup windows and check the folder permissions."
LangString tingmoInstallFailed ${LANG_ENGLISH} "Setup could not finish writing the program files. Your data was kept. Run this installer again to repair TingMo.$\r$\n$INSTDIR"
LangString tingmoCloseFirst ${LANG_SIMPCHINESE} "请先退出听墨，再继续。"
LangString tingmoMaintenanceFailed ${LANG_SIMPCHINESE} "无法打开听墨维护面板。用户文件已保留。"
LangString tingmoInstallUser ${LANG_SIMPCHINESE} "请从安装听墨的 Windows 账户运行卸载。"
LangString tingmoSetupBusy ${LANG_SIMPCHINESE} "无法锁定安装目录。请关闭其他安装或卸载程序，并检查目录权限。"
LangString tingmoInstallFailed ${LANG_SIMPCHINESE} "程序文件未写完，用户资料已保留。请重新运行此安装包修复听墨。临时文件可能保留在下列目录。$\r$\n$INSTDIR"'''



# 用户只选总目录。$INSTDIR 仅在实际安装前切到 App。命令行更新同样传总目录。
# 临时释放安装包里的主程序做文件校验。该入口不打开窗口、不启后台、不提高权限。
LAYOUT = r'''
Var TingMoStage
Var TingMoExisting

!macro TINGMO_LAYOUT_FAILED
  ${If} $UpdateMode <> 1
    MessageBox MB_ICONSTOP|MB_OK "$(tingmoUnsafeLocation)" /SD IDOK
  ${EndIf}
  ${If} $TingMoStartTick != ""
    !insertmacro TINGMO_TIME_MARK layout_failed
    !insertmacro TINGMO_SAVE_TIMING
  ${EndIf}
  SetErrorLevel 1
  Quit
!macroend

!macro TINGMO_CHECK_LAYOUT
  ${If} ${Errors}
  ${OrIf} $0 <> 0
    !insertmacro TINGMO_LAYOUT_FAILED
  ${EndIf}
!macroend

!macro TINGMO_LAYOUT_HELPER
  InitPluginsDir
  ClearErrors
  File "/oname=$PLUGINSDIR\TingMo-layout.exe" "${MAINBINARYSRCPATH}"
  ${If} ${Errors}
    !insertmacro TINGMO_LAYOUT_FAILED
  ${EndIf}
!macroend

!macro TINGMO_CHECK_REGISTRATION
  ReadRegStr $4 HKCU "${MANUPRODUCTKEY}" ""
  ReadRegStr $5 HKCU "${UNINSTKEY}" "InstallLocation"
  ReadRegStr $6 HKCU "${UNINSTKEY}" "UninstallString"
  ${If} $4 != $INSTDIR
  ${OrIf} $5 != "$\"$INSTDIR$\""
  ${OrIf} $6 != "$\"$INSTDIR\uninstall.exe$\""
    !insertmacro TINGMO_LAYOUT_FAILED
  ${EndIf}
!macroend

Function TingMoTraceFailure
  !insertmacro TINGMO_TIME_MARK install_failed
  !insertmacro TINGMO_SAVE_TIMING
FunctionEnd

Function TingMoPrepareLayout
  !insertmacro TINGMO_TIME_MARK layout_start
  ${GetFileName} "$INSTDIR" $4
  ${If} $INSTDIR == ""
  ${OrIf} $4 == "App"
  ${OrIf} $4 == "Data"
    !insertmacro TINGMO_LAYOUT_FAILED
  ${EndIf}
  StrCpy $INSTDIR "$INSTDIR\App"
  ReadRegStr $4 HKCU "${MANUPRODUCTKEY}" ""
  ${If} $4 != ""
  ${AndIf} ${FileExists} "$4\uninstall.exe"
    StrCpy $TingMoExisting 1
  ${EndIf}
  ${If} $UpdateMode = 1
  ${OrIf} $TingMoExisting = 1
    !insertmacro TINGMO_CHECK_REGISTRATION
    StrCpy $TingMoExisting 1
  ${EndIf}
  !insertmacro TINGMO_LAYOUT_HELPER
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup prepare "$INSTDIR" "$UpdateMode"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
  StrCpy $TingMoTraceReady 1
  !insertmacro TINGMO_TIME_MARK layout_ready
FunctionEnd

Function TingMoChooseInstallLocation
  Call RestorePreviousInstallLocation
  ${IfThen} $PassiveMode = 1 ${|} Abort ${|}
  ${IfThen} $TingMoExisting = 1 ${|} Abort ${|}
FunctionEnd

Function un.TingMoCheckProgram
  !insertmacro TINGMO_CHECK_REGISTRATION
  ${If} $UpdateMode = 1
    !insertmacro TINGMO_LAYOUT_FAILED
  ${EndIf}
  !insertmacro TINGMO_LAYOUT_HELPER
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup preflight "$INSTDIR"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
FunctionEnd

Function un.TingMoRemoveProgram
  !insertmacro TINGMO_CHECK_REGISTRATION
  SetOutPath "$PLUGINSDIR"
  ; ExecWait on the maintenance panel has returned. Only these choices include its browser profile.
  ${If} $TingMoRemoval = 44
  ${OrIf} $TingMoRemoval = 46
    ClearErrors
    ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup webview-cleanup "$INSTDIR"' $0
    ${If} ${Errors}
    ${OrIf} $0 <> 0
      ${GetParent} "$INSTDIR" $4
      StrCpy $4 "$4\Data$\r$\n$LOCALAPPDATA\${BUNDLEID}\EBWebView"
      MessageBox MB_ICONINFORMATION|MB_OK "$(tingmoWebviewCheckFailed)" /SD IDOK
    ${ElseIf} ${FileExists} "$PLUGINSDIR\tingmo-webview-kept.txt"
      FileOpen $3 "$PLUGINSDIR\tingmo-webview-kept.txt" r
      ${Do}
        ClearErrors
        FileReadUTF16LE $3 $4
        ${IfThen} ${Errors} ${|} ${ExitDo} ${|}
        DetailPrint "$4"
        MessageBox MB_ICONINFORMATION|MB_OK "$(tingmoWebviewKept)" /SD IDOK
      ${Loop}
      FileClose $3
    ${EndIf}
  ${EndIf}
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup remove "$INSTDIR"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
FunctionEnd
'''

RESTORE = r'''Function RestorePreviousInstallLocation
  ReadRegStr $4 HKCU "${MANUPRODUCTKEY}" ""
  ReadRegStr $5 HKCU "${UNINSTKEY}" "InstallLocation"
  ${GetFileName} "$4" $6
  ${If} $6 == "App"
  ${AndIf} $5 == "$\"$4$\""
  ${AndIf} ${FileExists} "$4\uninstall.exe"
  ${AndIf} ${FileExists} "$4\.tingmo-program.json"
    ${GetParent} "$4" $INSTDIR
    StrCpy $TingMoExisting 1
  ${EndIf}
FunctionEnd

'''

BEGIN = r'''!insertmacro TINGMO_REQUIRE_CLOSED
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup webview-setup "$INSTDIR" "$TingMoExisting" "$LOCALAPPDATA"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
  GetTempFileName $8 "$PLUGINSDIR"
  ${GetFileName} "$8" $9
  StrCpy $TingMoStage "$INSTDIR\.tingmo-stage-$9"
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup begin "$INSTDIR" "$TingMoStage"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
  !insertmacro TINGMO_BEGIN_INSTALL_WRITE
  ClearErrors
  SetOutPath "$TingMoStage"
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  !insertmacro TINGMO_TIME_MARK extract_start'''

PUBLISH = r'''  WriteUninstaller "$TingMoStage\uninstall.exe"
  !insertmacro TINGMO_TIME_MARK extract_done
  ClearErrors
  SetOutPath "$INSTDIR"
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  ClearErrors
  FileOpen $8 "$PLUGINSDIR\tingmo-files.txt" w
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  FileWriteUTF16LE $8 "${MAINBINARYNAME}.exe$\r$\n"
  FileWriteUTF16LE $8 "uninstall.exe$\r$\n"
  {{#each resources}}
    FileWriteUTF16LE $8 "{{this.[1]}}$\r$\n"
  {{/each}}
  {{#each binaries}}
    FileWriteUTF16LE $8 "{{this}}$\r$\n"
  {{/each}}
  FileClose $8
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  !insertmacro TINGMO_TIME_MARK publish_start
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup publish "$INSTDIR" "$TingMoStage" "$PLUGINSDIR\tingmo-files.txt"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
  !insertmacro TINGMO_TIME_MARK publish_done

'''

REGISTRY_CLEANUP = r'''  !insertmacro TINGMO_CHECK_REGISTRATION
  DeleteRegKey HKCU "${UNINSTKEY}"
  DeleteRegValue HKCU "${MANUPRODUCTKEY}" ""
  DeleteRegValue HKCU "${MANUPRODUCTKEY}" "Installer Language"
  DeleteRegKey /ifempty HKCU "${MANUPRODUCTKEY}"
  DeleteRegKey /ifempty HKCU "${MANUKEY}"

'''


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
    source = replace_once(source, "Section EarlyChecks\n",
                          "Section EarlyChecks\n  !insertmacro TINGMO_TIME_MARK install_start\n")
    source = replace_once(source, "!define MUI_FINISHPAGE_RUN\n",
                          '!define MUI_FINISHPAGE_RUN\n!define MUI_FINISHPAGE_RUN_TEXT "$(tingmoRunApp)"\n')
    # These two actions run on the interactive finish page, after the install section.
    source = replace_once(source, "SHOWREADME_FUNCTION CreateOrUpdateDesktopShortcut",
                          "SHOWREADME_FUNCTION TingMoFinishShortcut")
    source = replace_once(source, "Function RunMainBinary\n", "Function TingMoFinishShortcut\n"
                          "  !insertmacro TINGMO_TIME_MARK finish_shortcut_start\n"
                          "  Call CreateOrUpdateDesktopShortcut\n"
                          "  !insertmacro TINGMO_TIME_MARK finish_shortcut_done\nFunctionEnd\n\n"
                          "Function .onGUIEnd\n  !insertmacro TINGMO_SAVE_TIMING\nFunctionEnd\n\n"
                          "Function RunMainBinary\n  !insertmacro TINGMO_TIME_MARK first_launch_requested\n")
    silent_launch = r'      nsis_tauri_utils::RunAsUser "$INSTDIR\${MAINBINARYNAME}.exe" "$R0"'
    source = replace_once(source, silent_launch,
                          "      !insertmacro TINGMO_TIME_MARK first_launch_requested\n" + silent_launch
                          + "\n      !insertmacro TINGMO_SAVE_TIMING")
    # Keep an installed copy on the same disk, including when the installer is opened by hand.
    source = replace_once(source, "!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipIfPassive\n!insertmacro MUI_PAGE_DIRECTORY",
                          "!define MUI_PAGE_CUSTOMFUNCTION_PRE TingMoChooseInstallLocation\n!insertmacro MUI_PAGE_DIRECTORY")
    source = replace_section(source, "Function RestorePreviousInstallLocation\n", "Function Skip\n", RESTORE)
    # The maintenance panel is the only route that can authorize user-data cleanup.
    source = replace_section(source, "; 1. Confirm uninstall page", "!insertmacro MUI_UNPAGE_INSTFILES", "")
    source = replace_section(source, "  ; Delete app data if the checkbox is selected",
                             "  !ifmacrodef NSIS_HOOK_POSTUNINSTALL", "")
    start = source.index("Function un.onInit\n")
    end = source.index("FunctionEnd", start)
    source = source[:end] + "  Call un.TingMoCheckProgram\n  !insertmacro TINGMO_UNINSTALL_PANEL\n" + source[end:]
    source = replace_once(source, "!insertmacro MUI_RESERVEFILE_LANGDLL\n",
                          f"!insertmacro MUI_RESERVEFILE_LANGDLL\n{LANGUAGES}\n{LAYOUT}\n")
    check = '!insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"'
    install_start = source.index("Section Install\n")
    install_end = source.index("\nSectionEnd", install_start)
    install = source[install_start:install_end]
    install = replace_once(install, "  SetOutPath $INSTDIR\n",
                           '  Call TingMoPrepareLayout\n  SetOutPath "$INSTDIR"\n  !insertmacro TINGMO_TAKE_LEASE\n')
    install = replace_once(install, check, BEGIN)
    install = replace_once(install, '  File "${MAINBINARYSRCPATH}"',
                           '  File "/oname=${MAINBINARYNAME}.exe" "${MAINBINARYSRCPATH}"')
    install = replace_once(install, r'CreateDirectory "$INSTDIR\\{{this}}"',
                           r'CreateDirectory "$TingMoStage\\{{this}}"')
    install = replace_section(install, "  ; Create uninstaller", "  ; Save $INSTDIR in registry", "")
    install = replace_once(install, "  ; Create file associations", PUBLISH + "  ; Create file associations")
    install = replace_once(install, "  ; Create start menu shortcut",
                           "  !insertmacro TINGMO_TIME_MARK registration_done\n  ; Create start menu shortcut")
    # 注册表中的旧程序名不能直接拼成删除路径。
    install = replace_section(install, "  ; Remove old main binary", "  ; Save current MAINBINARYNAME",
                              '  StrCpy $OldMainBinaryName "${MAINBINARYNAME}.exe"\n')
    # NSIS File in try mode sets the error flag instead of letting users ignore a failed write.
    lines = []
    for line in install.splitlines():
        if line.lstrip().startswith(("File ", "CreateDirectory ", "WriteUninstaller ", "WriteRegStr ")):
            indent = line[:len(line) - len(line.lstrip())]
            lines.extend((indent + "ClearErrors", line, indent + "!insertmacro TINGMO_CHECK_INSTALL_WRITE"))
        else:
            lines.append(line)
    install = replace_once("\n".join(lines),
                           '  ClearErrors\n  WriteRegStr SHCTX "${UNINSTKEY}" "DisplayVersion" "${VERSION}"\n'
                           '  !insertmacro TINGMO_CHECK_INSTALL_WRITE\n', "")
    # Delete the pending marker and register the version only after all program writes succeed.
    install += r'''
  !insertmacro TINGMO_TIME_MARK shortcuts_done
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup confirm "$INSTDIR"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
  !insertmacro TINGMO_FINISH_INSTALL'''
    source = source[:install_start] + install + source[install_end:]
    # The normal uninstaller already checked processes before data cleanup and still holds the lease.
    source = replace_once(source, f"  {check}\n", "")
    source = replace_section(source, "  ; Delete the app directory", "  ; Delete app associations",
                             "  Call un.TingMoRemoveProgram\n\n")
    source = replace_section(source, "  ; Delete uninstaller", "  ; Remove shortcuts if not updating", "")
    source = replace_section(source, "  ; Remove registry information", "  !ifmacrodef NSIS_HOOK_POSTUNINSTALL",
                             REGISTRY_CLEANUP)
    source = replace_once(source, "  ; Auto close if passive mode or updating", r'''  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup finish "$INSTDIR" "$TingMoRemoval"' $0
  !insertmacro TINGMO_CHECK_LAYOUT
  StrCpy $4 ""
  ${If} ${FileExists} "$INSTDIR\*.*"
    StrCpy $4 "$INSTDIR"
  ${EndIf}
  ${GetParent} "$INSTDIR" $5
  ${If} $TingMoRemoval = 44
  ${AndIf} ${FileExists} "$5\Data\*.*"
    StrCpy $4 "$4$\r$\n$5\Data"
  ${EndIf}
  ${If} $4 != ""
    MessageBox MB_ICONINFORMATION|MB_OK "$(tingmoLeftovers)"
  ${EndIf}
  ; Auto close if passive mode or updating''')
    # 已经指向本程序的快捷方式由上游原有逻辑更新。别人的同名快捷方式保持原样。
    for location in (r"$SMPROGRAMS\$AppStartMenuFolder", "$SMPROGRAMS", "$DESKTOP"):
        shortcut = location + r"\${PRODUCTNAME}.lnk"
        command = f'CreateShortcut "{shortcut}"'
        source = replace_once(source, command,
                              '${IfThen} ${FileExists} "' + shortcut + '" ${|} Return ${|}\n    ' + command)
    return source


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
