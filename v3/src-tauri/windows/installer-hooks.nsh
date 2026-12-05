; Current-user installs use the initiating account to read the installed backend inventory.
Var TingMoLease

!macro TINGMO_TAKE_LEASE
  ; Hold an exclusive Windows file handle until setup stops touching the installation.
  System::Call 'kernel32::CreateFileW(w "$INSTDIR\.tingmo-setup.lock", i 0xC0000000, i 0, p 0, i 4, i 0x00200080, p 0) p .r0'
  ${If} $0 P= -1
    ${If} $UpdateMode <> 1
      MessageBox MB_ICONSTOP|MB_OK "$(tingmoSetupBusy)" /SD IDOK
    ${EndIf}
    SetErrorLevel 1
    Quit
  ${EndIf}
  StrCpy $TingMoLease $0
!macroend

!macro TINGMO_RELEASE_LEASE
  System::Call 'kernel32::CloseHandle(p $TingMoLease)'
!macroend

!macro TINGMO_CHECK_INSTALL_WRITE
  ${If} ${Errors}
    ${If} $UpdateMode <> 1
      MessageBox MB_ICONSTOP|MB_OK "$(tingmoInstallFailed)" /SD IDOK
    ${EndIf}
    SetErrorLevel 1
    Quit
  ${EndIf}
!macroend

!macro TINGMO_BEGIN_INSTALL_WRITE
  ClearErrors
  FileOpen $0 "$INSTDIR\.tingmo-install-pending" a
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  FileClose $0
  SetOverwrite try
!macroend

!macro TINGMO_FINISH_INSTALL
  ClearErrors
  Delete "$INSTDIR\.tingmo-install-pending"
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  WriteRegStr SHCTX "${UNINSTKEY}" "DisplayVersion" "${VERSION}"
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  !insertmacro TINGMO_RELEASE_LEASE
!macroend

!macro TINGMO_UNINSTALL_PANEL
  ${If} $UpdateMode = 1
    !insertmacro TINGMO_TAKE_LEASE
    !insertmacro TINGMO_REQUIRE_CLOSED
    SetSilent silent
  ${Else}
    ReadRegStr $1 HKCU "${UNINSTKEY}" "InstallLocation"
    ${If} $1 != "$\"$INSTDIR$\""
      MessageBox MB_ICONSTOP|MB_OK "$(tingmoInstallUser)" /SD IDOK
      SetErrorLevel 1
      Quit
    ${EndIf}
    !insertmacro TINGMO_TAKE_LEASE
    ClearErrors
    ExecWait '"$INSTDIR\${MAINBINARYNAME}.exe" --tingmo-maintenance' $0
    ${If} ${Errors}
    ${OrIf} $0 = 2
      MessageBox MB_ICONSTOP|MB_OK "$(tingmoMaintenanceFailed)" /SD IDOK
      SetErrorLevel 1
      Quit
    ${EndIf}
    ${If} $0 = 43
      !insertmacro TINGMO_RELEASE_LEASE
      ClearErrors
      Exec '"$INSTDIR\${MAINBINARYNAME}.exe" --tingmo-request-update'
      ${If} ${Errors}
        MessageBox MB_ICONSTOP|MB_OK "$(tingmoMaintenanceFailed)" /SD IDOK
      ${EndIf}
      SetErrorLevel 1
      Quit
    ${EndIf}
    ${If} $0 <> 42
      SetErrorLevel 1
      Quit
    ${EndIf}
    SetSilent silent
  ${EndIf}
!macroend

!macro TINGMO_REQUIRE_CLOSED
  !define TINGMO_RETRY ${__LINE__}
  tingmo_retry_${TINGMO_RETRY}:
  nsis_tauri_utils::FindProcessCurrentUser "${MAINBINARYNAME}.exe"
  Pop $0
  nsis_tauri_utils::FindProcessCurrentUser "video-subber-desktop.exe"
  Pop $1
  nsis_tauri_utils::FindProcessCurrentUser "tingmo-backend.exe"
  Pop $2
  ${If} $0 = 0
  ${OrIf} $1 = 0
  ${OrIf} $2 = 0
    MessageBox MB_ICONEXCLAMATION|MB_RETRYCANCEL "$(tingmoCloseFirst)" /SD IDCANCEL IDRETRY tingmo_retry_${TINGMO_RETRY}
    SetErrorLevel 1
    Quit
  ${EndIf}
  !undef TINGMO_RETRY
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ${If} $UpdateMode <> 1
    DeleteRegKey SHCTX "${MANUPRODUCTKEY}"
    DeleteRegKey /ifempty SHCTX "${MANUKEY}"
  ${EndIf}
  Delete "$INSTDIR\.tingmo-install-pending"
  !insertmacro TINGMO_RELEASE_LEASE
  Delete "$INSTDIR\.tingmo-setup.lock"
  RMDir "$INSTDIR"
!macroend
