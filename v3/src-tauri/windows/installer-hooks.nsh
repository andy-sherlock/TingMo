; Current-user installs use the initiating account to read the installed backend inventory.
Var TingMoLease
Var TingMoRemoval
Var TingMoStartTick
Var TingMoLastTick
Var TingMoTraceName
Var TingMoTraceReady

; EarlyChecks starts after the user clicks Install (also runs in silent mode).
; Keep the early marks in the installer's private temporary directory until Data is verified.
!macro TINGMO_TIME_MARK stage
  Push $0
  Push $1
  Push $2
  Push $3
  System::Call 'kernel32::GetSystemTimeAsFileTime(*l .r3)'
  System::Int64Op $3 - 116444736000000000
  Pop $3
  System::Int64Op $3 / 10000
  Pop $3
  System::Call 'kernel32::GetTickCount() i .r0'
  ${If} $TingMoStartTick == ""
    StrCpy $TingMoStartTick $0
    StrCpy $TingMoLastTick $0
    Push $4
    Push $5
    Push $6
    Push $7
    Push $8
    ${GetTime} "" "L" $4 $5 $6 $1 $2 $7 $8
    System::Call 'kernel32::GetCurrentProcessId() i .r1'
    StrCpy $TingMoTraceName "$6-$5-$4_$2$7$8-$1"
    Pop $8
    Pop $7
    Pop $6
    Pop $5
    Pop $4
    InitPluginsDir
  ${EndIf}
  IntOp $1 $0 - $TingMoStartTick
  IntOp $2 $0 - $TingMoLastTick
  StrCpy $TingMoLastTick $0
  StrCpy $2 "stage=${stage} elapsed_ms=$1 duration_ms=$2 utc_ms=$3 version=${VERSION}"
  DetailPrint "$2"
  ClearErrors
  FileOpen $1 "$PLUGINSDIR\tingmo-install-timing.log" a
  ${Unless} ${Errors}
    FileSeek $1 0 END
    FileWrite $1 "$2$\r$\n"
    FileClose $1
  ${EndUnless}
  Pop $3
  Pop $2
  Pop $1
  Pop $0
  ClearErrors
!macroend

!macro TINGMO_SAVE_TIMING
  ${If} $TingMoTraceReady == 1
  ${AndIf} ${FileExists} "$PLUGINSDIR\tingmo-install-timing.log"
    Push $0
    ClearErrors
    ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup install-log "$INSTDIR" "$TingMoTraceName"' $0
    ${IfNot} ${Errors}
    ${AndIf} $0 = 0
      Delete "$PLUGINSDIR\tingmo-install-timing.log"
    ${Else}
      DetailPrint "TingMo: could not save installation timing to Data\logs"
    ${EndIf}
    Pop $0
    ClearErrors
  ${EndIf}
!macroend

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
    Call TingMoTraceFailure
    SetErrorLevel 1
    Quit
  ${EndIf}
!macroend

!macro TINGMO_BEGIN_INSTALL_WRITE
  ; The layout helper has already created and verified the pending marker.
  SetOverwrite try
!macroend

!macro TINGMO_FINISH_INSTALL
  ClearErrors
  Delete "$INSTDIR\.tingmo-install-pending"
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  WriteRegStr SHCTX "${UNINSTKEY}" "DisplayVersion" "${VERSION}"
  !insertmacro TINGMO_CHECK_INSTALL_WRITE
  !insertmacro TINGMO_TIME_MARK program_ready
  ClearErrors
  ExecWait '"$PLUGINSDIR\TingMo-layout.exe" --tingmo-setup webview-migrate "$INSTDIR"' $0
  ${If} ${Errors}
  ${OrIf} $0 <> 0
    DetailPrint "TingMo: window data migration will be retried at first launch"
  ${EndIf}
  !insertmacro TINGMO_TIME_MARK install_done
  !insertmacro TINGMO_SAVE_TIMING
  !insertmacro TINGMO_RELEASE_LEASE
!macroend

!macro TINGMO_UNINSTALL_PANEL
  ${If} $UpdateMode = 1
    ; Updates replace only the verified program files. Never bypass maintenance.
    SetErrorLevel 1
    Quit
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
    ${AndIf} $0 <> 44
    ${AndIf} $0 <> 45
    ${AndIf} $0 <> 46
      SetErrorLevel 1
      Quit
    ${EndIf}
    StrCpy $TingMoRemoval $0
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
  ; The verified layout helper owns the final lock file and empty folder removal.
  !insertmacro TINGMO_RELEASE_LEASE
!macroend
