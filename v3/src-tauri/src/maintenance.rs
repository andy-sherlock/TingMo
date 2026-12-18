use crate::uninstall::{self, Cleanup, Inventory, Mode, Notice, Target};
use serde::Serialize;
use std::{
    env,
    ffi::OsString,
    io::{self, Read, Write},
    os::windows::{ffi::OsStringExt, io::OwnedHandle, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{mpsc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tauri::{Manager, WebviewUrl};

const CONFIRM_UNINSTALL: i32 = 42;
const REQUEST_UPDATE: i32 = 43;
const FULL_REMOVAL: i32 = 44;
const CUSTOM_REMOVAL: i32 = 45;
const CUSTOM_WITH_WEBVIEW: i32 = 46;
const INVENTORY_LIMIT: u64 = 16 * 1024 * 1024;
const FEEDBACK_EMAIL: Option<&str> = option_env!("TINGMO_FEEDBACK_EMAIL");

struct Maintenance {
    install: PathBuf,
    state: Mutex<Progress>,
}

#[derive(Default)]
struct Progress {
    preview: Option<Inventory>,
    uninstall_lock: Option<(OwnedHandle, i32)>,
}

#[derive(Serialize)]
struct Panel {
    available: bool,
    cleanup_targets: Vec<Target>,
    unresolved: Vec<Notice>,
    feedback_email: Option<&'static str>,
}

fn bounded_stdout(
    command: &mut Command,
    limit: u64,
    timeout: Duration,
    input: Option<Vec<u8>>,
) -> io::Result<Vec<u8>> {
    let mut child = command
        .creation_flags(0x08000000)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    if let Some(request) = input {
        let mut stdin = child.stdin.take().expect("cleanup stdin is piped");
        thread::spawn(move || {
            let _ = stdin.write_all(&request);
        });
    }
    let stdout = child.stdout.take().expect("maintenance stdout is piped");
    let (send, read) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .map(|_| bytes);
        let _ = send.send(result);
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(40)),
            _ => {
                crate::terminate_backend(&mut child);
                let _ = child.wait();
                return Err(io::ErrorKind::TimedOut.into());
            }
        }
    };
    let bytes = read
        .recv_timeout(Duration::from_millis(600))
        .map_err(|err| io::Error::new(io::ErrorKind::TimedOut, err))??;
    if !status.success() || bytes.len() as u64 > limit {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(bytes)
}

fn backend(install: &Path, request: Option<Vec<u8>>) -> Result<Vec<u8>, String> {
    if !matches!(crate::update::install_pending(install), Ok(false))
        || !matches!(crate::update::setup_lease_held(install), Ok(true))
        || crate::install_layout::preflight(install).is_err()
    {
        return Err(format!(
            "无法核对安装或维护进程，请重新打开卸载窗口。\n{}",
            install.display()
        ));
    }
    let mut command = Command::new(install.join("backend-dist").join("tingmo-backend.exe"));
    command
        .arg(if request.is_some() {
            "--uninstall-cleanup"
        } else {
            "--uninstall-inventory"
        })
        .current_dir(install)
        .env("VSUB_INSTALL_DIR", install)
        .env("PYTHONUTF8", "1");
    // 核实大模型需要逐文件读完，不能沿用旧版只查目录名的 20 秒时限。
    bounded_stdout(
        &mut command,
        INVENTORY_LIMIT,
        Duration::from_secs(1800),
        request,
    )
    .map_err(|_| {
        format!(
            "资料核对或清理已中断。请检查此位置，程序仍保留。\n{}",
            install.with_file_name("Data").display()
        )
    })
}

fn read_inventory(install: &Path) -> Result<Inventory, String> {
    let inventory = uninstall::parse_inventory(&backend(install, None)?)?;
    let data = crate::install_layout::data_for_app(install).map_err(|_| "无法核对安装目录。")?;
    if inventory.data_root != data {
        return Err("资料目录与此安装不符。".into());
    }
    Ok(inventory)
}

fn require_closed_processes() -> Result<(), String> {
    // Ask Windows for the actual process account. Environment overrides are only for data paths.
    #[link(name = "secur32")]
    extern "system" {
        fn GetUserNameExW(format: i32, name: *mut u16, size: *mut u32) -> u8;
    }
    let mut name = [0u16; 1024];
    let mut length = name.len() as u32;
    let unknown = "无法核对当前 Windows 账户的听墨进程。请确认听墨及后台已退出后重试。";
    if unsafe { GetUserNameExW(2, name.as_mut_ptr(), &mut length) } == 0 {
        return Err(unknown.into());
    }
    let length = name
        .iter()
        .position(|unit| *unit == 0)
        .filter(|length| *length > 0)
        .ok_or(unknown)?;
    let mut filter = OsString::from("USERNAME eq ");
    filter.push(OsString::from_wide(&name[..length]));
    let mut command = Command::new(crate::windows_system32().join("tasklist.exe"));
    command.args(["/FO", "CSV", "/NH", "/FI"]).arg(filter);
    let listing = bounded_stdout(&mut command, INVENTORY_LIMIT, Duration::from_secs(6), None)
        .map_err(|_| unknown)?;
    uninstall::require_no_other_processes(&listing, std::process::id()).map_err(|reason| {
        match reason {
            uninstall::ProcessCheck::Busy => {
                "请先正常退出听墨并关闭仍在运行的听墨后台，再确认卸载。"
            }
            uninstall::ProcessCheck::Unknown => unknown,
        }
        .into()
    })
}

fn lock_for_removal(install: &Path) -> Result<OwnedHandle, String> {
    let lock = crate::wait_exclusive_instance_at(install, Duration::from_millis(250))
        .map_err(|err| format!("请先正常退出听墨，等手头任务保存后再回来卸载。\n{err}"))?;
    require_closed_processes()?;
    if !matches!(crate::update::setup_lease_held(install), Ok(true))
        || crate::install_layout::preflight(install).is_err()
    {
        return Err(format!(
            "无法核对卸载器或安装位置。请重新打开卸载窗口。\n{}",
            install.display()
        ));
    }
    Ok(lock)
}

#[tauri::command]
async fn maintenance_inventory(app: tauri::AppHandle) -> Result<Panel, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Maintenance>();
        let preview = read_inventory(&state.install);
        let mut progress = state.state.lock().map_err(|_| "维护状态不可用。")?;
        if progress.uninstall_lock.is_some() {
            return Err("已确认卸载。".into());
        }
        let mut panel = Panel {
            available: false,
            cleanup_targets: vec![],
            unresolved: vec![],
            feedback_email: FEEDBACK_EMAIL.and_then(uninstall::feedback_email),
        };
        progress.preview = match preview {
            Ok(inventory) => {
                panel.available = inventory.ready;
                panel.cleanup_targets = inventory.cleanup_targets.clone();
                panel.unresolved = inventory.unresolved.clone();
                if inventory.ready {
                    if let Ok(path) =
                        crate::install_layout::windows_data::managed_directory(&inventory.data_root)
                    {
                        // 后台不遍历活动中的浏览器档案。这个目录在面板关闭后由安装助手核对。
                        panel.unresolved.retain(|item| item.path != path);
                        panel.cleanup_targets.push(Target::webview(path));
                    }
                }
                Some(inventory)
            }
            Err(reason) => {
                panel.unresolved.push(Notice {
                    path: state.install.with_file_name("Data"),
                    reason,
                });
                None
            }
        };
        Ok(panel)
    })
    .await
    .map_err(|_| "无法读取卸载清单。")?
}

// 仅卸程序不进入资料清理分支，界面也不会删除本地设置。
#[tauri::command]
async fn maintenance_program(app: tauri::AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Maintenance>();
        let mut progress = state.state.try_lock().map_err(|_| "正在处理，请稍候。")?;
        if progress.uninstall_lock.is_some() {
            return Err("已确认卸载。".into());
        }
        progress.uninstall_lock = Some((lock_for_removal(&state.install)?, CONFIRM_UNINSTALL));
        drop(progress);
        app.exit(CONFIRM_UNINSTALL);
        Ok(())
    })
    .await
    .map_err(|_| "无法确认卸载。")?
}

#[tauri::command]
async fn maintenance_cleanup(
    app: tauri::AppHandle,
    mode: Mode,
    selected: Vec<String>,
    consent: Vec<String>,
) -> Result<Cleanup, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Maintenance>();
        let mut progress = state.state.try_lock().map_err(|_| "正在处理，请稍候。")?;
        if progress.uninstall_lock.is_some() {
            return Err("已确认卸载。".into());
        }
        let lock = lock_for_removal(&state.install)?;
        let preview = progress.preview.take().ok_or("请先核对资料清单。")?;
        let (request, webview) =
            uninstall::cleanup_request(&preview, mode, selected, consent, || {
                crate::install_layout::windows_data::managed_directory(&preview.data_root).is_ok()
            })?;
        let result = if let Some(request) = request {
            let bytes = backend(&state.install, Some(request))?;
            serde_json::from_slice::<Cleanup>(&bytes).map_err(|_| {
                format!(
                    "清理结果无法核实，请查看资料位置。\n{}",
                    preview.data_root.display()
                )
            })?
        } else {
            Cleanup::default()
        };
        if !result.changed && result.notices.is_empty() {
            let code = match (mode, webview) {
                (Mode::Full, _) => FULL_REMOVAL,
                (Mode::Custom, true) => CUSTOM_WITH_WEBVIEW,
                (Mode::Custom, false) => CUSTOM_REMOVAL,
            };
            progress.uninstall_lock = Some((lock, code));
        }
        Ok(result)
    })
    .await
    .map_err(|_| "清理过程中发生异常。")?
}

#[tauri::command]
fn maintenance_finish(
    app: tauri::AppHandle,
    state: tauri::State<'_, Maintenance>,
) -> Result<(), String> {
    let code = state
        .state
        .lock()
        .map_err(|_| "维护状态不可用。")?
        .uninstall_lock
        .as_ref()
        .map(|(_, code)| *code)
        .ok_or("请先确认卸载。")?;
    app.exit(code);
    Ok(())
}

#[tauri::command]
fn maintenance_cancel(
    app: tauri::AppHandle,
    state: tauri::State<'_, Maintenance>,
) -> Result<(), String> {
    let progress = state.state.try_lock().map_err(|_| "正在清理，请稍候。")?;
    if progress.uninstall_lock.is_some() {
        return Err("已确认卸载。".into());
    }
    app.exit(0);
    Ok(())
}

#[tauri::command]
fn maintenance_update(
    app: tauri::AppHandle,
    state: tauri::State<'_, Maintenance>,
) -> Result<(), String> {
    let progress = state.state.try_lock().map_err(|_| "请等清单检查完成。")?;
    if progress.uninstall_lock.is_some() {
        return Err("已确认卸载。".into());
    }
    // NSIS releases the installation lease before launching the existing update entry point.
    app.exit(REQUEST_UPDATE);
    Ok(())
}

#[tauri::command]
fn maintenance_feedback() -> Result<(), String> {
    let address = FEEDBACK_EMAIL
        .and_then(uninstall::feedback_email)
        .ok_or("反馈邮箱尚未配置。")?;
    let target: Vec<u16> = format!("mailto:{address}")
        .encode_utf16()
        .chain([0])
        .collect();
    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: *mut std::ffi::c_void,
            operation: *const u16,
            file: *const u16,
            parameters: *const u16,
            directory: *const u16,
            show: i32,
        ) -> isize;
    }
    let nil = std::ptr::null();
    let result = unsafe { ShellExecuteW(std::ptr::null_mut(), nil, target.as_ptr(), nil, nil, 1) };
    if result <= 32 {
        return Err("无法打开系统邮件应用。".into());
    }
    Ok(())
}

pub(crate) fn run() {
    let install = match env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        Some(path) => path,
        None => return,
    };
    // 面板只能在卸载器持有安装保护时运行。普通双击在主入口看到同一保护就返回。
    if !matches!(crate::update::setup_lease_held(&install), Ok(true)) {
        crate::update::show_setup_message("请从本次安装的卸载入口打开听墨维护。");
        std::process::exit(2);
    }
    let app = tauri::Builder::default()
        .manage(Maintenance {
            install,
            state: Mutex::new(Progress::default()),
        })
        .invoke_handler(tauri::generate_handler![
            maintenance_inventory,
            maintenance_program,
            maintenance_cleanup,
            maintenance_finish,
            maintenance_cancel,
            maintenance_update,
            maintenance_feedback
        ])
        .setup(|app| {
            crate::desktop_webview(
                app,
                "maintenance",
                WebviewUrl::App("desktop-maintenance.html".into()),
                Some(&app.state::<Maintenance>().install),
            )?
            .title("听墨维护")
            .inner_size(600.0, 490.0)
            .min_inner_size(480.0, 365.0)
            .on_navigation(|url| crate::local_desktop_page(url, "/desktop-maintenance.html"))
            .build()?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let state = window.state::<Maintenance>();
                if state
                    .state
                    .try_lock()
                    .map_or(true, |progress| progress.uninstall_lock.is_some())
                {
                    api.prevent_close();
                }
            }
        })
        .build(crate::desktop_context());
    match app {
        Ok(app) => std::process::exit(app.run_return(|_, _| {})),
        Err(_) => std::process::exit(2),
    }
}
