use crate::install_layout::custom_cleanup::backend;
use crate::uninstall::{self, Cleanup, Inventory, Mode, Notice, Target};
use serde::Serialize;
use std::{
    env,
    ffi::OsString,
    io,
    os::windows::{
        ffi::OsStringExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::{Path, PathBuf},
    sync::Mutex,
    time::Duration,
};
use tauri::{Manager, WebviewUrl};

const CONFIRM_UNINSTALL: i32 = 42;
const REQUEST_UPDATE: i32 = 43;
const FULL_REMOVAL: i32 = 44;
const CUSTOM_REMOVAL: i32 = 45;
const CUSTOM_WITH_WEBVIEW: i32 = 46;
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
    install_root: Option<PathBuf>,
    available: bool,
    cleanup_targets: Vec<Target>,
    unresolved: Vec<Notice>,
    feedback_email: Option<&'static str>,
}

fn read_inventory(install: &Path) -> Result<Inventory, String> {
    let inventory = uninstall::parse_inventory(&backend(install, None)?)?;
    let data = crate::install_layout::data_for_app(install).map_err(|_| "无法核对安装目录。")?;
    if inventory.data_root != data {
        return Err("资料目录与此安装不符。".into());
    }
    Ok(inventory)
}

fn require_closed_processes(install: &Path) -> Result<(), String> {
    use windows_sys::Win32::{
        Foundation::{ERROR_NO_MORE_FILES, INVALID_HANDLE_VALUE},
        System::{
            Diagnostics::ToolHelp::{
                CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
                TH32CS_SNAPPROCESS,
            },
            Threading::{
                OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
            },
        },
    };
    let failed = |err: io::Error| format!("Windows 未能读取进程列表，请稍后重试。{err}");
    let raw = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if raw == INVALID_HANDLE_VALUE {
        return Err(failed(io::Error::last_os_error()));
    }
    let snapshot = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
    let mut more = unsafe { Process32FirstW(snapshot.as_raw_handle(), &mut entry) };
    loop {
        if more == 0 {
            let err = io::Error::last_os_error();
            return if err.raw_os_error() == Some(ERROR_NO_MORE_FILES as i32) {
                Ok(())
            } else {
                Err(failed(err))
            };
        }
        let len = entry
            .szExeFile
            .iter()
            .position(|u| *u == 0)
            .unwrap_or(entry.szExeFile.len());
        let name = String::from_utf16_lossy(&entry.szExeFile[..len]);
        let pid = entry.th32ProcessID;
        if let Some(expected) = uninstall::process_target(install, &name, pid, std::process::id()) {
            let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
            // 快照中的进程可能已退出，其他账户也可能运行同名程序。只阻止本安装的实际进程。
            if !raw.is_null() {
                let process = unsafe { OwnedHandle::from_raw_handle(raw) };
                let mut path = vec![0u16; 32768];
                let mut size = path.len() as u32;
                if unsafe {
                    QueryFullProcessImageNameW(
                        process.as_raw_handle(),
                        0,
                        path.as_mut_ptr(),
                        &mut size,
                    )
                } != 0
                {
                    let image = OsString::from_wide(&path[..size as usize]);
                    if image.eq_ignore_ascii_case(expected.as_os_str())
                        || crate::install_layout::identity(Path::new(&image)).is_ok_and(|id| {
                            crate::install_layout::identity(&expected).ok() == Some(id)
                        })
                    {
                        return Err("请先正常退出听墨并关闭仍在运行的听墨后台，再确认卸载。".into());
                    }
                }
            }
        }
        drop(name);
        more = unsafe { Process32NextW(snapshot.as_raw_handle(), &mut entry) };
    }
}

fn lock_for_removal(install: &Path) -> Result<OwnedHandle, String> {
    let lock = crate::wait_exclusive_instance_at(install, Duration::ZERO).map_err(|err| {
        if err.kind() == io::ErrorKind::TimedOut {
            "听墨还在运行。请先保存任务并退出听墨，再回来卸载。".to_owned()
        } else {
            format!("无法检查听墨是否正在运行。\n{err}")
        }
    })?;
    require_closed_processes(install)?;
    if !matches!(crate::update::setup_lease_held(install), Ok(true))
        || !matches!(crate::update::install_pending(install), Ok(false))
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
async fn maintenance_inventory(app: tauri::AppHandle, custom: bool) -> Result<Panel, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Maintenance>();
        let mut panel = Panel {
            install_root: crate::install_layout::removal_root(&state.install).ok(),
            available: true,
            cleanup_targets: vec![],
            unresolved: vec![],
            feedback_email: FEEDBACK_EMAIL.and_then(uninstall::feedback_email),
        };
        if !custom {
            return Ok(panel);
        }
        let preview = read_inventory(&state.install);
        let mut progress = state.state.lock().map_err(|_| "维护状态不可用。")?;
        if progress.uninstall_lock.is_some() {
            return Err("已确认卸载。".into());
        }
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
                panel.available = false;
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

fn confirm_full_removal(app: &tauri::AppHandle, root: &Path) -> Result<bool, String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        MessageBoxW, IDOK, MB_DEFBUTTON2, MB_ICONWARNING, MB_OKCANCEL,
    };
    let window = app
        .get_webview_window("maintenance")
        .ok_or("维护窗口已关闭。")?;
    let owner = window.hwnd().map_err(|_| "无法打开确认窗口。")?;
    let text: Vec<_> = uninstall::full_removal_text(root)
        .encode_utf16()
        .chain([0])
        .collect();
    let title: Vec<_> = "完全卸载听墨".encode_utf16().chain([0]).collect();
    let answer = unsafe {
        MessageBoxW(
            owner.0 as _,
            text.as_ptr(),
            title.as_ptr(),
            MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2,
        )
    };
    if answer == 0 {
        return Err(format!(
            "无法打开卸载确认窗口。{}",
            io::Error::last_os_error()
        ));
    }
    Ok(answer == IDOK)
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
        if mode == Mode::Full {
            let root = crate::install_layout::removal_root(&state.install)
                .map_err(|_| "这个位置不能整目录删除。请改用仅卸载程序。")?;
            if !selected.is_empty() || !consent.is_empty() {
                return Err("完全卸载不能附加其他选择。".into());
            }
            if !confirm_full_removal(&app, &root)? {
                return Ok(Cleanup {
                    cancelled: true,
                    ..Cleanup::default()
                });
            }
            progress.uninstall_lock = Some((lock, FULL_REMOVAL));
            return Ok(Cleanup::default());
        }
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
            let code = if webview {
                CUSTOM_WITH_WEBVIEW
            } else {
                CUSTOM_REMOVAL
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
        .manage(crate::FirstFrame::default())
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
            let window = crate::desktop_webview(
                app,
                "maintenance",
                WebviewUrl::App("desktop-maintenance.html".into()),
                Some(&app.state::<Maintenance>().install),
            )?
            .visible(false)
            .background_color(crate::PAGE_BACKGROUND)
            .on_page_load(|window, page| {
                if page.event() == tauri::webview::PageLoadEvent::Finished {
                    let _ = crate::show_first_frame(&window);
                }
            })
            .title("听墨维护")
            .inner_size(600.0, 490.0)
            .min_inner_size(480.0, 365.0)
            .on_navigation(|url| crate::local_desktop_page(url, "/desktop-maintenance.html"))
            .build()?;
            crate::arm_first_frame(&window, Duration::from_millis(500));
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

#[cfg(test)]
#[test]
fn windows_process_snapshot_detects_only_a_live_worker_from_this_install() {
    let install = env::temp_dir().join(crate::desktop_token().unwrap());
    let path = install.join("backend-dist").join("tingmo-backend.exe");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::copy(env::current_exe().unwrap(), &path).unwrap();
    let mut worker = std::process::Command::new(&path)
        .args(["--exact", "tests::windows_backend_process_fixture"])
        .env("TINGMO_TEST_WINDOWS_BACKEND_ROLE", "leaf")
        .spawn()
        .unwrap();
    let start = std::time::Instant::now();
    let detected = require_closed_processes(&install);
    eprintln!("进程快照耗时 {:?}", start.elapsed());
    let unrelated = require_closed_processes(&install.join("other"));
    let _ = worker.kill();
    worker.wait().unwrap();
    let closed = require_closed_processes(&install);
    std::fs::remove_dir_all(&install).unwrap();
    assert!(detected.unwrap_err().contains("退出听墨"));
    unrelated.unwrap();
    closed.unwrap();
}
