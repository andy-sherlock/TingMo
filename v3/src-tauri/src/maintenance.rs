use crate::uninstall::{self, Inventory, Locations, Notice, Plan};
use serde::Serialize;
use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    fs::File,
    io::{self, Read},
    os::windows::{ffi::OsStringExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{mpsc, Mutex},
    thread,
    time::{Duration, Instant},
};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

const CONFIRM_UNINSTALL: i32 = 42;
const REQUEST_UPDATE: i32 = 43;
const INVENTORY_LIMIT: u64 = 2 * 1024 * 1024;
const FEEDBACK_EMAIL: Option<&str> = option_env!("TINGMO_FEEDBACK_EMAIL");

#[derive(Clone, PartialEq, Eq)]
struct Preview {
    inventory: Option<Inventory>,
    plan: Option<Plan>,
}

struct Maintenance {
    paths: Locations,
    state: Mutex<Progress>,
}

#[derive(Default)]
struct Progress {
    preview: Option<Preview>,
    uninstall_lock: Option<File>,
}

#[derive(Serialize)]
struct Panel {
    available: bool,
    output_dirs: Vec<PathBuf>,
    feedback_email: Option<&'static str>,
}

#[derive(Serialize)]
struct Cleanup {
    available: bool,
    notices: Vec<Notice>,
}

fn bounded_stdout(command: &mut Command, limit: u64, timeout: Duration) -> io::Result<Vec<u8>> {
    let mut child = command
        .creation_flags(0x08000000)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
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

fn read_inventory(install: &Path) -> Result<Inventory, String> {
    let mut command = Command::new(install.join("backend-dist").join("tingmo-backend.exe"));
    command
        .arg("--uninstall-inventory")
        .current_dir(install)
        .env("VSUB_INSTALL_DIR", install)
        .env("PYTHONUTF8", "1");
    let bytes = bounded_stdout(&mut command, INVENTORY_LIMIT, Duration::from_secs(20))
        .map_err(|_| "包内后端未能提供可信的卸载清单。")?;
    uninstall::parse_inventory(&bytes)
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
    let listing = bounded_stdout(&mut command, INVENTORY_LIMIT, Duration::from_secs(6))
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

impl Maintenance {
    fn preview(&self) -> Preview {
        let inventory = if matches!(
            crate::update::install_pending(&self.paths.install),
            Ok(false)
        ) {
            read_inventory(&self.paths.install).ok()
        } else {
            None
        };
        let plan = inventory
            .as_ref()
            .map(|data| uninstall::plan(data, &self.paths));
        Preview { inventory, plan }
    }
}

#[tauri::command]
async fn maintenance_inventory(app: tauri::AppHandle) -> Result<Panel, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Maintenance>();
        let preview = state.preview();
        let mut progress = state.state.lock().map_err(|_| "维护状态不可用。")?;
        if progress.uninstall_lock.is_some() {
            return Err("已确认卸载。".into());
        }
        let panel = Panel {
            available: preview.inventory.is_some(),
            output_dirs: preview
                .plan
                .as_ref()
                .map(|p| p.output_dirs.clone())
                .unwrap_or_default(),
            feedback_email: FEEDBACK_EMAIL.and_then(uninstall::feedback_email),
        };
        progress.preview = Some(preview);
        Ok(panel)
    })
    .await
    .map_err(|_| "无法读取卸载清单。")?
}

#[tauri::command]
async fn maintenance_cleanup(
    app: tauri::AppHandle,
    delete_outputs: bool,
    delete_settings: bool,
) -> Result<Cleanup, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Maintenance>();
        let mut progress = state.state.lock().map_err(|_| "维护状态不可用。")?;
        if progress.uninstall_lock.is_some() {
            return Err("已确认卸载。".into());
        }
        let original = progress.preview.as_ref().ok_or("请先读取卸载清单。")?;
        if !matches!(
            crate::update::setup_lease_held(&state.paths.install),
            Ok(true)
        ) {
            return Err(
                "卸载器已关闭或无法核对。请从 Windows 的已安装应用重新打开卸载面板。".into(),
            );
        }
        let lock = crate::wait_exclusive_instance(Duration::from_millis(250))
            .map_err(|_| "请先正常退出听墨，等手头任务保存后再回来卸载。")?;
        let refreshed = state.preview();
        if &refreshed != original {
            let paths: BTreeSet<_> = [&original.plan, &refreshed.plan]
                .into_iter()
                .flatten()
                .flat_map(Plan::reviewed_paths)
                .map(|path| path.display().to_string())
                .collect();
            let mut message =
                "卸载清单或目录已经变化。请重新查看路径并确认，用户数据已保留。".to_string();
            for path in paths {
                message.push('\n');
                message.push_str(&path);
            }
            return Err(message);
        }
        require_closed_processes()?;
        if !matches!(
            crate::update::setup_lease_held(&state.paths.install),
            Ok(true)
        ) {
            return Err("卸载器已关闭。请重新打开卸载面板。用户数据已保留。".into());
        }
        let notices = refreshed
            .plan
            .as_ref()
            .map(|plan| uninstall::cleanup(plan, delete_outputs, delete_settings, &state.paths))
            .unwrap_or_default();
        progress.uninstall_lock = Some(lock);
        Ok(Cleanup {
            available: refreshed.inventory.is_some(),
            notices,
        })
    })
    .await
    .map_err(|_| "清理过程中发生异常。")?
}

#[tauri::command]
fn maintenance_finish(
    app: tauri::AppHandle,
    state: tauri::State<'_, Maintenance>,
) -> Result<(), String> {
    if state
        .state
        .lock()
        .map_err(|_| "维护状态不可用。")?
        .uninstall_lock
        .is_none()
    {
        return Err("请先确认卸载。".into());
    }
    app.exit(CONFIRM_UNINSTALL);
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
    let home = crate::desktop_home();
    let appdata = env::var_os("APPDATA")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .unwrap_or_else(|| home.join("AppData/Roaming"));
    let mut protected_roots: Vec<_> = [
        "Desktop",
        "Documents",
        "Downloads",
        "Videos",
        "Pictures",
        "Music",
        "AppData",
    ]
    .map(|part| home.join(part))
    .into_iter()
    .collect();
    protected_roots.extend(
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute()),
    );
    let protected_trees = [
        "SystemRoot",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramData",
    ]
    .into_iter()
    .filter_map(env::var_os)
    .map(PathBuf::from)
    .filter(|path| path.is_absolute())
    .collect();
    let paths = Locations {
        install,
        home,
        appdata,
        protected_roots,
        protected_trees,
    };
    let app = tauri::Builder::default()
        .manage(Maintenance {
            paths,
            state: Mutex::new(Progress::default()),
        })
        .invoke_handler(tauri::generate_handler![
            maintenance_inventory,
            maintenance_cleanup,
            maintenance_finish,
            maintenance_cancel,
            maintenance_update,
            maintenance_feedback
        ])
        .setup(|app| {
            WebviewWindowBuilder::new(
                app,
                "maintenance",
                WebviewUrl::App("desktop-maintenance.html".into()),
            )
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
