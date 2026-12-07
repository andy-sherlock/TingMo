#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

#[cfg(windows)]
mod maintenance;
#[cfg(any(windows, test))]
mod uninstall;
mod update;

const STARTUP_LOG_LIMIT: u64 = 4 * 1024 * 1024;
const LOOPBACK: Ipv4Addr = Ipv4Addr::LOCALHOST;
const INTENT_CLOSE: u8 = 1;
const INTENT_UPDATE: u8 = 2;
#[cfg(windows)]
const UPDATE_SUCCEEDED: u8 = 4;
const SHOW_INSTANCE: &[u8; 11] = b"tingmo-show";
const UPDATE_INSTANCE: &[u8; 11] = b"tingmo-updt";

#[derive(Clone)]
struct StartupLog {
    path: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl StartupLog {
    fn write(&self, data: &[u8]) -> io::Result<()> {
        let _guard = self.lock.lock().expect("startup log mutex poisoned");
        if fs::metadata(&self.path).is_ok_and(|m| m.len() + data.len() as u64 > STARTUP_LOG_LIMIT) {
            let previous = self.path.with_extension("log.1");
            match fs::remove_file(&previous) {
                Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err),
                _ => {}
            }
            fs::rename(&self.path, previous)?;
        }
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?
            .write_all(data)
    }

    fn event(&self, message: &str) {
        let seconds = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        if let Err(err) = self.write(format!("\n[{seconds}] {message}\n").as_bytes()) {
            eprintln!("无法写入启动日志 {}: {err}", self.path.display());
        }
    }

    fn capture(&self, mut stream: impl Read + Send + 'static) -> thread::JoinHandle<()> {
        let log = self.clone();
        thread::spawn(move || {
            let mut buffer = [0; 8192];
            loop {
                match stream.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(len) => {
                        if let Err(err) = log.write(&buffer[..len]) {
                            eprintln!("无法写入启动日志 {}: {err}", log.path.display());
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => {
                        log.event(&format!("读取后台输出失败：{err}"));
                        break;
                    }
                }
            }
        })
    }
}

struct Instance {
    lease: InstanceLease,
    listener: TcpListener,
}

struct InstanceLease {
    _lock: File,
    address_file: PathBuf,
}

impl InstanceLease {
    fn publish(&self, address: SocketAddr) -> io::Result<()> {
        // 这是重复启动时通知首个窗口的地址。HTTP 后台另外分配端口。
        fs::write(
            &self.address_file,
            format!("{} {address}", std::process::id()),
        )
    }

    fn clear_address(&self) {
        // 必须先删地址再放锁，否则可能删掉刚启动的下一实例写的地址。
        if let Err(err) = fs::remove_file(&self.address_file) {
            if err.kind() != io::ErrorKind::NotFound {
                eprintln!("无法清理听墨的桌面通知地址：{err}");
            }
        }
    }
}

impl Drop for InstanceLease {
    fn drop(&mut self) {
        self.clear_address();
    }
}

fn desktop_home() -> PathBuf {
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

fn desktop_data_dir(home: &Path) -> PathBuf {
    let legacy = home.join(".video-subber");
    if ["config.json", "data-paths.json", "projects"]
        .iter()
        .any(|name| fs::symlink_metadata(legacy.join(name)).is_ok())
    {
        legacy
    } else {
        home.join(".tingmo")
    }
}

fn instance_dir() -> PathBuf {
    let home = desktop_home();
    let legacy = home.join(".video-subber");
    // 老版本可能还在运行，沿用能和它互斥的锁文件。
    if legacy.join("desktop-instance.lock").is_file() {
        legacy
    } else {
        desktop_data_dir(&home)
    }
}

fn open_instance_lock(dir: &Path) -> io::Result<File> {
    fs::create_dir_all(dir)?;
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("desktop-instance.lock"))
}

#[cfg(windows)]
fn wait_exclusive_instance(timeout: Duration) -> io::Result<File> {
    let lock = open_instance_lock(&instance_dir())?;
    let deadline = Instant::now() + timeout;
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(40))
            }
            Err(TryLockError::WouldBlock) => return Err(io::ErrorKind::TimedOut.into()),
            Err(TryLockError::Error(err)) => return Err(err),
        }
    }
}

fn claim_instance(dir: &Path, request_update: bool) -> io::Result<Option<Instance>> {
    let lock = open_instance_lock(dir)?;
    let address_file = dir.join("desktop-instance-address");
    let message = if request_update {
        UPDATE_INSTANCE
    } else {
        SHOW_INSTANCE
    };
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        match lock.try_lock() {
            Ok(()) => {
                let lease = InstanceLease {
                    _lock: lock,
                    address_file,
                };
                let listener = TcpListener::bind((LOOPBACK, 0))?;
                lease.publish(listener.local_addr()?)?;
                return Ok(Some(Instance { lease, listener }));
            }
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(err)) => return Err(err),
        }
        // 文件锁在最先取得。第一份窗口尚未建好时，通知在监听队列里等待。
        if let Ok(info) = fs::read_to_string(&address_file) {
            if let Some((pid, addr)) = info.split_once(' ') {
                if let (Ok(pid), Ok(addr)) = (pid.parse::<u32>(), addr.parse::<SocketAddr>()) {
                    if addr.ip() == LOOPBACK {
                        if let Ok(mut stream) =
                            TcpStream::connect_timeout(&addr, Duration::from_millis(200))
                        {
                            allow_foreground(pid);
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                            let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
                            let mut reply = [0; 4];
                            if stream.write_all(message).is_ok()
                                && stream.read_exact(&mut reply).is_ok()
                                && u32::from_le_bytes(reply) == pid
                            {
                                return Ok(None);
                            }
                        }
                    }
                }
            }
        }
        if Instant::now() >= deadline {
            return Ok(None);
        }
        thread::sleep(Duration::from_millis(50));
    }
}

fn local_desktop_page(url: &url::Url, page: &str) -> bool {
    matches!(
        (url.scheme(), url.host_str()),
        ("tauri", Some("localhost")) | ("http", Some("tauri.localhost"))
    ) && url.port().is_none()
        && url.username().is_empty()
        && url.password().is_none()
        && (url.path() == page || (page == "/index.html" && url.path() == "/"))
}

#[cfg(windows)]
fn windows_system32() -> PathBuf {
    std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
        .join("System32")
}

#[cfg(windows)]
fn allow_foreground(pid: u32) {
    // Windows 通常只允许前台进程抢焦点。由刚被用户双击的进程转授给第一份。
    #[link(name = "user32")]
    extern "system" {
        fn AllowSetForegroundWindow(pid: u32) -> i32;
    }
    unsafe {
        AllowSetForegroundWindow(pid);
    }
}

#[cfg(not(windows))]
fn allow_foreground(_: u32) {}

fn foreground(window: &tauri::WebviewWindow) {
    let _ = window.unminimize();
    let _ = window.show();
    let _ = window.set_focus();
}

fn desktop_token() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    #[cfg(unix)]
    if unsafe { libc::getentropy(bytes.as_mut_ptr().cast(), bytes.len()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(
                algorithm: *mut std::ffi::c_void,
                buffer: *mut u8,
                len: u32,
                flags: u32,
            ) -> i32;
        }
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                bytes.as_mut_ptr(),
                bytes.len() as u32,
                2,
            )
        };
        if status < 0 {
            return Err(io::Error::other(format!("BCryptGenRandom: {status:#x}")));
        }
    }
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[derive(Default)]
struct BackendProcess {
    child: Option<Child>,
    readers: Vec<thread::JoinHandle<()>>,
    failure: Option<String>,
    port: u16,
    token: String,
    restart: bool,
    stopping: bool,
}

impl BackendProcess {
    fn request_restart(&mut self) {
        self.restart = true;
        self.port = 0;
        self.token.clear();
        self.failure = None;
    }

    fn status(&self) -> (u16, String, String) {
        if self.restart {
            return (0, String::new(), String::new());
        }
        (
            self.port,
            self.token.clone(),
            self.failure.clone().unwrap_or_default(),
        )
    }
}

#[derive(Clone)]
struct BackendState {
    process: Arc<Mutex<BackendProcess>>,
    log: StartupLog,
}

#[derive(Default)]
struct DesktopLifecycle {
    intents: AtomicU8,
    finishing: AtomicBool,
    allow_exit: AtomicBool,
}

fn notify_desktop(window: &tauri::WebviewWindow, flags: u8) {
    window
        .state::<DesktopLifecycle>()
        .intents
        .fetch_or(flags, Ordering::Release);
    let _ = window.eval("window.dispatchEvent(new Event('tingmo-desktop-intent'))");
}

#[tauri::command]
fn desktop_take_intent(lifecycle: tauri::State<'_, DesktopLifecycle>) -> u8 {
    lifecycle.intents.swap(0, Ordering::AcqRel)
}

#[tauri::command]
fn desktop_update_status(
    updates: tauri::State<'_, update::Updates>,
    retry: bool,
) -> update::Status {
    updates.status(retry)
}

fn desktop_backend_json(port: u16, token: &str, path: &str) -> Option<serde_json::Value> {
    let addr = SocketAddr::from((LOOPBACK, port));
    let timeout = Duration::from_secs(2);
    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    stream.set_read_timeout(Some(timeout)).ok()?;
    stream.set_write_timeout(Some(timeout)).ok()?;
    write!(stream, "GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nX-TingMo-Desktop: {token}\r\n\r\n").ok()?;
    const MAX_REPLY: u64 = 8 * 1024 * 1024;
    let mut bytes = Vec::new();
    stream.take(MAX_REPLY + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_REPLY {
        return None;
    }
    let head = bytes
        .windows(4)
        .position(|separator| separator == b"\r\n\r\n")?;
    let status_line = bytes[..head].split(|byte| *byte == b'\n').next()?;
    if !(status_line.starts_with(b"HTTP/1.1 200 ") || status_line.starts_with(b"HTTP/1.0 200 ")) {
        return None;
    }
    serde_json::from_slice(&bytes[head + 4..]).ok()
}

fn desktop_backend_busy(state: &BackendState) -> Option<bool> {
    let (port, token) = {
        let data = state.process.lock().ok()?;
        if data.port == 0
            || data.token.is_empty()
            || data.restart
            || data.stopping
            || data.failure.is_some()
        {
            return None;
        }
        (data.port, data.token.clone())
    };
    desktop_work_pending(|path| desktop_backend_json(port, &token, path))
}

fn desktop_work_pending(mut read: impl FnMut(&str) -> Option<serde_json::Value>) -> Option<bool> {
    let writing = model_writes(&read("/api/models/status")?)?;
    let busy = read("/api/active-jobs")?.get("busy")?.as_bool()?;
    Some(busy || writing)
}

fn model_writes(status: &serde_json::Value) -> Option<bool> {
    let items = status.as_object()?;
    let preparation = items.get("prepare")?.as_object()?;
    let preparing = preparation.get("running")?.as_bool()?;
    let repairing = match preparation.get("repair")? {
        serde_json::Value::Null => false,
        value => value.get("repairing")?.as_bool()?,
    };
    let mut models = items
        .iter()
        .filter(|(name, _)| name.as_str() != "prepare")
        .peekable();
    models.peek()?;
    let mut downloading = false;
    for (_, model) in models {
        let running = model.get("downloading")?.as_bool()?;
        let stopping = model.get("stopping")?.as_bool()?;
        downloading |= running || stopping;
    }
    Some(preparing || repairing || downloading)
}

#[tauri::command]
async fn desktop_read_busy(app: tauri::AppHandle) -> Option<bool> {
    tauri::async_runtime::spawn_blocking(move || desktop_backend_busy(&app.state::<BackendState>()))
        .await
        .ok()
        .flatten()
}

#[tauri::command]
async fn desktop_finish(app: tauri::AppHandle, update: bool, force: bool) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let lifecycle = app.state::<DesktopLifecycle>();
        if lifecycle.finishing.swap(true, Ordering::AcqRel) {
            return Ok(false);
        }
        let result = (|| {
            let package = update
                .then(|| app.state::<update::Updates>().checked_package())
                .transpose()?;
            let backend = app.state::<BackendState>();
            if !force && desktop_backend_busy(&backend) != Some(false) {
                return Ok(false);
            }
            if let Some(package) = package {
                package.launch()?;
            }
            kill_backend(&backend);
            lifecycle.allow_exit.store(true, Ordering::Release);
            app.exit(0);
            Ok(true)
        })();
        if !matches!(result, Ok(true)) {
            lifecycle.finishing.store(false, Ordering::Release);
        }
        result
    })
    .await
    .map_err(|_| "听墨暂时无法关闭。".to_string())?
}

#[tauri::command]
async fn desktop_backend_status(
    state: tauri::State<'_, BackendState>,
) -> Result<(u16, String, String, String), String> {
    let process = state.process.lock().expect("backend mutex poisoned");
    let (port, token, failure) = process.status();
    Ok((port, token, failure, state.log.path.to_string_lossy().into_owned()))
}

#[tauri::command]
async fn restart_desktop_backend(state: tauri::State<'_, BackendState>) -> Result<(), String> {
    let mut process = state.process.lock().expect("backend mutex poisoned");
    process.request_restart();
    Ok(())
}

#[tauri::command]
async fn desktop_pick_video(folder: bool) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || pick_path(folder))
        .await
        .map_err(|err| err.to_string())?
}

fn pick_path(folder: bool) -> Result<Option<String>, String> {
    #[cfg(windows)]
    let output = {
        let powershell = windows_system32().join("WindowsPowerShell/v1.0/powershell.exe");
        let dialog = if folder {
            "FolderBrowserDialog"
        } else {
            "OpenFileDialog"
        };
        let property = if folder { "SelectedPath" } else { "FileName" };
        let script = format!(
            "$ErrorActionPreference = 'Stop';
             Add-Type -AssemblyName System.Windows.Forms;
             [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false);
             $d = New-Object System.Windows.Forms.{dialog};
             $owner = New-Object System.Windows.Forms.Form; $owner.TopMost = $true;
             try {{ if ($d.ShowDialog($owner) -eq 'OK') {{ [Console]::Write($d.{property}) }} }}
             finally {{ $d.Dispose(); $owner.Dispose() }}"
        );
        Command::new(powershell)
            .args(["-NoProfile", "-NonInteractive", "-STA", "-Command", &script])
            .creation_flags(0x08000000)
            .output()
    };
    #[cfg(target_os = "macos")]
    let output = {
        let choice = if folder {
            "choose folder"
        } else {
            "choose file"
        };
        let script = format!(
            "try\nreturn POSIX path of ({choice})\non error number -128\nreturn \"\"\nend try"
        );
        Command::new("/usr/bin/osascript")
            .args(["-e", &script])
            .output()
    };
    #[cfg(not(any(windows, target_os = "macos")))]
    let output = {
        let mut command = Command::new("zenity");
        command.arg("--file-selection");
        if folder {
            command.arg("--directory");
        }
        command.output()
    };
    let output = output.map_err(|_| "无法打开系统选择窗口".to_string())?;
    if !output.status.success() {
        #[cfg(not(any(windows, target_os = "macos")))]
        if output.status.code() == Some(1) {
            return Ok(None);
        }
        return Err("无法打开系统选择窗口".into());
    }
    let path = String::from_utf8(output.stdout).map_err(|_| "无法读取所选路径".to_string())?;
    #[cfg(not(windows))]
    let path = path.strip_suffix('\n').unwrap_or(&path).to_owned();
    Ok((!path.is_empty()).then_some(path))
}

fn prepare_backend(log: &StartupLog) -> io::Result<(u16, String)> {
    fs::create_dir_all(log.path.parent().expect("启动日志目录"))?;
    log.write(b"")?;
    let port = TcpListener::bind((LOOPBACK, 0))?.local_addr()?.port();
    Ok((port, desktop_token()?))
}

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("src-tauri must live under v3")
        .to_path_buf()
}

fn spawn_backend(resource_dir: Option<&Path>, port: u16, token: &str) -> std::io::Result<Child> {
    let name = if cfg!(windows) {
        "tingmo-backend.exe"
    } else {
        "tingmo-backend"
    };
    let bundled = resource_dir.map(|dir| (dir, dir.join("backend-dist").join(name)));
    let mut command = if let Some((dir, backend)) = bundled.filter(|(_, exe)| exe.is_file()) {
        let mut command = Command::new(backend);
        command.current_dir(dir);
        if let Ok(shell) = std::env::current_exe() {
            if let Some(install) = shell.parent() {
                command.env("VSUB_INSTALL_DIR", install);
            }
        }
        let bin = dir.join("bin");
        if bin.is_dir() {
            command.env("VSUB_BUNDLED_BIN_DIR", bin);
        }
        command
    } else {
        let root = project_root();
        let python = if cfg!(windows) {
            root.join(".venv/Scripts/python.exe")
        } else {
            root.join(".venv/bin/python")
        };
        let mut command = Command::new(python);
        command.arg("-m").arg("backend.main").current_dir(root);
        command
    };
    command
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--no-reload")
        .env("VSUB_PORT", port.to_string())
        .env("VSUB_DESKTOP_TOKEN", token)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        command.process_group(0);
    }
    #[cfg(windows)]
    command.creation_flags(0x08000000);
    command.spawn().map_err(|err| {
        io::Error::new(
            err.kind(),
            format!("{}: {err}", command.get_program().to_string_lossy()),
        )
    })
}

fn stop_child(process: &mut BackendProcess, log: &StartupLog) {
    let guard = &mut process.child;
    if let Some(mut child) = guard.take() {
        terminate_backend(&mut child);
        match child.wait() {
            Ok(status) => log.event(&format!("后台停止：{status}")),
            Err(err) => log.event(&format!("等待后台停止失败：{err}")),
        }
    }
}

fn kill_backend(state: &BackendState) {
    if let Ok(mut process) = state.process.lock() {
        process.stopping = true;
        stop_child(&mut process, &state.log);
        let deadline = Instant::now() + Duration::from_millis(300);
        while process.readers.iter().any(|reader| !reader.is_finished())
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(20));
        }
    }
}

#[cfg(unix)]
fn terminate_backend(child: &mut Child) {
    let pgid = child.id() as i32;
    unsafe {
        let _ = libc::kill(-pgid, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if child.try_wait().ok().flatten().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    unsafe {
        let _ = libc::kill(-pgid, libc::SIGKILL);
    }
}

#[cfg(windows)]
fn terminate_backend(child: &mut Child) {
    let status = Command::new(windows_system32().join("taskkill.exe"))
        .args(["/PID", &child.id().to_string(), "/T", "/F"])
        .creation_flags(0x08000000)
        .status();
    if !status.is_ok_and(|result| result.success()) {
        let _ = child.kill();
    }
}

#[cfg(not(any(unix, windows)))]
fn terminate_backend(child: &mut Child) {
    let _ = child.kill();
}

fn launch_backend(state: BackendState, resources: Option<PathBuf>) {
    thread::spawn(move || {
        let mut launch = true;
        loop {
            {
                let mut process = state.process.lock().expect("backend mutex poisoned");
                if process.stopping {
                    return;
                }
                if std::mem::take(&mut process.restart) {
                    stop_child(&mut process, &state.log);
                    launch = true;
                }
                if launch {
                    launch = false;
                    process.failure = None;
                    process.port = 0;
                    process.token.clear();
                    let child = prepare_backend(&state.log).and_then(|(port, token)| {
                        state.log.event(&format!("正在启动后台，端口 {port}"));
                        let child = spawn_backend(resources.as_deref(), port, &token)?;
                        Ok((child, port, token))
                    });
                    match child {
                        Ok((mut child, port, token)) => {
                            process.port = port;
                            process.token = token;
                            state
                                .log
                                .event(&format!("后台进程已创建，PID {}", child.id()));
                            if let Some(stdout) = child.stdout.take() {
                                process.readers.push(state.log.capture(stdout));
                            }
                            if let Some(stderr) = child.stderr.take() {
                                process.readers.push(state.log.capture(stderr));
                            }
                            process.child = Some(child);
                        }
                        Err(err) => {
                            let reason = format!("无法启动后台进程：{err}");
                            state.log.event(&reason);
                            process.failure = Some(reason);
                        }
                    }
                }
                if let Some(child) = process.child.as_mut() {
                    let failure = match child.try_wait() {
                        Ok(Some(status)) => Some(format!("后台已退出：{status}")),
                        Ok(None) => None,
                        Err(err) => Some(format!("读取后台进程状态失败：{err}")),
                    };
                    if let Some(reason) = failure {
                        state.log.event(&reason);
                        stop_child(&mut process, &state.log);
                        process.failure = Some(reason);
                    }
                }
                process.readers.retain(|reader| !reader.is_finished());
            }
            thread::sleep(Duration::from_millis(150));
        }
    });
}

fn desktop_context() -> tauri::Context<tauri::Wry> {
    tauri::generate_context!()
}

fn main() {
    #[cfg(windows)]
    let intent = {
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        match args.first().and_then(|arg| arg.to_str()) {
            Some("--tingmo-apply-update") => {
                update::run_helper(&args[1..]);
                return;
            }
            Some("--tingmo-maintenance") => {
                maintenance::run();
                return;
            }
            Some("--tingmo-request-update") => INTENT_UPDATE,
            Some("--tingmo-update-succeeded") => UPDATE_SUCCEEDED,
            _ => 0,
        }
    };
    #[cfg(not(windows))]
    let intent = 0;
    let instance = match claim_instance(&instance_dir(), intent == INTENT_UPDATE) {
        Ok(Some(instance)) => instance,
        Ok(None) => return,
        Err(err) => {
            eprintln!("无法取得听墨的桌面实例锁：{err}");
            tauri::Builder::default()
                .setup(move |app| {
                    WebviewWindowBuilder::new(
                        app,
                        "startup-error",
                        WebviewUrl::App("desktop-startup-error.html".into()),
                    )
                    .title("听墨启动失败")
                    .inner_size(720.0, 460.0)
                    .build()?;
                    Ok(())
                })
                .run(desktop_context())
                .expect("听墨启动错误窗口初始化失败");
            return;
        }
    };
    let Instance { lease, listener } = instance;
    let lease = Arc::new(lease);
    #[cfg(windows)]
    if let Err(error) = update::check_desktop_installation() {
        update::show_setup_message(&error);
        return;
    }
    let log_path = desktop_data_dir(&desktop_home())
        .join("logs")
        .join("backend-startup.log");
    let log = StartupLog {
        path: log_path,
        lock: Arc::new(Mutex::new(())),
    };
    let state = BackendState {
        process: Arc::new(Mutex::new(BackendProcess::default())),
        log,
    };
    let signal_state = state.clone();
    let signal_lease = Arc::downgrade(&lease);
    ctrlc::set_handler(move || {
        kill_backend(&signal_state);
        // process::exit 跳过 Drop。持锁清理后直接退出，期间不让新实例写入。
        let lease = signal_lease.upgrade();
        if let Some(lease) = &lease {
            lease.clear_address();
        }
        std::process::exit(130);
    })
    .expect("无法注册桌面退出处理");

    let app = tauri::Builder::default()
        .manage(state.clone())
        .manage(DesktopLifecycle {
            intents: AtomicU8::new(intent),
            ..DesktopLifecycle::default()
        })
        .manage(update::Updates::default())
        .invoke_handler(tauri::generate_handler![
            desktop_backend_status,
            restart_desktop_backend,
            desktop_pick_video,
            desktop_take_intent,
            desktop_update_status,
            desktop_read_busy,
            desktop_finish
        ])
        .setup(move |app| {
            let window =
                WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                    .title("听墨 · TingMo")
                    .inner_size(1100.0, 620.0)
                    .min_inner_size(800.0, 560.0)
                    .on_navigation(|url| local_desktop_page(url, "/index.html"))
                    .build()?;
            let handle = app.handle().clone();
            thread::spawn(move || {
                for mut stream in listener.incoming().flatten() {
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                    let mut command = [0; 11];
                    if stream.read_exact(&mut command).is_ok()
                        && matches!(&command, SHOW_INSTANCE | UPDATE_INSTANCE)
                    {
                        let window = window.clone();
                        if handle
                            .run_on_main_thread(move || {
                                foreground(&window);
                                if &command == UPDATE_INSTANCE {
                                    notify_desktop(&window, INTENT_UPDATE);
                                }
                            })
                            .is_ok()
                        {
                            let _ = stream.write_all(&std::process::id().to_le_bytes());
                        }
                    }
                }
            });
            launch_backend(state, app.path().resource_dir().ok());
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if !window
                    .state::<DesktopLifecycle>()
                    .allow_exit
                    .load(Ordering::Acquire)
                {
                    api.prevent_close();
                    if let Some(webview) = window.get_webview_window("main") {
                        notify_desktop(&webview, INTENT_CLOSE);
                    }
                }
            }
        })
        .build(desktop_context())
        .expect("听墨桌面窗口初始化失败");

    app.run(move |handle, event| match event {
        tauri::RunEvent::ExitRequested { api, .. } => {
            if !handle
                .state::<DesktopLifecycle>()
                .allow_exit
                .load(Ordering::Acquire)
            {
                api.prevent_exit();
                if let Some(window) = handle.get_webview_window("main") {
                    notify_desktop(&window, INTENT_CLOSE);
                }
            }
        }
        tauri::RunEvent::Exit => {
            kill_backend(&handle.state::<BackendState>());
            // Tauri 在退出事件后直接结束进程，不能只靠析构。
            lease.clear_address();
        }
        #[cfg(target_os = "macos")]
        tauri::RunEvent::Reopen { .. } => {
            if let Some(window) = handle.get_webview_window("main") {
                foreground(&window);
            }
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restart_immediately_forgets_the_previous_backend_session() {
        let mut process = BackendProcess {
            port: 8766,
            token: "previous-token".into(),
            failure: Some("previous failure".into()),
            ..Default::default()
        };
        assert_eq!(process.status().0, 8766);
        process.restart = true;
        assert_eq!(process.status(), (0, String::new(), String::new()));
        process.restart = false;

        process.request_restart();
        assert!(process.restart);
        assert_eq!(process.port, 0);
        assert!(process.token.is_empty());
        assert!(process.failure.is_none());

        process.restart = false;
        process.port = 9020;
        process.token = "new-token".into();
        assert_eq!(process.status(), (9020, "new-token".into(), String::new()));
    }

    #[test]
    fn instance_address_tracks_the_notification_listener_and_clears_on_exit() {
        let dir =
            std::env::temp_dir().join(format!("tingmo-instance-test-{}", desktop_token().unwrap()));
        fs::create_dir(&dir).unwrap();
        let address_file = dir.join("desktop-instance-address");
        fs::write(&address_file, "1 127.0.0.1:3109").unwrap();
        let own = || {
            let lock = open_instance_lock(&dir).unwrap();
            lock.try_lock().unwrap();
            InstanceLease {
                _lock: lock,
                address_file: address_file.clone(),
            }
        };
        let lease = own();
        // 3110 是通知地址，后端的 3122 来自另外的监听器。
        lease.publish(SocketAddr::from((LOOPBACK, 3110))).unwrap();
        assert_eq!(
            fs::read_to_string(&address_file).unwrap(),
            format!("{} 127.0.0.1:3110", std::process::id())
        );
        let competitor = open_instance_lock(&dir).unwrap();
        assert!(matches!(
            competitor.try_lock(),
            Err(TryLockError::WouldBlock)
        ));

        drop(lease);
        let was_cleared = !address_file.exists();
        let next = own();
        next.publish(SocketAddr::from((LOOPBACK, 3111))).unwrap();
        assert!(fs::read_to_string(&address_file)
            .unwrap()
            .ends_with(":3111"));
        next.clear_address(); // 模拟绕过析构的信号退出。
        assert!(!address_file.exists());
        assert!(matches!(
            competitor.try_lock(),
            Err(TryLockError::WouldBlock)
        ));
        drop(next);
        drop(competitor);
        fs::remove_dir_all(dir).unwrap();
        assert!(was_cleared, "正常退出后不能留下已无效的通知地址");
    }

    #[test]
    fn model_status_must_be_complete_before_exit_can_assume_no_writes() {
        use serde_json::json;
        let mut status = json!({
            "large-v2": {"downloading":false,"stopping":false},
            "prepare": {"running":false,"repair":null},
        });
        assert_eq!(model_writes(&status), Some(false));
        status["prepare"]["running"] = json!(true);
        assert_eq!(model_writes(&status), Some(true));
        status["prepare"]["running"] = json!(false);
        status["prepare"]["repair"] = json!({"repairing":true});
        assert_eq!(model_writes(&status), Some(true));
        status["prepare"]["repair"] = json!(null);
        status["large-v2"]["stopping"] = json!(true);
        assert_eq!(model_writes(&status), Some(true));
        assert_eq!(model_writes(&json!(null)), None);
        assert_eq!(
            model_writes(&json!({"large-v2":{"downloading":false}})),
            None
        );
        assert_eq!(
            model_writes(&json!({"prepare":{"running":false,"repair":null}})),
            None
        );
        status["large-v2"]["stopping"] = json!(null);
        assert_eq!(model_writes(&status), None);
    }

    #[test]
    fn failed_model_request_stays_unknown_even_with_no_active_jobs() {
        let result = desktop_work_pending(|path| match path {
            "/api/models/status" => None,
            "/api/active-jobs" => Some(serde_json::json!({"busy":false})),
            _ => panic!("unexpected endpoint"),
        });
        assert_eq!(result, None);
        let status = serde_json::json!({"large-v2":{"downloading":false,"stopping":false},
            "prepare":{"running":false,"repair":null}});
        let result = desktop_work_pending(|path| match path {
            "/api/models/status" => Some(status.clone()),
            "/api/active-jobs" => Some(serde_json::json!({"busy":false})),
            _ => panic!("unexpected endpoint"),
        });
        assert_eq!(result, Some(false));
    }

    #[test]
    fn each_window_only_navigates_its_own_packaged_page() {
        let allowed = [
            "tauri://localhost/index.html",
            "http://tauri.localhost/index.html",
            "tauri://localhost/",
        ];
        let denied = [
            "file:///private/tmp/index.html",
            "http://tauri.localhost:1234/index.html",
            "http://tauri.localhost.invalid/index.html",
            "http://user@tauri.localhost/index.html",
            "http://tauri.localhost/desktop-maintenance.html",
        ];
        for address in allowed {
            assert!(local_desktop_page(
                &url::Url::parse(address).unwrap(),
                "/index.html"
            ));
        }
        for address in denied {
            assert!(!local_desktop_page(
                &url::Url::parse(address).unwrap(),
                "/index.html"
            ));
        }
        let url = url::Url::parse("http://tauri.localhost/desktop-maintenance.html").unwrap();
        assert!(local_desktop_page(&url, "/desktop-maintenance.html"));
        let updating = "/desktop-updating.html";
        let update_url = url::Url::parse("http://tauri.localhost/desktop-updating.html").unwrap();
        assert!(local_desktop_page(&update_url, updating));
        assert!(!local_desktop_page(&update_url, "/index.html"));
        assert!(!local_desktop_page(
            &update_url,
            "/desktop-maintenance.html"
        ));
        for address in [
            "http://tauri.localhost/",
            "http://tauri.localhost/desktop-maintenance.html",
            "https://example.test/desktop-updating.html",
        ] {
            assert!(!local_desktop_page(
                &url::Url::parse(address).unwrap(),
                updating
            ));
        }
    }

    #[test]
    fn desktop_state_uses_tingmo_on_a_fresh_profile_and_reuses_old_settings() {
        let home = std::env::temp_dir().join(format!(
            "tingmo-desktop-profile-test-{}",
            desktop_token().unwrap()
        ));
        let legacy = home.join(".video-subber");
        fs::create_dir_all(legacy.join("logs")).unwrap();
        assert_eq!(desktop_data_dir(&home), home.join(".tingmo"));
        fs::write(legacy.join("config.json"), b"{}").unwrap();
        assert_eq!(desktop_data_dir(&home), legacy);
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn startup_log_preserves_output_and_limits_retention() {
        let dir = std::env::temp_dir().join(format!(
            "tingmo-startup-log-test-{}",
            desktop_token().unwrap()
        ));
        fs::create_dir(&dir).unwrap();
        let log = StartupLog {
            path: dir.join("backend-startup.log"),
            lock: Arc::new(Mutex::new(())),
        };
        let previous = log.path.with_extension("log.1");
        // 模拟上次启动已写满，以及更久以前的一份旧日志。
        File::create(&log.path)
            .unwrap()
            .set_len(STARTUP_LOG_LIMIT)
            .unwrap();
        fs::write(&previous, "更旧的日志").unwrap();
        log.capture(io::Cursor::new("标准输出\n".as_bytes()))
            .join()
            .unwrap();
        log.capture(io::Cursor::new("异常输出\n".as_bytes()))
            .join()
            .unwrap();
        log.event("后台已退出：exit status: 7");

        assert_eq!(fs::metadata(previous).unwrap().len(), STARTUP_LOG_LIMIT);
        let current = fs::read_to_string(&log.path).unwrap();
        assert!(current.contains("标准输出\n"));
        assert!(current.contains("异常输出\n"));
        assert!(current.contains("exit status: 7"));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }
}
