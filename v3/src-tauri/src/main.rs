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

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder};

#[cfg(any(windows, test))]
mod install_layout;
#[cfg(windows)]
mod maintenance;
#[cfg(any(windows, test))]
mod uninstall;
mod update;

const STARTUP_LOG_LIMIT: u64 = 4 * 1024 * 1024;
const LOOPBACK: Ipv4Addr = Ipv4Addr::LOCALHOST;
const INTENT_UPDATE: u8 = 2;
#[cfg(windows)]
const UPDATE_SUCCEEDED: u8 = 4;
const SHOW_INSTANCE: &[u8; 11] = b"tingmo-show";
const UPDATE_INSTANCE: &[u8; 11] = b"tingmo-updt";

#[derive(Clone)]
struct StartupLog {
    path: PathBuf,
    #[cfg(not(any(windows, test)))]
    lock: Arc<Mutex<()>>,
    #[cfg(any(windows, test))]
    lock: Arc<Mutex<install_layout::LogState>>,
}

impl StartupLog {
    fn write(&self, data: &[u8]) -> io::Result<()> {
        self.append(data, true)
    }

    fn append(&self, data: &[u8], _flush: bool) -> io::Result<()> {
        #[cfg(not(any(windows, test)))]
        let _guard = self.lock.lock().expect("startup log mutex poisoned");
        #[cfg(any(windows, test))]
        let mut state = self.lock.lock().expect("startup log mutex poisoned");
        #[cfg(any(windows, test))]
        state.check(&self.path)?;
        if fs::metadata(&self.path).is_ok_and(|m| m.len() + data.len() as u64 > STARTUP_LOG_LIMIT) {
            let previous = self.path.with_extension("log.1");
            #[cfg(any(windows, test))]
            if !install_layout::owned_or_new(&previous) {
                return Err(io::Error::other("已保留原有的同名备份"));
            }
            match fs::remove_file(&previous) {
                Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err),
                _ => {}
            }
            fs::rename(&self.path, &previous)?;
            #[cfg(any(windows, test))]
            {
                state.written(&previous, b"", true)?;
                *state = install_layout::LogState::default();
            }
        }
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?
            .write_all(data)?;
        #[cfg(any(windows, test))]
        state.written(&self.path, data, _flush)?;
        Ok(())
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
                        if let Err(err) = log.append(&buffer[..len], false) {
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
            #[cfg(any(windows, test))]
            let _ = log.write(b"");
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
    #[cfg(windows)]
    address_handle: Mutex<Option<File>>,
}

impl InstanceLease {
    fn publish(&self, address: SocketAddr) -> io::Result<()> {
        // 这是重复启动时通知首个窗口的地址。HTTP 后台另外分配端口。
        #[cfg(windows)]
        if current_install_data().is_some() {
            use std::os::windows::fs::OpenOptionsExt;
            // 仅新建。系统在最后一个句柄关闭时清理，崩溃后也不用按文件名删除。
            let mut handle = File::options()
                .create_new(true)
                .write(true)
                .custom_flags(0x04000000)
                .open(&self.address_file)?;
            write!(handle, "{} {address}", std::process::id())?;
            *self.address_handle.lock().expect("address mutex poisoned") = Some(handle);
            return Ok(());
        }
        fs::write(
            &self.address_file,
            format!("{} {address}", std::process::id()),
        )
    }

    fn clear_address(&self) {
        #[cfg(windows)]
        if current_install_data().is_some() {
            self.address_handle
                .lock()
                .expect("address mutex poisoned")
                .take();
            return;
        }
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
    #[cfg(windows)]
    if let Some(root) = current_install_data() {
        return root;
    }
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

#[cfg(windows)]
fn current_install_data() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    install_layout::data_for_app(exe.parent()?).ok()
}

fn instance_dir() -> PathBuf {
    #[cfg(windows)]
    if let Some(dir) = current_install_data().and_then(|p| p.parent().map(|root| root.join("App")))
    {
        return dir;
    }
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
    #[cfg(windows)]
    install_layout::check_direct(&dir.join("desktop-instance.lock"))?;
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
    wait_exclusive_instance_at(&instance_dir(), timeout)
}

#[cfg(windows)]
fn wait_exclusive_instance_at(dir: &Path, timeout: Duration) -> io::Result<File> {
    let lock = open_instance_lock(dir)?;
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
                    #[cfg(windows)]
                    address_handle: Mutex::default(),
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
    child: Option<BackendChild>,
    readers: Vec<thread::JoinHandle<()>>,
    failure: Option<String>,
    port: u16,
    token: String,
    restart: bool,
    stopping: bool,
}

struct BackendChild {
    child: Child,
    #[cfg(windows)]
    job: windows_backend::JobObject,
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
async fn desktop_finish(app: tauri::AppHandle, force: bool) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let lifecycle = app.state::<DesktopLifecycle>();
        if lifecycle.finishing.swap(true, Ordering::AcqRel) {
            return Ok(false);
        }
        let result = (|| {
            let package = app.state::<update::Updates>().checked_package()?;
            let backend = app.state::<BackendState>();
            if !force && desktop_backend_busy(&backend) != Some(false) {
                return Ok(false);
            }
            package.launch()?;
            kill_backend(&backend);
            app.exit(0);
            Ok(true)
        })();
        if !matches!(result, Ok(true)) {
            lifecycle.finishing.store(false, Ordering::Release);
        }
        result
    })
    .await
    .map_err(|_| "暂时无法安装更新。".to_string())?
}

#[tauri::command]
async fn desktop_backend_status(
    state: tauri::State<'_, BackendState>,
) -> Result<(u16, String, String, String), String> {
    let process = state.process.lock().expect("backend mutex poisoned");
    let (port, token, failure) = process.status();
    Ok((
        port,
        token,
        failure,
        state.log.path.to_string_lossy().into_owned(),
    ))
}

#[tauri::command]
async fn restart_desktop_backend(state: tauri::State<'_, BackendState>) -> Result<(), String> {
    let mut process = state.process.lock().expect("backend mutex poisoned");
    process.request_restart();
    Ok(())
}

#[tauri::command]
async fn desktop_pick_video(
    _window: tauri::WebviewWindow,
    folder: bool,
) -> Result<Option<String>, String> {
    #[cfg(windows)]
    let picker = {
        let owner = _window.hwnd().map_err(|err| err.to_string())?.0 as usize;
        move || windows_picker::pick_path(folder, owner as *mut std::ffi::c_void)
    };
    #[cfg(not(windows))]
    let picker = move || pick_path(folder);
    tauri::async_runtime::spawn_blocking(picker)
        .await
        .map_err(|err| err.to_string())?
}

#[cfg(not(windows))]
fn pick_path(folder: bool) -> Result<Option<String>, String> {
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
    #[cfg(not(target_os = "macos"))]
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
        #[cfg(not(target_os = "macos"))]
        if output.status.code() == Some(1) {
            return Ok(None);
        }
        return Err("无法打开系统选择窗口".into());
    }
    let path = String::from_utf8(output.stdout).map_err(|_| "无法读取所选路径".to_string())?;
    let path = path.strip_suffix('\n').unwrap_or(&path).to_owned();
    Ok((!path.is_empty()).then_some(path))
}

#[cfg(windows)]
mod windows_picker {
    use std::{
        ffi::c_void,
        ptr::{null, null_mut, NonNull},
        slice,
    };

    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const COINIT_DISABLE_OLE1DDE: u32 = 0x4;
    const CLSCTX_INPROC_SERVER: u32 = 0x1;
    const FOS_NOCHANGEDIR: u32 = 0x8;
    const FOS_PICKFOLDERS: u32 = 0x20;
    const FOS_FORCEFILESYSTEM: u32 = 0x40;
    const SIGDN_FILESYSPATH: u32 = 0x8005_8000;
    const HRESULT_CANCELLED: i32 = 0x8007_04c7u32 as i32;

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);

    const CLSID_FILE_OPEN_DIALOG: Guid = Guid(
        0xdc1c5a9c,
        0xe88a,
        0x4dde,
        [0xa5, 0xa1, 0x60, 0xf8, 0x2a, 0x20, 0xae, 0xf7],
    );
    const IID_IFILE_OPEN_DIALOG: Guid = Guid(
        0xd57c7288,
        0xd4ad,
        0x4768,
        [0xbe, 0x02, 0x9d, 0x96, 0x95, 0x32, 0xd9, 0x60],
    );

    #[repr(C)]
    struct UnknownVtable {
        _query_interface: usize,
        _add_ref: usize,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    // IFileOpenDialog 继承 IFileDialog。只声明会调用的方法，保留其余方法的槽位。
    #[repr(C)]
    struct FileDialogVtable {
        _unknown: UnknownVtable,
        show: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
        _set_file_types_through_unadvise: [usize; 5],
        set_options: unsafe extern "system" fn(*mut c_void, u32) -> i32,
        get_options: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
        _set_default_folder_through_set_file_name_label: [usize; 9],
        get_result: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32,
    }

    #[repr(C)]
    struct ShellItemVtable {
        _unknown: UnknownVtable,
        _bind_to_handler: usize,
        _get_parent: usize,
        get_display_name: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u16) -> i32,
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *const c_void, flags: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            class: *const Guid,
            outer: *mut c_void,
            context: u32,
            interface: *const Guid,
            result: *mut *mut c_void,
        ) -> i32;
        fn CoTaskMemFree(memory: *mut c_void);
    }

    struct ComApartment;

    impl Drop for ComApartment {
        fn drop(&mut self) {
            unsafe { CoUninitialize() };
        }
    }

    struct ComPointer(NonNull<c_void>);

    impl ComPointer {
        // COM 接口指针的第一个地址指向方法表。调用方必须使用该接口对应的方法表类型。
        unsafe fn vtable<T>(&self) -> &T {
            unsafe { &**self.0.as_ptr().cast::<*const T>() }
        }
    }

    impl Drop for ComPointer {
        fn drop(&mut self) {
            unsafe { (self.vtable::<UnknownVtable>().release)(self.0.as_ptr()) };
        }
    }

    fn check_hresult(result: i32, message: &str) -> Result<(), String> {
        if result < 0 {
            return Err(format!("{message}（{result:#010x}）"));
        }
        Ok(())
    }

    pub(super) fn pick_path(folder: bool, owner: *mut c_void) -> Result<Option<String>, String> {
        const OPEN_ERROR: &str = "无法打开系统选择窗口";
        const PATH_ERROR: &str = "无法读取所选路径";
        check_hresult(
            unsafe { CoInitializeEx(null(), COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) },
            OPEN_ERROR,
        )?;
        let _apartment = ComApartment;

        let mut dialog = null_mut();
        check_hresult(
            unsafe {
                CoCreateInstance(
                    &CLSID_FILE_OPEN_DIALOG,
                    null_mut(),
                    CLSCTX_INPROC_SERVER,
                    &IID_IFILE_OPEN_DIALOG,
                    &mut dialog,
                )
            },
            OPEN_ERROR,
        )?;
        let dialog = ComPointer(NonNull::new(dialog).ok_or(OPEN_ERROR)?);
        let methods = unsafe { dialog.vtable::<FileDialogVtable>() };
        let raw_dialog = dialog.0.as_ptr();
        let mut options = 0;
        check_hresult(
            unsafe { (methods.get_options)(raw_dialog, &mut options) },
            OPEN_ERROR,
        )?;
        options |= FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR;
        if folder {
            options |= FOS_PICKFOLDERS;
        }
        check_hresult(
            unsafe { (methods.set_options)(raw_dialog, options) },
            OPEN_ERROR,
        )?;
        let shown = unsafe { (methods.show)(raw_dialog, owner) };
        if shown == HRESULT_CANCELLED {
            return Ok(None);
        }
        check_hresult(shown, OPEN_ERROR)?;

        let mut item = null_mut();
        check_hresult(
            unsafe { (methods.get_result)(raw_dialog, &mut item) },
            PATH_ERROR,
        )?;
        let item = ComPointer(NonNull::new(item).ok_or(PATH_ERROR)?);
        let methods = unsafe { item.vtable::<ShellItemVtable>() };
        let mut path = null_mut();
        check_hresult(
            unsafe { (methods.get_display_name)(item.0.as_ptr(), SIGDN_FILESYSPATH, &mut path) },
            PATH_ERROR,
        )?;
        if path.is_null() {
            return Err(PATH_ERROR.into());
        }
        // GetDisplayName 返回系统分配的零结尾 UTF-16 路径，转完即还给系统。
        let mut length = 0;
        unsafe {
            while *path.add(length) != 0 {
                length += 1;
            }
            let result = String::from_utf16(slice::from_raw_parts(path, length));
            CoTaskMemFree(path.cast());
            result.map(Some).map_err(|_| PATH_ERROR.into())
        }
    }
}

fn prepare_backend(log: &StartupLog) -> io::Result<(u16, String)> {
    #[cfg(windows)]
    install_layout::check_direct(&log.path)?;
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

#[cfg(any(windows, test))]
fn configure_backend_storage(command: &mut Command, install: &Path) -> io::Result<()> {
    install_layout::check_data(install)?;
    let root = install_layout::data_for_app(install)?;
    let temp = root.join("temp");
    install_layout::directory(&temp)?;
    for key in ["TMP", "TEMP", "TMPDIR"] {
        command.env(key, &temp);
    }
    for (key, folder) in [
        ("HF_HOME", "huggingface"),
        ("HF_HUB_CACHE", "huggingface/hub"),
        ("HUGGINGFACE_HUB_CACHE", "huggingface/hub"),
        ("MODELSCOPE_CACHE", "modelscope"),
        ("TORCH_HOME", "torch"),
        ("XDG_CACHE_HOME", "cache"),
        ("NUMBA_CACHE_DIR", "numba"),
        ("CUDA_CACHE_PATH", "cuda"),
    ] {
        let path = temp.join(folder);
        install_layout::check_direct(&path)?;
        command.env(key, path);
    }
    Ok(())
}

fn spawn_backend(resource_dir: Option<&Path>, port: u16, token: &str) -> io::Result<BackendChild> {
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
                #[cfg(windows)]
                configure_backend_storage(&mut command, install)?;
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
    let result = windows_backend::spawn(&mut command);
    #[cfg(not(windows))]
    let result = command.spawn().map(|child| BackendChild { child });
    result.map_err(|err| {
        io::Error::new(
            err.kind(),
            format!("{}: {err}", command.get_program().to_string_lossy()),
        )
    })
}

fn stop_child(process: &mut BackendProcess, log: &StartupLog) {
    if let Some(mut backend) = process.child.take() {
        #[cfg(windows)]
        if let Err(err) = backend.job.terminate() {
            log.event(&format!("结束后台进程组失败，关闭进程组句柄：{err}"));
            drop(backend.job); // 最后一个句柄关闭时，Windows 也会终止作业中的全部进程。
            let _ = backend.child.kill();
        }
        #[cfg(not(windows))]
        terminate_backend(&mut backend.child);
        match backend.child.wait() {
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
pub(crate) fn terminate_backend(child: &mut Child) {
    let _ = child.kill();
}

#[cfg(not(any(unix, windows)))]
fn terminate_backend(child: &mut Child) {
    let _ = child.kill();
}

#[cfg(windows)]
mod windows_backend {
    use super::{io, thread, BackendChild, Child, Command, Duration};
    use std::{
        ffi::c_void,
        mem::size_of,
        os::windows::{
            io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle},
            process::CommandExt,
        },
        ptr::{null, null_mut},
    };

    const CREATE_SUSPENDED: u32 = 0x0000_0004;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION: i32 = 1;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SUSPEND_RESUME: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: RawHandle = -1_isize as RawHandle;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimits {
        _process_time_limit: i64,
        _job_time_limit: i64,
        limit_flags: u32,
        _min_working_set_size: usize,
        _max_working_set_size: usize,
        _active_process_limit: u32,
        _affinity: usize,
        _priority_class: u32,
        _scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimits {
        basic: BasicLimits,
        _io_counters: [u64; 6],
        _process_memory_limit: usize,
        _job_memory_limit: usize,
        _peak_process_memory_used: usize,
        _peak_job_memory_used: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct BasicAccounting {
        _times: [i64; 4],
        _total_page_fault_count: u32,
        _total_processes: u32,
        active_processes: u32,
        _total_terminated_processes: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ThreadEntry {
        size: u32,
        _usage: u32,
        thread_id: u32,
        owner_process_id: u32,
        _base_priority: i32,
        _delta_priority: i32,
        _flags: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> RawHandle;
        fn SetInformationJobObject(
            job: RawHandle,
            class: i32,
            info: *const c_void,
            size: u32,
        ) -> i32;
        fn QueryInformationJobObject(
            job: RawHandle,
            class: i32,
            info: *mut c_void,
            size: u32,
            written: *mut u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: RawHandle, process: RawHandle) -> i32;
        fn TerminateJobObject(job: RawHandle, exit_code: u32) -> i32;
        fn CreateToolhelp32Snapshot(flags: u32, process_id: u32) -> RawHandle;
        fn Thread32First(snapshot: RawHandle, entry: *mut ThreadEntry) -> i32;
        fn Thread32Next(snapshot: RawHandle, entry: *mut ThreadEntry) -> i32;
        fn OpenThread(access: u32, inherit: i32, thread_id: u32) -> RawHandle;
        fn ResumeThread(thread: RawHandle) -> u32;
    }

    fn check_call(result: i32) -> io::Result<()> {
        if result == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub(super) struct JobObject(OwnedHandle);

    impl JobObject {
        fn new() -> io::Result<Self> {
            // 无名称、不可继承：只有听墨持有控制句柄。
            let handle = unsafe { CreateJobObjectW(null(), null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let job = Self(unsafe { OwnedHandle::from_raw_handle(handle) });
            let mut limits = ExtendedLimits::default();
            limits.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            check_call(unsafe {
                SetInformationJobObject(
                    handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    (&limits as *const ExtendedLimits).cast(),
                    size_of::<ExtendedLimits>() as u32,
                )
            })?;
            Ok(job)
        }

        pub(super) fn active_processes(&self) -> io::Result<u32> {
            let mut accounting = BasicAccounting::default();
            check_call(unsafe {
                QueryInformationJobObject(
                    self.0.as_raw_handle(),
                    JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
                    (&mut accounting as *mut BasicAccounting).cast(),
                    size_of::<BasicAccounting>() as u32,
                    null_mut(),
                )
            })?;
            Ok(accounting.active_processes)
        }

        pub(super) fn terminate(&self) -> io::Result<()> {
            check_call(unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) })?;
            // 等所有后代退出，再释放桌面实例锁，避免重开时旧后台仍占用文件。
            while self.active_processes()? != 0 {
                thread::sleep(Duration::from_millis(10));
            }
            Ok(())
        }
    }

    fn resume_initial_thread(child: &Child) -> io::Result<()> {
        // Command 没有稳定接口可取初始线程句柄。挂起进程此时只有初始线程。
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snapshot == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot) };
        let entry_size = size_of::<ThreadEntry>() as u32;
        let mut entry = ThreadEntry {
            size: entry_size,
            ..ThreadEntry::default()
        };
        check_call(unsafe { Thread32First(snapshot.as_raw_handle(), &mut entry) })?;
        while entry.owner_process_id != child.id() {
            entry.size = entry_size;
            check_call(unsafe { Thread32Next(snapshot.as_raw_handle(), &mut entry) })?;
        }
        let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.thread_id) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let handle = unsafe { OwnedHandle::from_raw_handle(handle) };
        match unsafe { ResumeThread(handle.as_raw_handle()) } {
            1 => Ok(()),
            u32::MAX => Err(io::Error::last_os_error()),
            count => Err(io::Error::other(format!(
                "后台初始线程挂起计数异常：{count}"
            ))),
        }
    }

    pub(super) fn spawn(command: &mut Command) -> io::Result<BackendChild> {
        let job = JobObject::new()?;
        let mut child = command
            .creation_flags(CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS)
            .spawn()?;
        // 先加入作业再放行，防止后台在被纳管前就启动 Python 或 FFmpeg。
        let started = check_call(unsafe {
            AssignProcessToJobObject(job.0.as_raw_handle(), child.as_raw_handle())
        })
        .and_then(|()| resume_initial_thread(&child));
        if let Err(error) = started {
            drop(job);
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        Ok(BackendChild { child, job })
    }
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
                        Ok((mut backend, port, token)) => {
                            process.port = port;
                            process.token = token;
                            state
                                .log
                                .event(&format!("后台进程已创建，PID {}", backend.child.id()));
                            if let Some(stdout) = backend.child.stdout.take() {
                                process.readers.push(state.log.capture(stdout));
                            }
                            if let Some(stderr) = backend.child.stderr.take() {
                                process.readers.push(state.log.capture(stderr));
                            }
                            process.child = Some(backend);
                        }
                        Err(err) => {
                            let reason = format!("无法启动后台进程：{err}");
                            state.log.event(&reason);
                            process.failure = Some(reason);
                        }
                    }
                }
                if let Some(backend) = process.child.as_mut() {
                    let failure = match backend.child.try_wait() {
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

fn desktop_webview<'a>(
    app: &'a tauri::App,
    label: &str,
    url: WebviewUrl,
    _install: Option<&Path>,
) -> tauri::Result<WebviewWindowBuilder<'a, tauri::Wry, tauri::App>> {
    let builder = WebviewWindowBuilder::new(app, label, url);
    #[cfg(windows)]
    {
        let executable;
        let install = match _install {
            Some(install) => install,
            None => {
                executable = std::env::current_exe()?;
                executable
                    .parent()
                    .ok_or_else(|| io::Error::other("无法定位听墨程序目录"))?
            }
        };
        if install_layout::data_for_app(install).is_ok() {
            let directory = install_layout::windows_data::window_directory(install)?;
            return Ok(builder.data_directory(directory));
        }
    }
    Ok(builder)
}

fn desktop_context() -> tauri::Context<tauri::Wry> {
    tauri::generate_context!()
}

fn main() {
    #[cfg(windows)]
    let intent = {
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        match args.first().and_then(|arg| arg.to_str()) {
            Some("--tingmo-setup") => {
                let ok = install_layout::run(&args[1..]).is_ok();
                std::process::exit(if ok { 0 } else { 1 });
            }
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
    #[cfg(windows)]
    if let Err(error) = update::check_desktop_installation() {
        update::show_setup_message(&error);
        return;
    }
    let instance = match claim_instance(&instance_dir(), intent == INTENT_UPDATE) {
        Ok(Some(instance)) => instance,
        Ok(None) => return,
        Err(err) => {
            eprintln!("无法取得听墨的桌面实例锁：{err}");
            tauri::Builder::default()
                .setup(move |app| {
                    desktop_webview(
                        app,
                        "startup-error",
                        WebviewUrl::App("desktop-startup-error.html".into()),
                        None,
                    )?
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
    #[cfg(windows)]
    let log_path = if install_layout::owned_or_new(&log_path) {
        log_path
    } else {
        log_path.with_file_name(format!("backend-startup-{}.log", std::process::id()))
    };
    let log = StartupLog {
        path: log_path,
        lock: Arc::new(Mutex::default()),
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
            let window = desktop_webview(app, "main", WebviewUrl::App("index.html".into()), None)?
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
        .build(desktop_context())
        .expect("听墨桌面窗口初始化失败");

    app.run(move |handle, event| match event {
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
    fn desktop_picker_and_close_are_native() {
        let source = include_str!("main.rs");
        let picker = source
            .split("async fn desktop_pick_video")
            .nth(1)
            .unwrap()
            .split("fn prepare_backend")
            .next()
            .unwrap();
        assert!(
            !picker.contains("powershell.exe"),
            "选片仍启动了 PowerShell"
        );
        assert!(picker.contains("windows_picker::pick_path(folder, owner"));
        assert!(picker.contains("IID_IFILE_OPEN_DIALOG") && picker.contains("FOS_PICKFOLDERS"));
        assert!(picker.contains("String::from_utf16") && picker.contains("HRESULT_CANCELLED"));
        let event_loop = source
            .split("    let app = tauri::Builder::default()")
            .nth(1)
            .unwrap()
            .split("#[cfg(test)]")
            .next()
            .unwrap();
        assert!(
            !event_loop.contains("INTENT_CLOSE"),
            "普通关窗仍交给网页确认"
        );
        assert!(!event_loop.contains("prevent_close") && !event_loop.contains("prevent_exit"));
        assert!(event_loop.contains("tauri::RunEvent::Exit =>"));
        assert!(event_loop.contains("kill_backend(&handle.state::<BackendState>())"));
    }

    #[cfg(windows)]
    const WINDOWS_BACKEND_TEST_ROLE: &str = "TINGMO_TEST_WINDOWS_BACKEND_ROLE";

    #[test]
    fn windows_backend_spawns_at_below_normal_priority() {
        let backend = include_str!("main.rs")
            .split("mod windows_backend {")
            .nth(1)
            .unwrap()
            .split("fn launch_backend")
            .next()
            .unwrap();
        let flags = backend.split(".creation_flags(").nth(1).unwrap();
        let flags = flags.split(')').next().unwrap();
        assert_eq!(
            flags, "CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS",
            "后台启动时缺少 Windows 降优先级标志"
        );
        assert!(backend.contains("const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;"));
    }

    #[cfg(windows)]
    fn backend_fixture_command(role: &str) -> Command {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", "tests::windows_backend_process_fixture"]);
        command.env(WINDOWS_BACKEND_TEST_ROLE, role);
        command
    }

    #[cfg(windows)]
    #[test]
    fn windows_backend_process_fixture() {
        match std::env::var(WINDOWS_BACKEND_TEST_ROLE).as_deref() {
            Ok("root") => assert!(backend_fixture_command("middle")
                .status()
                .unwrap()
                .success()),
            Ok("middle") => {
                // 与父进程独立退出的 FFmpeg 一样，后代会继续运行。
                let _leaf = backend_fixture_command("leaf").spawn().unwrap();
            }
            Ok("leaf") => thread::sleep(Duration::from_secs(60)),
            _ => {}
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_backend_shutdown_reaps_grandchild_after_root_exit() {
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetPriorityClass(process: std::os::windows::io::RawHandle) -> u32;
        }

        let mut command = backend_fixture_command("root");
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut backend = windows_backend::spawn(&mut command).unwrap();
        assert_eq!(
            unsafe { GetPriorityClass(backend.child.as_raw_handle()) },
            0x0000_4000
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = backend.child.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            assert!(Instant::now() < deadline, "测试后台未能正常退出");
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            backend.job.active_processes().unwrap(),
            1,
            "孙进程应仍在作业中"
        );
        backend.job.terminate().unwrap();
        assert_eq!(backend.job.active_processes().unwrap(), 0);
    }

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
                #[cfg(windows)]
                address_handle: Mutex::default(),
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
    fn managed_startup_log_stream_and_rotation_only_record_appended_bytes() {
        let dir = std::env::temp_dir().join(desktop_token().unwrap());
        fs::create_dir_all(dir.join("Data/logs")).unwrap();
        let log = StartupLog {
            path: dir.join("Data/logs/backend-startup.log"),
            lock: Arc::new(Mutex::default()),
        };
        let backup = log.path.with_extension("log.1");
        log.write(b"header").unwrap();
        log.capture(io::Cursor::new(vec![1; STARTUP_LOG_LIMIT as usize - 6]))
            .join()
            .unwrap();
        assert!(install_layout::owned_or_new(&log.path));
        log.write(b"next").unwrap();
        assert!(install_layout::owned_or_new(&backup));
        assert!(install_layout::owned_or_new(&log.path));
        fs::write(&log.path, b"personal").unwrap();
        assert!(log.write(b"unwanted").is_err());
        assert_eq!(fs::read(&log.path).unwrap(), b"personal");
        assert!(!install_layout::owned_or_new(&log.path));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn preserves_unknown_startup_log_and_its_backup() {
        let dir = std::env::temp_dir().join(desktop_token().unwrap());
        fs::create_dir_all(dir.join("Data/logs")).unwrap();
        let log = StartupLog {
            path: dir.join("Data/logs/backend-startup.log"),
            lock: Arc::new(Mutex::default()),
        };
        let backup = log.path.with_extension("log.1");
        fs::write(&backup, b"private backup").unwrap();
        File::create(&log.path)
            .unwrap()
            .set_len(STARTUP_LOG_LIMIT)
            .unwrap();
        let _ = log.write(b"new");
        assert!(fs::read(&backup).unwrap() == b"private backup");
        assert_eq!(fs::metadata(&log.path).unwrap().len(), STARTUP_LOG_LIMIT);
        fs::remove_dir_all(dir).unwrap();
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
            lock: Arc::new(Mutex::default()),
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
