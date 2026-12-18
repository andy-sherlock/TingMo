use serde::Serialize;

#[derive(Clone, Serialize)]
pub(crate) struct Status {
    pub(crate) phase: &'static str,
    pub(crate) message: Option<String>,
}

impl Status {
    fn phase(phase: &'static str) -> Self {
        Self {
            phase,
            message: None,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Updates {
    #[cfg(windows)]
    inner: std::sync::Arc<std::sync::Mutex<windows::State>>,
}

impl Updates {
    pub(crate) fn status(&self, retry: bool) -> Status {
        #[cfg(windows)]
        return windows::status(self, retry);
        #[cfg(not(windows))]
        {
            let _ = retry;
            Status::phase("disabled")
        }
    }

    pub(crate) fn checked_package(&self) -> Result<Package, String> {
        #[cfg(windows)]
        return windows::checked_package(self);
        #[cfg(not(windows))]
        Err("此系统暂未配置听墨更新。".into())
    }
}

pub(crate) struct Package {
    #[cfg(any(windows, test))]
    path: std::path::PathBuf,
    #[cfg(any(windows, test))]
    sha256: String,
}

impl Package {
    pub(crate) fn launch(&self) -> Result<(), String> {
        #[cfg(windows)]
        return windows::launch(self);
        #[cfg(not(windows))]
        Err("此系统暂未配置听墨更新。".into())
    }
}

#[cfg(any(windows, test))]
pub(crate) mod cache {
    use super::Package;
    use sha2::{Digest, Sha256};
    use std::{
        fs,
        io::{self, Read},
        path::Path,
    };
    use url::Url;

    pub(super) const MAX_PACKAGE: u64 = 2 * 1024 * 1024 * 1024;

    pub(super) struct Source {
        pub(super) url: Url,
        pub(super) sha256: String,
    }

    pub(super) fn valid_digest(value: &str) -> bool {
        value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    impl Source {
        pub(super) fn parse(address: &str, sha256: &str) -> Result<Self, String> {
            let url = Url::parse(address).map_err(|_| "测试更新源地址无效。")?;
            if url.scheme() != "http"
                || url.host_str() != Some("127.0.0.1")
                || !url.username().is_empty()
                || url.password().is_some()
                || url.fragment().is_some()
            {
                return Err("测试更新源必须是本机 127.0.0.1 的 HTTP 地址。".into());
            }
            if !valid_digest(sha256) {
                return Err("测试更新源缺少预先指定的 SHA-256 校验值。".into());
            }
            Ok(Self {
                url,
                sha256: sha256.to_ascii_lowercase(),
            })
        }
    }

    #[cfg(test)]
    pub(super) fn digest(value: &[u8]) -> String {
        format!("{:x}", Sha256::digest(value))
    }

    pub(crate) fn is_redirect(metadata: &fs::Metadata) -> bool {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            // Junctions and other reparse points can change the actual target.
            if metadata.file_attributes() & 0x400 != 0 {
                return true;
            }
        }
        metadata.file_type().is_symlink()
    }

    pub(super) fn verified_file(path: &Path, expected: &str) -> io::Result<Option<fs::File>> {
        let metadata = fs::symlink_metadata(path)?;
        if !metadata.is_file() || is_redirect(&metadata) || metadata.len() > MAX_PACKAGE {
            return Ok(None);
        }
        let mut options = fs::OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(1).custom_flags(0x00200000);
        }
        let mut file = options.open(path)?;
        if is_redirect(&file.metadata()?) {
            return Ok(None);
        }
        let mut input = (&mut file).take(MAX_PACKAGE + 1);
        let mut magic = [0u8; 2];
        if input.read_exact(&mut magic).is_err() || magic != *b"MZ" {
            return Ok(None);
        }
        let mut hash = Sha256::new();
        hash.update(magic);
        io::copy(&mut input, &mut hash)?;
        Ok((input.limit() != 0 && format!("{:x}", hash.finalize()) == expected).then_some(file))
    }

    pub(super) fn verify(path: &Path, expected: &str) -> bool {
        verified_file(path, expected).is_ok_and(|file| file.is_some())
    }

    pub(super) fn prepare(
        source: &Source,
        dir: &Path,
        partial: &Path,
        download: impl FnOnce(&Url, &Path) -> Result<bool, String>,
    ) -> Result<Option<Package>, String> {
        let path = dir.join(format!("{}.exe", source.sha256));
        let package = Package {
            path,
            sha256: source.sha256.clone(),
        };
        if verify(&package.path, &package.sha256) {
            return Ok(Some(package));
        }
        if !matches!(package.path.try_exists(), Ok(false)) {
            return Err("同名更新文件无法确认归属，请检查更新目录。".into());
        }
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(partial)
            .map_err(|_| "无法创建临时更新文件。")?;
        let identity =
            crate::install_layout::identity(partial).map_err(|_| "无法核对临时更新文件。")?;
        let same_file = || crate::install_layout::identity(partial).ok() == Some(identity);
        let result = (|| {
            if !download(&source.url, partial)? {
                return Ok(None);
            }
            if !verify(partial, &package.sha256) || !same_file() {
                return Err("安装包校验失败，已保留当前版本。".into());
            }
            // 同一 NTFS 目录内先建立不可覆盖的名称，再撤掉临时名，防止下载期间出现同名文件。
            fs::hard_link(partial, &package.path).map_err(|_| "无法安全保存已校验的安装包。")?;
            fs::remove_file(partial).map_err(|_| "无法清理更新包临时文件。")?;
            crate::install_layout::register(&package.path, Some(&package.sha256))
                .map_err(|_| "无法记录更新包归属。")?;
            Ok(Some(package))
        })();
        if same_file() {
            let _ = fs::remove_file(partial);
        }
        result
    }

    pub(super) fn finish_install<Lease>(
        lock: Lease,
        mut install: impl FnMut() -> Result<Option<bool>, String>,
        mut retry: impl FnMut() -> bool,
        reopen: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let committed = loop {
            match install()? {
                Some(false) if retry() => continue,
                outcome => break outcome == Some(true),
            }
        };
        drop(lock);
        if committed {
            reopen()
        } else {
            Ok(())
        }
    }
}

#[cfg(any(windows, test))]
pub(crate) fn install_pending(install: &std::path::Path) -> std::io::Result<bool> {
    match std::fs::symlink_metadata(install.join(".tingmo-install-pending")) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

#[cfg(any(windows, test))]
fn install_committed(desktop: &std::path::Path, exited_successfully: bool) -> bool {
    exited_successfully
        && desktop.is_file()
        && desktop
            .parent()
            .is_some_and(|install| matches!(install_pending(install), Ok(false)))
}

#[cfg(any(windows, test))]
fn update_window_may_close(elapsed: Option<std::time::Duration>) -> bool {
    elapsed.is_some_and(|duration| duration >= std::time::Duration::from_secs(180))
}

#[cfg(any(windows, test))]
#[derive(Default)]
struct InstallWait(std::sync::Mutex<Option<std::time::Instant>>);

#[cfg(any(windows, test))]
impl InstallWait {
    fn begin(&self, now: std::time::Instant) {
        *self.0.lock().expect("install wait mutex poisoned") = Some(now);
    }

    fn cancel_if_timed_out(&self, now: std::time::Instant) {
        let mut since = self.0.lock().expect("install wait mutex poisoned");
        if update_window_may_close(since.map(|start| now.saturating_duration_since(start))) {
            *since = None;
        }
    }

    // poll 返回 None 表示安装器仍在运行。等待函数返回 None 表示用户取消等待。
    fn wait_for_exit(&self, mut poll: impl FnMut() -> Option<bool>) -> Option<bool> {
        loop {
            let status = poll();
            let mut since = self.0.lock().expect("install wait mutex poisoned");
            since.as_ref()?;
            if status.is_some() {
                *since = None;
                return status;
            }
            drop(since);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

#[cfg(windows)]
#[tauri::command]
fn close_update_window(window: tauri::WebviewWindow) {
    let _ = window.close();
}

#[cfg(windows)]
pub(crate) fn setup_lease_held(install: &std::path::Path) -> std::io::Result<bool> {
    use std::os::windows::fs::OpenOptionsExt;
    // 卸载器以共享模式 0 持有安装保护。启动探测彼此允许读取，否则同时双击会互报维护中。
    match std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0x7)
        .custom_flags(0x00200000)
        .open(install.join(".tingmo-setup.lock"))
    {
        Ok(_) => Ok(false),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) if err.raw_os_error() == Some(32) => Ok(true),
        Err(err) => Err(err),
    }
}

#[cfg(windows)]
pub(crate) fn check_desktop_installation() -> Result<(), String> {
    let desktop = std::env::current_exe().map_err(|err| format!("无法定位当前安装。\n{err}"))?;
    let install = desktop.parent().ok_or("无法定位当前安装。")?;
    if setup_lease_held(install).map_err(|err| format!("无法核对安装占用情况。\n{err}"))?
    {
        return Err("听墨正在安装或卸载。请在安装窗口结束后重新打开。".into());
    }
    if install_pending(install).map_err(|err| format!("无法读取安装状态。\n{err}"))? {
        return Err("程序文件尚未安装完整。请重新运行已保留的安装包，完成后再打开听墨。".into());
    }
    if !cfg!(debug_assertions) || crate::install_layout::data_for_app(install).is_ok() {
        crate::install_layout::check_data(install)
            .map_err(|err| format!("无法核对安装和资料目录。\n{}\n{err}", install.display()))?;
    }
    Ok(())
}

#[cfg(windows)]
mod windows {
    use super::{
        cache, install_committed, setup_lease_held, InstallWait, Package, Status, Updates,
    };
    use serde::Deserialize;
    use std::{
        env,
        ffi::OsString,
        fs, io,
        os::windows::process::CommandExt,
        path::{Path, PathBuf},
        process::{Command, Stdio},
        thread,
        time::{Duration, Instant},
    };
    use tauri::Manager;

    const SOURCE_FILE: &str = "tingmo-test-update.json";

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SourceConfig {
        url: String,
        sha256: String,
    }

    pub(super) struct State {
        status: Status,
        package: Option<Package>,
        started: bool,
    }

    impl Default for State {
        fn default() -> Self {
            Self {
                status: Status::phase("disabled"),
                package: None,
                started: false,
            }
        }
    }

    pub(super) fn status(updates: &Updates, retry: bool) -> Status {
        let mut state = updates.inner.lock().expect("update state mutex poisoned");
        if !state.started || (retry && matches!(state.status.phase, "disabled" | "failed" | "none"))
        {
            state.started = true;
            state.package = None;
            state.status = Status::phase("checking");
            let updates = updates.clone();
            thread::spawn(move || check(updates));
        }
        state.status.clone()
    }

    fn cache_dir(desktop: &Path) -> Result<PathBuf, String> {
        let app = desktop.parent().ok_or("无法定位当前安装。")?;
        crate::install_layout::check_data(app).map_err(|_| "无法核对安装位置。")?;
        let directory = crate::install_layout::data_for_app(app)
            .map_err(|_| "无法定位当前安装的资料。")?
            .join("updates");
        crate::install_layout::directory(&directory)
            .map_err(|_| "更新缓存不可写或指向了其他位置。")?;
        Ok(directory)
    }

    fn configured_source(desktop: &Path) -> Result<Option<cache::Source>, String> {
        let install = desktop.parent().ok_or("无法定位当前安装。")?;
        let file = install.join(SOURCE_FILE);
        let metadata = match fs::symlink_metadata(&file) {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err("无法读取测试更新源配置。".into()),
        };
        if !metadata.is_file() || cache::is_redirect(&metadata) || metadata.len() > 8192 {
            return Err("测试更新源配置文件无效。".into());
        }
        let bytes = fs::read(file).map_err(|_| "无法读取测试更新源配置。")?;
        let cfg: SourceConfig =
            serde_json::from_slice(&bytes).map_err(|_| "测试更新源配置格式无效。")?;
        cache::Source::parse(&cfg.url, &cfg.sha256).map(Some)
    }

    fn check(updates: Updates) {
        let result = (|| {
            let desktop = env::current_exe().map_err(|_| "无法定位当前安装。")?;
            let Some(source) = configured_source(&desktop)? else {
                return Ok(("disabled", None));
            };
            let dir = cache_dir(&desktop)?;
            if dir.join(format!("{}.applied", source.sha256)).is_file() {
                return Ok(("none", None));
            }
            let nonce = crate::desktop_token().map_err(|_| "无法准备更新下载。")?;
            let partial = dir.join(format!("{nonce}.partial"));
            cache::prepare(&source, &dir, &partial, |address, file| {
                updates
                    .inner
                    .lock()
                    .expect("update state mutex poisoned")
                    .status = Status::phase("downloading");
                download(address, file)
            })
            .map(|package| ("none", package))
        })();
        let mut state = updates.inner.lock().expect("update state mutex poisoned");
        state.status = match result {
            Ok((_, Some(package))) => {
                state.package = Some(package);
                Status::phase("ready")
            }
            Ok((phase, None)) => Status::phase(phase),
            Err(message) => Status {
                phase: "failed",
                message: Some(message),
            },
        };
    }

    fn download(address: &url::Url, file: &Path) -> Result<bool, String> {
        let curl = crate::windows_system32().join("curl.exe");
        let result = Command::new(curl)
            .args([
                "-q",
                "--silent",
                "--show-error",
                "--noproxy",
                "*",
                "--proto",
                "=http",
                "--connect-timeout",
                "5",
                "--max-time",
                "480",
                "--max-filesize",
            ])
            .arg(cache::MAX_PACKAGE.to_string())
            .args(["--write-out", "%{http_code}", "--output"])
            .arg(file)
            .arg("--")
            .arg(address.as_str())
            .creation_flags(0x08000000)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .map_err(|_| "无法打开系统下载工具。")?;
        if !result.status.success() {
            return Err("无法从本机测试源下载更新，请检查测试源或可用磁盘空间。".into());
        }
        match result.stdout.as_slice() {
            b"200" => Ok(true),
            b"204" | b"404" => Ok(false),
            _ => Err("测试更新源返回异常响应。".into()),
        }
    }

    pub(super) fn checked_package(updates: &Updates) -> Result<Package, String> {
        let package = {
            let state = updates.inner.lock().expect("update state mutex poisoned");
            let package = state.package.as_ref().ok_or("更新安装包尚未准备好。")?;
            Package {
                path: package.path.clone(),
                sha256: package.sha256.clone(),
            }
        };
        let expected = env::current_exe()
            .ok()
            .and_then(|desktop| configured_source(&desktop).ok().flatten());
        if !expected.is_some_and(|source| source.sha256 == package.sha256)
            || !cache::verify(&package.path, &package.sha256)
        {
            let mut state = updates.inner.lock().expect("update state mutex poisoned");
            state.package = None;
            let message = "测试源配置已变化，或安装包校验失败。请重新检查更新。".to_string();
            state.status = Status {
                phase: "failed",
                message: Some(message.clone()),
            };
            return Err(message);
        }
        Ok(package)
    }

    pub(super) fn launch(package: &Package) -> Result<(), String> {
        let desktop = env::current_exe().map_err(|_| "无法定位当前安装。")?;
        let install = desktop.parent().ok_or("无法定位当前安装。")?;
        if !matches!(setup_lease_held(install), Ok(false)) {
            return Err("请先结束正在进行的安装或卸载，再更新听墨。".into());
        }
        let cache = package.path.parent().ok_or("无法定位更新缓存。")?;
        let nonce = crate::desktop_token().map_err(|_| "无法准备更新程序。")?;
        let runner = cache.join(format!("runner-{nonce}.exe"));
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&runner)
            .map_err(|_| "无法新建独立更新程序。")?;
        let copy = fs::File::open(&desktop).and_then(|mut input| io::copy(&mut input, &mut output));
        drop(output);
        if copy.is_err() {
            let _ = fs::remove_file(&runner);
            return Err("无法准备独立更新程序。".into());
        }
        crate::install_layout::register(&runner, None).map_err(|_| "无法记录更新程序归属。")?;
        match Command::new(&runner)
            .arg("--tingmo-apply-update")
            .arg(&desktop)
            .arg(&package.path)
            .arg(&package.sha256)
            .current_dir(cache)
            .stdin(Stdio::null())
            .spawn()
        {
            Ok(_) => Ok(()),
            Err(_) => {
                let _ = fs::remove_file(runner);
                Err("无法启动独立更新程序。".into())
            }
        }
    }

    pub(super) fn run(
        args: &[OsString],
        waiting: Option<&tauri::WebviewWindow>,
    ) -> Result<(), String> {
        let [desktop, file, sha256] = args else {
            return Err("更新参数有误。".into());
        };
        let desktop = Path::new(desktop);
        let install = desktop
            .parent()
            .filter(|path| path.is_absolute())
            .ok_or("安装位置无效。")?;
        let sha256 = sha256
            .to_str()
            .filter(|sha| cache::valid_digest(sha))
            .ok_or("安装包校验值无效。")?;
        let dir = cache_dir(desktop)?;
        let file = Path::new(file);
        if !desktop
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("TingMo.exe"))
            || file != dir.join(format!("{sha256}.exe")).as_path()
        {
            return Err("无法核对安装程序的位置。".into());
        }
        let lock = crate::wait_exclusive_instance_at(install, Duration::from_secs(30))
            .map_err(|err| format!("无法确认听墨和后台已退出。请退出听墨后再试。\n{err}"))?;
        let headless_wait = InstallWait::default();
        let window_wait = waiting.map(|window| window.state::<InstallWait>());
        let wait = window_wait.as_deref().unwrap_or(&headless_wait);
        cache::finish_install(
            lock,
            || {
                let _verified = cache::verified_file(file, sha256)
                    .ok()
                    .flatten()
                    .ok_or("已保留的安装包无法通过校验。请使用已校验的完整安装包修复听墨。")?;
                if !matches!(setup_lease_held(install), Ok(false)) {
                    return Ok(Some(false));
                }
                let mut directory = OsString::from("/D=");
                directory.push(install.parent().ok_or("无法确定安装总目录。")?);
                let Ok(mut child) = Command::new(file)
                    .args(["/S", "/UPDATE"])
                    .raw_arg(directory)
                    .current_dir(&dir)
                    .stdin(Stdio::null())
                    .spawn()
                else {
                    return Ok(Some(false));
                };
                wait.begin(Instant::now());
                if let Some(window) = waiting {
                    let _ = window.eval("window.beginInstallWait?.()");
                    let _ = window.show();
                }
                let status = wait.wait_for_exit(|| match child.try_wait() {
                    Ok(status) => status.map(|status| status.success()),
                    Err(_) => Some(false),
                });
                Ok(status.map(|success| install_committed(desktop, success)))
            },
            || {
                let message = "更新未完成。请检查安装目录是否可写，再点“重试”。\n安装包已保留，关闭后也可重新运行它。";
                update_message(waiting, message, 0x15) == 4
            },
            || {
                let applied = dir.join(format!("{sha256}.applied"));
                if fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&applied)
                    .is_ok()
                {
                    let _ = crate::install_layout::register(&applied, None);
                }
                Command::new(desktop)
                    .arg("--tingmo-update-succeeded")
                    .current_dir(install)
                    .spawn()
                    .map(|_| ())
                    .map_err(|_| {
                        "无法重新打开听墨。请从安装位置打开听墨，或重新运行安装包。".into()
                    })
            },
        )
    }

    pub(super) fn update_message(
        waiting: Option<&tauri::WebviewWindow>,
        text: &str,
        style: u32,
    ) -> i32 {
        if let Some(window) = waiting {
            let _ = window.hide();
            // 隐藏请求从安装线程发出，等窗口线程处理后再弹出系统提示。
            let _ = window.is_visible();
        }
        message_box("听墨更新", text, style)
    }

    pub(super) fn message_box(title: &str, text: &str, style: u32) -> i32 {
        let message: Vec<u16> = text.encode_utf16().chain([0]).collect();
        let caption: Vec<u16> = title.encode_utf16().chain([0]).collect();
        #[link(name = "user32")]
        extern "system" {
            fn MessageBoxW(
                hwnd: *mut std::ffi::c_void,
                text: *const u16,
                title: *const u16,
                style: u32,
            ) -> i32;
        }
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                message.as_ptr(),
                caption.as_ptr(),
                style,
            )
        }
    }
}

#[cfg(windows)]
pub(crate) fn run_helper(args: &[std::ffi::OsString]) {
    use tauri::{Manager, WebviewUrl};

    let run = |args: &[std::ffi::OsString], waiting: Option<&tauri::WebviewWindow>| {
        if let Err(error) = windows::run(args, waiting) {
            windows::update_message(waiting, &error, 0x10);
        }
    };
    let helper = tauri::Builder::default()
        .manage(InstallWait::default())
        .invoke_handler(tauri::generate_handler![close_update_window])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                // 等安装等待流程放锁后，由更新助手退出并关闭窗口。
                window
                    .state::<InstallWait>()
                    .cancel_if_timed_out(std::time::Instant::now());
            }
        })
        .build(crate::desktop_context())
        .and_then(|app| {
            // 更新助手运行在 Data/updates，窗口资料属于参数中的原安装。
            let desktop = args.first().map(std::path::Path::new).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "缺少原安装位置")
            })?;
            let install = desktop
                .parent()
                .ok_or_else(|| std::io::Error::other("安装位置无效"))?;
            let expected = crate::install_layout::data_for_app(install)?.join("updates");
            if !desktop
                .file_name()
                .is_some_and(|s| s.eq_ignore_ascii_case("TingMo.exe"))
                || std::env::current_exe()?.parent() != Some(expected.as_path())
            {
                return Err(std::io::Error::other("更新助手与原安装不符").into());
            }
            let window = crate::desktop_webview(
                &app,
                "updating",
                WebviewUrl::App("desktop-updating.html".into()),
                Some(install),
            )?
            .title("正在更新听墨")
            .inner_size(380.0, 180.0)
            .center()
            .resizable(false)
            .decorations(false)
            .visible(false)
            .transparent(false)
            .shadow(false)
            .on_navigation(|url| crate::local_desktop_page(url, "/desktop-updating.html"))
            .build()?;
            Ok((app, window))
        });
    let Ok((app, window)) = helper else {
        run(args, None);
        return;
    };
    let args = args.to_vec();
    let handle = app.handle().clone();
    std::thread::spawn(move || {
        run(&args, Some(&window));
        handle.exit(0);
    });
    app.run(|_, _| {});
}

#[cfg(windows)]
pub(crate) fn show_setup_message(message: &str) {
    windows::message_box("听墨安装", message, 0x10);
}

#[cfg(windows)]
pub(crate) fn show_startup_message(message: &str) {
    windows::message_box("听墨启动", message, 0x10);
}

#[cfg(test)]
mod tests {
    use super::cache;
    use std::{cell::Cell, fs, path::PathBuf};

    const SAMPLE: &[u8] = b"MZfake TingMo 3.10.0 installer";

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            let dir = std::env::temp_dir()
                .join(format!("tingmo-update-{}", crate::desktop_token().unwrap()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn source() -> cache::Source {
        cache::Source::parse(
            "http://127.0.0.1:19881/same-version-setup.exe",
            &cache::digest(SAMPLE),
        )
        .unwrap()
    }

    #[test]
    fn file_appearing_during_download_is_not_replaced() {
        let temp = Fixture::new();
        let dir = temp.0.join("Data/updates");
        fs::create_dir_all(&dir).unwrap();
        let source = source();
        let occupied = dir.join(format!("{}.exe", source.sha256));
        let partial = dir.join("new.partial");
        let result = cache::prepare(&source, &dir, &partial, |_, p| {
            fs::write(p, SAMPLE).unwrap();
            fs::write(&occupied, b"foreign file").unwrap();
            Ok(true)
        });
        assert_eq!(fs::read(&occupied).unwrap(), b"foreign file");
        assert!(!partial.exists());
        assert!(result.is_err());
    }

    #[test]
    fn update_cache_never_replaces_a_personal_file() {
        let temp = Fixture::new();
        let cache = temp.0.join("Data/updates");
        fs::create_dir_all(&cache).unwrap();
        let source = source();
        let occupied = cache.join(format!("{}.exe", source.sha256));
        fs::write(&occupied, b"private").unwrap();
        let result = cache::prepare(&source, &cache, &cache.join("partial"), |_, p| {
            fs::write(p, SAMPLE).unwrap();
            Ok(true)
        });
        assert_eq!(fs::read(&occupied).unwrap(), b"private");
        assert!(result.is_err());
    }

    #[test]
    fn windows_update_window_has_an_opaque_edge_without_a_native_shadow() {
        let helper = include_str!("update.rs")
            .split("pub(crate) fn run_helper(")
            .nth(1)
            .unwrap()
            .split("#[cfg(windows)]")
            .next()
            .unwrap();
        assert!(
            helper.contains(".shadow(false)"),
            "无边框窗口仍有 Windows 系统阴影边线"
        );
        assert!(
            helper.contains(".transparent(false)"),
            "更新窗口仍有透明外缘"
        );
    }

    #[test]
    fn windows_update_window_closes_after_releasing_the_instance_lock() {
        let updater = include_str!("update.rs");
        let helper = updater
            .split("pub(crate) fn run_helper(")
            .nth(1)
            .unwrap()
            .split("#[cfg(windows)]")
            .next()
            .unwrap();
        let close_event = helper.split("WindowEvent::CloseRequested").nth(1).unwrap();
        assert!(
            !close_event.contains("window.hide()"),
            "超时关闭只隐藏窗口，更新助手仍在等待并占用单实例锁"
        );
        assert!(
            close_event.contains("cancel_if_timed_out("),
            "关闭事件没有通知安装等待流程退出"
        );
        let install = updater
            .split("    pub(super) fn run(")
            .nth(1)
            .unwrap()
            .split("    pub(super) fn update_message(")
            .next()
            .unwrap();
        assert!(install.contains("child.try_wait()"), "安装等待必须可被取消");
        assert!(
            helper.contains("handle.exit(0)"),
            "安装等待结束后必须关闭等候窗"
        );
        let elapsed = std::time::Duration::from_millis;
        assert!(!super::update_window_may_close(None));
        assert!(!super::update_window_may_close(Some(elapsed(179_999))));
        assert!(super::update_window_may_close(Some(elapsed(180_000))));
        assert!(!super::update_window_may_close(Some(elapsed(0))));
    }

    #[cfg(windows)]
    fn try_test_lease(dir: &std::path::Path) -> Option<std::os::windows::io::OwnedHandle> {
        crate::windows_instance::try_claim(&crate::instance_key(dir).unwrap()).unwrap()
    }

    #[cfg(not(windows))]
    fn try_test_lease(dir: &std::path::Path) -> Option<fs::File> {
        let file = crate::open_instance_lock(dir).unwrap();
        match file.try_lock() {
            Ok(()) => Some(file),
            Err(fs::TryLockError::WouldBlock) => None,
            Err(err) => panic!("{err}"),
        }
    }

    #[test]
    fn timed_out_close_releases_instance_lock_while_installer_is_running() {
        use std::time::{Duration, Instant};

        let temp = Fixture::new();
        let lock = try_test_lease(&temp.0).unwrap();
        fs::write(temp.0.join(".tingmo-install-pending"), b"").unwrap();

        let wait = super::InstallWait::default();
        let started = Instant::now();
        let polls = Cell::new(0);
        wait.begin(started);
        cache::finish_install(
            lock,
            || {
                Ok(wait.wait_for_exit(|| {
                    assert!(try_test_lease(&temp.0).is_none());
                    let elapsed = match polls.replace(polls.get() + 1) {
                        0 => Duration::from_millis(179_999),
                        1 => Duration::from_secs(180),
                        _ => panic!("超时关窗后仍在等待安装器"),
                    };
                    wait.cancel_if_timed_out(started + elapsed);
                    None
                }))
            },
            || panic!("用户已退出等待，不应弹出重试"),
            || panic!("安装器还在运行，不应登记成功或自动重开"),
        )
        .unwrap();

        assert_eq!(polls.get(), 2);
        try_test_lease(&temp.0).expect("更新助手退出等待后仍占用桌面实例锁");
        assert!(wait.0.lock().unwrap().is_none());
        assert!(super::install_pending(&temp.0).unwrap());
    }

    #[cfg(windows)]
    #[test]
    fn setup_lease_blocks_opening_until_the_handle_closes() {
        use std::os::windows::fs::OpenOptionsExt;
        let temp = Fixture::new();
        assert!(!super::setup_lease_held(&temp.0).unwrap());
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(temp.0.join(".tingmo-setup.lock"))
            .unwrap();
        assert!(super::setup_lease_held(&temp.0).unwrap());
        drop(lock);
        assert!(!super::setup_lease_held(&temp.0).unwrap());
        let _also_checking = fs::OpenOptions::new()
            .read(true)
            .share_mode(0x7)
            .open(temp.0.join(".tingmo-setup.lock"))
            .unwrap();
        assert!(
            !super::setup_lease_held(&temp.0).unwrap(),
            "同时双击误报安装器占用"
        );
    }

    #[test]
    fn verifies_download_then_reuses_it_and_recovers_from_a_bad_cache() {
        let temp = Fixture::new();
        let source = source();
        let partial = temp.0.join("download.partial");
        let fetches = Cell::new(0);
        let download = |_: &url::Url, file: &std::path::Path| {
            fetches.set(fetches.get() + 1);
            fs::write(file, SAMPLE).unwrap();
            Ok(true)
        };
        let first = cache::prepare(&source, &temp.0, &partial, download)
            .unwrap()
            .unwrap();
        let reused = cache::prepare(&source, &temp.0, &partial, download)
            .unwrap()
            .unwrap();
        assert_eq!(first.path, reused.path);
        assert_eq!(fetches.get(), 1);
        fs::write(&first.path, b"MZcorrupted").unwrap();
        assert!(cache::prepare(&source, &temp.0, &partial, download).is_err());
        assert_eq!(fs::read(&first.path).unwrap(), b"MZcorrupted");
        fs::rename(&first.path, temp.0.join("changed-user-file.exe")).unwrap();
        let recovered = cache::prepare(&source, &temp.0, &partial, download)
            .unwrap()
            .unwrap();
        assert_eq!(fetches.get(), 2);
        assert!(cache::verify(&recovered.path, &source.sha256));
        assert!(!partial.exists());
    }

    #[test]
    fn no_package_or_bad_download_never_becomes_ready() {
        let temp = Fixture::new();
        let source = source();
        let partial = temp.0.join("download.partial");
        assert!(cache::prepare(&source, &temp.0, &partial, |_, _| Ok(false))
            .unwrap()
            .is_none());
        assert!(cache::prepare(&source, &temp.0, &partial, |_, file| {
            fs::write(file, b"MZinvalid package").unwrap();
            Ok(true)
        })
        .is_err());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 0);
    }

    #[test]
    fn test_source_requires_loopback_and_a_pinned_checksum() {
        for bad in [
            "file:///private/tmp/tingmo.exe",
            "https://example.invalid/asset",
            "http://127.0.0.1@example.invalid/setup.exe",
            "http://user:pass@127.0.0.1/setup.exe",
            "http://127.0.0.1/setup.exe#fragment",
        ] {
            assert!(cache::Source::parse(bad, &cache::digest(SAMPLE)).is_err());
        }
        assert!(cache::Source::parse("http://127.0.0.1:19881/setup.exe", "invalid").is_err());
        assert_eq!(source().url.port(), Some(19881));
    }

    #[test]
    #[cfg(unix)]
    fn partial_setup_keeps_user_data_and_reopens_only_after_successful_retry() {
        for retry_enabled in [false, true] {
            let temp = Fixture::new();
            let install = temp.0.join("模拟 安装");
            fs::create_dir(&install).unwrap();
            let desktop = install.join("TingMo.exe");
            let backend = install.join("tingmo-backend.exe");
            let pending = install.join(".tingmo-install-pending");
            fs::write(&desktop, b"old program").unwrap();
            fs::write(&backend, b"old backend").unwrap();
            let user_data = [
                ("模拟 安装/config.json", "old installed settings"),
                ("TingMo-data/models/weights", "old model"),
                ("TingMo-data/jobs/stage.json", "saved progress"),
                ("TingMo-data/成品/字幕.srt", "old output"),
                ("home/.tingmo/config.json", "old settings"),
                ("appdata/TingMo/license.json", "fake local license"),
            ];
            for (name, bytes) in user_data {
                let path = temp.0.join(name);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, bytes).unwrap();
            }
            let fake_setup = temp.0.join("fake-setup.sh");
            let setup = r#"
if test -e "$2"; then
  printf 'new backend' > "$3" || exit 1
  rm "$2" || exit 1
  exit 0
fi
: > "$2" || exit 1
printf 'new program' > "$1" || exit 1
exit "$4"
"#;
            fs::write(&fake_setup, setup).unwrap();
            let attempts = Cell::new(0);
            let reopened = Cell::new(false);
            let lock = crate::open_instance_lock(&temp.0).unwrap();
            lock.try_lock().unwrap();
            cache::finish_install(
                lock,
                || {
                    attempts.set(attempts.get() + 1);
                    let status = std::process::Command::new("/bin/sh")
                        .arg(&fake_setup)
                        .arg(&desktop)
                        .arg(&pending)
                        .arg(&backend)
                        // An installer that mistakenly returns zero before commit also must not reopen.
                        .arg(if retry_enabled { "1" } else { "0" })
                        .current_dir(&install)
                        .status()
                        .map_err(|error| error.to_string())?;
                    Ok(Some(super::install_committed(&desktop, status.success())))
                },
                || {
                    assert_eq!(fs::read(&desktop).unwrap(), b"new program");
                    assert_eq!(fs::read(&backend).unwrap(), b"old backend");
                    assert!(pending.is_file());
                    assert!(fake_setup.is_file());
                    retry_enabled && attempts.get() == 1
                },
                || {
                    assert!(super::install_committed(&desktop, true));
                    assert_eq!(fs::read(&backend).unwrap(), b"new backend");
                    reopened.set(true);
                    Ok(())
                },
            )
            .unwrap();
            for (name, bytes) in user_data {
                assert_eq!(fs::read_to_string(temp.0.join(name)).unwrap(), bytes);
            }
            assert_eq!(attempts.get(), if retry_enabled { 2 } else { 1 });
            assert_eq!(reopened.get(), retry_enabled);
            assert_eq!(pending.exists(), !retry_enabled);
        }
    }
}
