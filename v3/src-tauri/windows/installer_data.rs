//! Windows 安装计时日志和 WebView2 资料。浏览器资料在独占的安装目录内迁移和清理。
use super::{
    check_direct, data_folders, data_for_app, read_json, receipt, unsafe_path, write_json,
    DataFolders, Folder, Receipt, DATA, WEBVIEW_DIR,
};
use std::{
    ffi::OsStr,
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
};

const PROFILE: &str = "EBWebView";

pub(super) fn run_setup_step(
    operation: Option<&str>,
    app: &Path,
    rest: &[std::ffi::OsString],
    exe: &Path,
) -> io::Result<()> {
    match (operation, rest) {
        (Some("webview-setup"), [registered, local]) => {
            setup(app, registered == "1", Path::new(local))
        }
        (Some("webview-migrate"), []) => after_install(app),
        (Some("webview-cleanup"), []) => uninstall_report(app, exe),
        (Some("install-log"), [session]) => save_install_log(app, exe, session),
        _ => Err(unsafe_path()),
    }
}

fn legacy_in(local: &Path) -> PathBuf {
    local.join("com.tingmo.app").join(PROFILE)
}

fn legacy_profile() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|p| legacy_in(Path::new(&p)))
}

fn verified_folder(data: &Path, folders: &DataFolders, relative: &Path) -> io::Result<PathBuf> {
    let path = data.join(relative);
    let proof = folders.children.get(relative).ok_or_else(unsafe_path)?;
    if !proof.created {
        return Err(unsafe_path());
    }
    proof.verify(&path)?;
    Ok(path)
}

fn append_log(data: &Path, name: &str, bytes: &[u8]) -> io::Result<()> {
    let logs = verified_folder(data, &data_folders(data)?, Path::new("logs"))?;
    let log = crate::StartupLog {
        path: logs.join(name),
        lock: Default::default(),
    };
    log.write(bytes)
}

// NSIS 只负责在各个真实步骤取时间，资料归属和追加写入沿用后台启动日志的规则。
fn save_install_log(app: &Path, exe: &Path, session: &OsStr) -> io::Result<()> {
    let session = session.to_str().ok_or_else(unsafe_path)?;
    let (started, pid) = session.rsplit_once('-').ok_or_else(unsafe_path)?;
    let pattern = started
        .bytes()
        .map(|c| if c.is_ascii_digit() { b'0' } else { c });
    if !pattern.eq(*b"0000-00-00_000000") || !numbered(pid) || pid.parse::<u32>().is_err() {
        return Err(unsafe_path());
    }
    let source = exe.with_file_name("tingmo-install-timing.log");
    check_direct(&source)?;
    if fs::metadata(&source)?.len() > 64 * 1024 {
        return Err(unsafe_path());
    }
    append_log(
        &data_for_app(app)?,
        &format!("installer-{session}.log"),
        &fs::read(source)?,
    )
}

fn log_migration(data: &Path, path: &Path, message: impl std::fmt::Display) {
    let line = format!("窗口资料 {} — {message}\n", path.display());
    let written = append_log(data, "webview2-migration.log", line.as_bytes()).or_else(|_| {
        let name = format!("webview2-migration-{}.log", crate::desktop_token()?);
        append_log(data, &name, line.as_bytes())
    });
    if let Err(error) = written {
        eprintln!("{line}无法保存窗口资料日志：{error}");
    }
}

// 旧目录没有本版的目录凭据。只在旧安装登记已核对、由安装器独占升级时绑定它。
// 新装遇到同名位置不认领。后续使用还要核对原目录身份、浏览器格式和实际占用。
fn setup(app: &Path, registered: bool, local: &Path) -> io::Result<()> {
    // 此处的当前账户目录来自 NSIS 的 Windows Shell 路径。
    bind_folder(&data_for_app(app)?, registered, Some(&legacy_in(local)))
}

fn after_install(app: &Path) -> io::Result<()> {
    let data = data_for_app(app)?;
    let old = legacy_profile();
    // 只有程序部署及版本登记成功才迁移。旧更新助手还在显示进度时，由第一个新窗口重试。
    if let Err(error) = prepare_profile(&data, old.as_deref(), false, &wait_until_idle) {
        log_migration(&data, old.as_deref().unwrap_or(&data), error);
    }
    Ok(())
}

fn bind_folder(data: &Path, registered: bool, old: Option<&Path>) -> io::Result<()> {
    let mut folders = data_folders(data)?;
    let relative = Path::new(WEBVIEW_DIR);
    if !folders.children.contains_key(relative) {
        let path = data.join(relative);
        check_direct(&path)?;
        fs::create_dir(&path)?; // 已经存在的同名目录不能补认归属。
        folders
            .children
            .insert(relative.into(), Folder::new(&path, true)?);
        if registered {
            if let Some(old) = old {
                match fs::symlink_metadata(old) {
                    Ok(_) => match verify_profile(old).and_then(|_| Folder::new(old, true)) {
                        Ok(proof) => folders.legacy_webview = Some(proof),
                        Err(e) => {
                            log_migration(data, old, format!("无法确认旧资料归属，保留原位。{e}"))
                        }
                    },
                    Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                    Err(e) => log_migration(data, old, e),
                }
            }
        }
        if let Err(error) = write_json(&data.join(DATA), &folders) {
            if folders.children[relative].verify(&path).is_ok() {
                let _ = fs::remove_dir(path);
            }
            return Err(error);
        }
    }
    verified_folder(data, &folders, relative)?;
    if folders.legacy_webview.is_none() {
        if let Some(path) = old.filter(|p| fs::symlink_metadata(p).is_ok()) {
            log_migration(data, path, "没有与本次安装匹配的旧目录凭据，保留原位。");
        }
    }
    Ok(())
}

pub(crate) fn window_directory(app: &Path) -> io::Result<PathBuf> {
    let data = data_for_app(app)?;
    prepare_profile(&data, legacy_profile().as_deref(), true, &wait_until_idle)
}

// 只在首次建立浏览器档案时串行登记。Windows 允许读和原子替换原有资料清单，
// 同时只准一个登记者持有写句柄。正常开窗直接验证已有目录，不进这里。
fn registration_guard(data: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1 | 4).custom_flags(0x00200000);
    }
    let path = data.join(DATA);
    check_direct(&path)?;
    #[cfg(windows)]
    let file = {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
        loop {
            match options.open(&path) {
                Err(e) if e.raw_os_error() == Some(32) && std::time::Instant::now() < until => {
                    std::thread::sleep(std::time::Duration::from_millis(80))
                }
                result => break result?,
            }
        }
    };
    #[cfg(unix)]
    let file = {
        let file = options.open(path)?;
        file.lock()?;
        file
    };
    Ok(file)
}

fn prepare_profile(
    data: &Path,
    old: Option<&Path>,
    opening: bool,
    idle: &impl Fn(&Path) -> io::Result<()>,
) -> io::Result<PathBuf> {
    let relative = Path::new(WEBVIEW_DIR).join(PROFILE);
    let profile = data.join(&relative);
    let folders = data_folders(data)?;
    let root = verified_folder(data, &folders, Path::new(WEBVIEW_DIR))?;
    if folders.children.contains_key(&relative) && present(&profile)? {
        verified_folder(data, &folders, &relative)?;
        return Ok(root);
    }
    let _registration = registration_guard(data)?;
    let mut folders = data_folders(data)?;
    verified_folder(data, &folders, Path::new(WEBVIEW_DIR))?;
    if let Some(proof) = folders.children.get(&relative) {
        if !present(&profile)? {
            // 断电可能发生在登记身份和正式改名之间。只接回已登记的那一份。
            for entry in fs::read_dir(&root)? {
                let entry = entry?;
                if entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".tingmo-webview-")
                    && Folder::new(&entry.path(), true).is_ok_and(|saved| saved.id == proof.id)
                    && proof.created
                    && proof.path == profile
                {
                    if let Err(error) = fs::rename(entry.path(), &profile) {
                        proof.verify(&profile).map_err(|_| error)?;
                    }
                    break;
                }
            }
        }
        verified_folder(data, &folders, &relative)?;
        return Ok(root);
    }
    check_direct(&profile)?;
    if present(&profile)? {
        return Err(io::Error::other(format!(
            "窗口目录已有未登记的同名资料：{}",
            profile.display()
        )));
    }
    let mut stage = root.join(format!(".tingmo-webview-{}", crate::desktop_token()?));
    let mut copied = None;
    if let (Some(proof), Some(old)) = (&folders.legacy_webview, old) {
        match proof
            .verify(old)
            .and_then(|_| copy_profile(old, &stage, idle))
        {
            Ok(snapshot) => copied = Some((old, snapshot)),
            Err(e) => {
                if !opening {
                    return Err(e);
                }
                log_migration(data, old, format!("未能迁移，保留原资料。{e}"));
                if present(&stage)? {
                    log_migration(data, &stage, "未完成的暂存资料无法全部清理，保留原位。");
                    stage = root.join(format!(".tingmo-webview-{}", crate::desktop_token()?));
                }
            }
        }
    }
    if copied.is_none() {
        fs::create_dir(&stage)?;
    }
    let mut proof = Folder::new(&stage, true)?;
    proof.path = profile.clone();
    folders.children.insert(relative.clone(), proof);
    if let Err(error) = write_json(&data.join(DATA), &folders) {
        if let Some((_, snapshot)) = &copied {
            snapshot.discard_copy(&stage);
        } else {
            let _ = fs::remove_dir(&stage);
        }
        return Err(error);
    }
    let proof = &folders.children[&relative];
    if let Err(error) = fs::rename(&stage, &profile) {
        proof.verify(&profile).map_err(|_| error)?;
    }
    proof.verify(&profile)?;
    // 新资料完整发布、归属已落盘，才允许清理旧副本。
    if let Some((old, snapshot)) = copied {
        match idle(old).and_then(|_| snapshot.remove(old)) {
            Ok(()) => {
                if let Some(parent) = old.parent() {
                    let _ = fs::remove_dir(parent);
                }
                log_migration(data, old, format!("已迁入 {}", profile.display()));
            }
            Err(e) => log_migration(
                data,
                old,
                format!("已迁入 {}，旧位置有保留项。{e}", profile.display()),
            ),
        }
    }
    Ok(root)
}

fn verify_profile(path: &Path) -> io::Result<()> {
    let state: serde_json::Value = read_json(&path.join("Local State"))?;
    let prefs: serde_json::Value = read_json(&path.join("Default/Preferences"))?;
    if !state.is_object()
        || !(state["profile"].is_object() || state["os_crypt"].is_object())
        || state["profile"]["last_used"]
            .as_str()
            .is_some_and(|name| name != "Default")
        || !prefs.is_object()
    {
        return Err(io::Error::other("无法辨认 WebView2 的配置记录"));
    }
    Ok(())
}

#[cfg(windows)]
fn wait_until_idle(profile: &Path) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    // 只检查属于此资料目录的进程。参数和路径通过环境传递，不停止任何浏览器。
    let script = r#"
$ErrorActionPreference='Stop'
$p=$env:TINGMO_WEBVIEW_PROFILE
$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
if ((Get-Acl -LiteralPath $p).GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $sid) {exit 2}
$folder=[Regex]::Escape($p)
$parent=[Regex]::Escape([IO.Path]::GetDirectoryName($p))
$pattern='(?i)(?:^|\s)"?--user-data-dir(?:=|\s+)"?(?:'+$folder+'|'+$parent+')(?:\\)?"?(?=\s|$)'
$until=[DateTime]::UtcNow.AddSeconds(3)
do {
    $busy=$false
    foreach ($proc in @(Get-CimInstance Win32_Process -Filter "Name='msedgewebview2.exe'" -OperationTimeoutSec 3)) {
        if (!$proc.CommandLine) {
            $owner=Invoke-CimMethod -InputObject $proc -MethodName GetOwnerSid -OperationTimeoutSec 3
            if ($owner.ReturnValue -eq 0 -and $owner.Sid -ne $sid) {continue}
            $busy=$true; break
        }
        if ($proc.CommandLine -match $pattern) {$busy=$true; break}
    }
    if (!$busy) {exit 0}
    Start-Sleep -Milliseconds 200
} while ([DateTime]::UtcNow -lt $until)
exit 3
"#;
    let mut probe = std::process::Command::new(
        crate::windows_system32().join(r"WindowsPowerShell\v1.0\powershell.exe"),
    )
    .args([
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        script,
    ])
    .env("TINGMO_WEBVIEW_PROFILE", profile)
    .creation_flags(0x08000000)
    .spawn()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
    let status = loop {
        if let Some(status) = probe.try_wait()? {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = probe.kill(); // 仅结束本次查询子进程。
            let _ = probe.wait();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "核查浏览器占用超时",
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(80));
    };
    match status.code() {
        Some(0) => Ok(()),
        Some(2) => Err(io::Error::other("目录所有者与当前账户不符")),
        Some(3) => Err(io::Error::other(
            "窗口仍占用此资料，或无法核实浏览器进程的资料位置",
        )),
        _ => Err(io::Error::other("Windows 未能核实目录所有者或浏览器进程")),
    }
}

#[cfg(not(windows))]
fn wait_until_idle(_: &Path) -> io::Result<()> {
    Ok(())
}

fn exclusive_read(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0).custom_flags(0x00200000); // OPEN_REPARSE_POINT
    }
    options.open(path)
}

fn numbered(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit())
}

fn leveldb_file(name: &str) -> bool {
    matches!(name, "CURRENT" | "LOCK" | "LOG" | "LOG.old")
        || name.strip_prefix("MANIFEST-").is_some_and(numbered)
        || name.strip_prefix("OPTIONS-").is_some_and(numbered)
        || name
            .split_once('.')
            .is_some_and(|(n, ext)| numbered(n) && matches!(ext, "log" | "ldb" | "sst" | "dbtmp"))
}

// Chromium 有固定的数据库、缓存文件名。用户放入同一目录的文稿、视频和陌生子目录不在清单里。
fn known_entry(relative: &Path, directory: bool) -> bool {
    let Some(name) = relative.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    let parent = relative
        .parent()
        .unwrap_or(Path::new(""))
        .to_string_lossy()
        .replace('\\', "/");
    let joined = if parent.is_empty() {
        name.to_owned()
    } else {
        format!("{parent}/{name}")
    };
    const DBS: &[&str] = &[
        "Default/Local Storage/leveldb",
        "Default/Session Storage",
        "Default/shared_proto_db",
        "Default/shared_proto_db/metadata",
        "Default/Site Characteristics Database",
        "Default/PersistentOriginTrials",
        "Default/ClientCertificates",
        "Default/Extension State",
        "Default/Extension Rules",
        "Default/Extension Scripts",
        "Default/Sync Data/LevelDB",
    ];
    const CACHES: &[&str] = &[
        "Default/Cache/Cache_Data",
        "Default/Code Cache/js",
        "Default/Code Cache/wasm",
        "Default/GPUCache",
        "Default/DawnGraphiteCache",
        "Default/DawnWebGPUCache",
        "Default/Shared Dictionary/cache",
        "GrShaderCache",
        "GraphiteDawnCache",
        "ShaderCache",
    ];
    if directory {
        return DBS
            .iter()
            .chain(CACHES)
            .any(|path| Path::new(path).starts_with(&joined))
            || matches!(
                joined.as_str(),
                "Default/Network"
                    | "Default/Sessions"
                    | "Default/WebStorage"
                    | "Default/Cache/No_Vary_Search"
            )
            || (CACHES.contains(&parent.as_str()) && name == "index-dir");
    }
    if parent.is_empty() {
        return matches!(
            name,
            "Local State" | "Last Version" | "Last Browser" | "First Run" | "Variations"
        );
    }
    if DBS.contains(&parent.as_str()) {
        return leveldb_file(name);
    }
    if CACHES.contains(&parent.as_str()) {
        return matches!(name, "index" | "data_0" | "data_1" | "data_2" | "data_3")
            || name
                .strip_prefix("f_")
                .is_some_and(|n| n.len() == 6 && n.bytes().all(|b| b.is_ascii_hexdigit()))
            || name.split_once('_').is_some_and(|(h, n)| {
                h.len() == 16
                    && h.bytes().all(|b| b.is_ascii_hexdigit())
                    && matches!(n, "0" | "1" | "s")
            });
    }
    if parent
        .strip_suffix("/index-dir")
        .is_some_and(|p| CACHES.contains(&p))
    {
        return name == "the-real-index";
    }
    let db = name
        .strip_suffix("-journal")
        .or_else(|| name.strip_suffix("-wal"))
        .or_else(|| name.strip_suffix("-shm"))
        .unwrap_or(name);
    match parent.as_str() {
        "Default" => {
            matches!(
                name,
                "Preferences" | "Secure Preferences" | "Bookmarks" | "Bookmarks.bak"
            ) || matches!(
                db,
                "History"
                    | "Web Data"
                    | "Login Data"
                    | "Favicons"
                    | "Top Sites"
                    | "Cookies"
                    | "Account Web Data"
                    | "Login Data For Account"
                    | "Reporting and NEL"
                    | "Trust Tokens"
                    | "Network Persistent State"
                    | "Affiliation Database"
                    | "ServerCertificate"
                    | "declarative_performance_observer.db"
            )
        }
        "Default/Shared Dictionary" => db == "db",
        "Default/WebStorage" => db == "QuotaManager",
        "Default/Cache/No_Vary_Search" => matches!(name, "journal.baj" | "snapshot.baf"),
        "Default/Sessions" => name
            .strip_prefix("Session_")
            .or_else(|| name.strip_prefix("Tabs_"))
            .is_some_and(numbered),
        "Default/Network" => matches!(
            db,
            "Cookies"
                | "Network Persistent State"
                | "TransportSecurity"
                | "Reporting and NEL"
                | "Trust Tokens"
        ),
        _ => false,
    }
}

struct Snapshot {
    files: Vec<(PathBuf, Receipt)>,
    dirs: Vec<Folder>,
    unknown: Vec<PathBuf>,
}

impl Snapshot {
    fn read(root: &Path, migrating: bool) -> io::Result<Self> {
        let mut result = Self {
            files: vec![],
            dirs: vec![],
            unknown: vec![],
        };
        result.visit(root, root, migrating)?;
        Ok(result)
    }

    fn visit(&mut self, root: &Path, dir: &Path, migrating: bool) -> io::Result<()> {
        self.dirs.push(Folder::new(dir, true)?);
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let relative = path.strip_prefix(root).map_err(io::Error::other)?;
            let meta = fs::symlink_metadata(&path)?;
            if crate::update::cache::is_redirect(&meta) || !known_entry(relative, meta.is_dir()) {
                self.unknown.push(path);
            } else if meta.is_dir() {
                self.visit(root, &path, migrating)?;
            } else {
                if !meta.is_file() {
                    return Err(unsafe_path());
                }
                // 先检查全部普通文件可独占读取，再动其中任何一份。
                drop(
                    exclusive_read(&path)
                        .map_err(|e| io::Error::other(format!("{}：{e}", path.display())))?,
                );
                // 跨目录迁移需要核对复制内容。自定义卸载只记录文件身份。
                self.files
                    .push((relative.into(), receipt(&path, (!migrating).then_some(""))?));
            }
        }
        Ok(())
    }

    fn verify_entries(&self) -> io::Result<()> {
        let expected: std::collections::BTreeSet<_> = self
            .dirs
            .iter()
            .skip(1)
            .map(|d| &d.path)
            .chain(self.files.iter().map(|(_, proof)| &proof.path))
            .chain(&self.unknown)
            .collect();
        for dir in &self.dirs {
            dir.verify(&dir.path)?;
            for entry in fs::read_dir(&dir.path)? {
                let path = entry?.path();
                if !expected.contains(&path) {
                    return Err(io::Error::other(format!(
                        "窗口资料出现新文件，保留原档：{}",
                        path.display()
                    )));
                }
            }
        }
        Ok(())
    }

    fn discard_copy(&self, stage: &Path) {
        // 只撤销本轮暂存文件；保留出现的新文件、旧目录和原资料。
        for (rel, expected) in &self.files {
            let path = stage.join(rel);
            if receipt(&path, None).is_ok_and(|r| r.sha256 == expected.sha256) {
                let _ = fs::remove_file(path);
            }
        }
        let root = &self.dirs[0].path;
        for dir in self.dirs.iter().rev() {
            if let Ok(rel) = dir.path.strip_prefix(root) {
                let _ = fs::remove_dir(stage.join(rel));
            }
        }
    }

    fn remove(&self, root: &Path) -> io::Result<()> {
        self.verify_entries()?;
        for (rel, saved) in &self.files {
            let path = root.join(rel);
            if receipt(&path, saved.sha256.is_empty().then_some(""))? != *saved {
                return Err(io::Error::other(format!("文件已变化：{}", path.display())));
            }
        }
        for (rel, saved) in &self.files {
            let path = root.join(rel);
            if receipt(&path, Some(&saved.sha256))? != *saved {
                return Err(unsafe_path());
            }
            fs::remove_file(path)?;
        }
        for dir in self.dirs.iter().rev() {
            dir.verify(&dir.path)?;
            if fs::read_dir(&dir.path)?.next().is_none() {
                fs::remove_dir(&dir.path)?;
            }
        }
        if let Some(first) = self.unknown.first() {
            return Err(io::Error::other(format!(
                "{} 项归属未核实，保留原位，例如 {}",
                self.unknown.len(),
                first.display()
            )));
        }
        if root.try_exists()? {
            return Err(io::Error::other("目录仍有新文件，已保留"));
        }
        Ok(())
    }
}

fn copy_profile(
    old: &Path,
    stage: &Path,
    idle: &impl Fn(&Path) -> io::Result<()>,
) -> io::Result<Snapshot> {
    idle(old)?;
    verify_profile(old)?;
    let snapshot = Snapshot::read(old, true)?;
    // 未识别的数据库片段可能属于另一个版本的窗口。保留整份数据库供恢复。
    if let Some(path) = snapshot.unknown.iter().find(|p| {
        p.starts_with(old.join("Default/Local Storage"))
            || p.starts_with(old.join("Default/Session Storage"))
    }) {
        return Err(io::Error::other(format!(
            "无法核实窗口设置和任务索引：{}",
            path.display()
        )));
    }
    fs::create_dir(stage)?;
    let result = (|| {
        for dir in snapshot.dirs.iter().skip(1) {
            fs::create_dir(stage.join(dir.path.strip_prefix(old).map_err(io::Error::other)?))?;
        }
        for (rel, before) in &snapshot.files {
            let path = old.join(rel);
            let target = stage.join(rel);
            let mut output = File::create_new(&target)?;
            io::copy(&mut exclusive_read(&path)?, &mut output)?;
            output.sync_all()?;
            drop(output);
            if receipt(&target, None)?.sha256 != before.sha256
                || receipt(&path, Some(&before.sha256))? != *before
            {
                return Err(io::Error::other(format!(
                    "窗口资料复制核对失败：{}",
                    path.display()
                )));
            }
        }
        snapshot.verify_entries()
    })();
    if let Err(error) = result {
        snapshot.discard_copy(stage);
        return Err(error);
    }
    Ok(snapshot)
}

pub(crate) fn managed_directory(data: &Path) -> io::Result<PathBuf> {
    verified_folder(data, &data_folders(data)?, Path::new(WEBVIEW_DIR))
}

fn present(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn clean_profile(
    path: &Path,
    proof: Option<&Folder>,
    idle: &impl Fn(&Path) -> io::Result<()>,
) -> io::Result<()> {
    if !present(path)? {
        return Ok(());
    }
    proof
        .ok_or_else(|| io::Error::other("缺少本次安装的目录归属记录"))?
        .verify(path)?;
    idle(path)?;
    if fs::read_dir(path)?.next().is_none() {
        return fs::remove_dir(path);
    }
    verify_profile(path)?;
    let snapshot = Snapshot::read(path, false)?;
    idle(path)?;
    snapshot.remove(path)
}

fn cleanup_profiles(
    data: &Path,
    old: Option<&Path>,
    idle: &impl Fn(&Path) -> io::Result<()>,
) -> io::Result<Vec<String>> {
    let mut folders = data_folders(data)?;
    let relative = Path::new(WEBVIEW_DIR);
    let engine = relative.join(PROFILE);
    let root = data.join(relative);
    let mut notices = vec![];
    let mut changed = false;
    let cleanup = (|| -> io::Result<()> {
        if present(&root)? {
            verified_folder(data, &folders, relative)?;
            clean_profile(&data.join(&engine), folders.children.get(&engine), idle)?;
            if let Some(entry) = fs::read_dir(&root)?.next() {
                return Err(io::Error::other(format!(
                    "归属未核实，保留 {}",
                    entry?.path().display()
                )));
            }
            fs::remove_dir(&root)?;
        }
        Ok(())
    })();
    if let Err(e) = cleanup {
        notices.push(format!("{} — {e}", root.display()));
    }
    // 删除成功的子项同步撤下目录凭据。若保留了其他资料，重装时仍可新建窗口目录。
    if !present(&root)?
        || (verified_folder(data, &folders, relative).is_ok() && !present(&data.join(&engine))?)
    {
        changed |= folders.children.remove(&engine).is_some();
    }
    if !present(&root)? {
        changed |= folders.children.remove(relative).is_some();
    }

    if let Some(path) = old {
        let existed = present(path)?;
        match clean_profile(path, folders.legacy_webview.as_ref(), idle) {
            Ok(()) => {
                changed |= folders.legacy_webview.take().is_some();
                if existed {
                    if let Some(parent) = path.parent() {
                        let _ = fs::remove_dir(parent);
                    }
                }
            }
            Err(e) => notices.push(format!("{} — {e}", path.display())),
        }
    }
    if changed {
        write_json(&data.join(DATA), &folders)?;
    }
    Ok(notices)
}

fn uninstall_report(app: &Path, exe: &Path) -> io::Result<()> {
    // 维护面板已退出。只检查本份浏览器资料的占用，不再启动 PowerShell 查询全机进程。
    let notices = cleanup_profiles(
        &data_for_app(app)?,
        legacy_profile().as_deref(),
        &|profile| {
            let lock = profile.join("Default/Local Storage/leveldb/LOCK");
            if present(&lock)? {
                check_direct(&lock)?;
                drop(exclusive_read(&lock)?);
            }
            Ok(())
        },
    )?;
    if !notices.is_empty() {
        let mut output = File::create_new(exe.with_file_name("tingmo-webview-kept.txt"))?;
        for line in notices {
            for unit in (line + "\r\n").encode_utf16() {
                output.write_all(&unit.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{owned_or_new, prepare};
    use super::*;

    struct Install {
        base: PathBuf,
        app: PathBuf,
        data: PathBuf,
        old: PathBuf,
    }

    impl Install {
        fn new(previous_version: bool) -> Self {
            let temp_dir = std::env::temp_dir();
            // Windows 的 canonicalize() 会加上安装器拒绝的路径前缀。
            #[cfg(unix)]
            let temp_dir = temp_dir.canonicalize().unwrap();
            let base = temp_dir.join(crate::desktop_token().unwrap());
            let app = base.join("所选 新目录/App");
            let data = app.with_file_name("Data");
            let old = base.join("当前账户/com.tingmo.app").join(PROFILE);
            prepare(&app, false).unwrap();
            if previous_version {
                let mut folders = data_folders(&data).unwrap();
                folders.children.remove(Path::new(WEBVIEW_DIR)).unwrap();
                fs::remove_dir(data.join(WEBVIEW_DIR)).unwrap();
                write_json(&data.join(DATA), &folders).unwrap();
            }
            Self {
                base,
                app,
                data,
                old,
            }
        }

        fn write_profile(path: &Path) {
            for (rel, bytes) in [
                ("Local State", r#"{"profile":{"last_used":"Default"}}"#),
                ("Default/Preferences", r#"{"profile":{}}"#),
                ("Default/Local Storage/leveldb/CURRENT", "MANIFEST-000001"),
                (
                    "Default/Local Storage/leveldb/MANIFEST-000001",
                    "fixture manifest",
                ),
                (
                    "Default/Local Storage/leveldb/000321.ldb",
                    "fixture activeJobs video-subber-config",
                ),
                ("Default/Cache/Cache_Data/data_0", "fixture cache"),
            ] {
                let dst = path.join(rel);
                fs::create_dir_all(dst.parent().unwrap()).unwrap();
                fs::write(dst, bytes).unwrap();
            }
        }

        fn bind(&self, registered: bool) {
            bind_folder(&self.data, registered, Some(&self.old)).unwrap();
        }
    }

    impl Drop for Install {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.base);
        }
    }

    #[test]
    fn registered_upgrade_copies_settings_and_task_index_before_removing_old_files() {
        let f = Install::new(true);
        Install::write_profile(&f.old);
        let foreign = f.old.join("Default/Cache/Cache_Data/用户文稿.txt");
        let sibling = f.old.parent().unwrap().join("其他资料.txt");
        fs::write(&foreign, b"original").unwrap();
        fs::write(&sibling, b"other").unwrap();
        for rel in ["settings/config.json", "jobs/task.json"] {
            fs::write(f.data.join(rel), b"backend data").unwrap();
        }
        f.bind(true);
        let id = super::super::identity(&f.old.join("Default/Preferences")).unwrap();
        let folder = prepare_profile(&f.data, Some(&f.old), false, &|_| Ok(())).unwrap();
        assert_eq!(folder, f.data.join(WEBVIEW_DIR));
        let new = folder.join(PROFILE);
        assert_eq!(
            fs::read(new.join("Default/Local Storage/leveldb/000321.ldb")).unwrap(),
            b"fixture activeJobs video-subber-config"
        );
        assert_ne!(
            id,
            super::super::identity(&new.join("Default/Preferences")).unwrap()
        );
        assert!(!f.old.join("Local State").exists());
        assert_eq!(fs::read(&foreign).unwrap(), b"original");
        assert!(!new.join("Default/Cache/Cache_Data/用户文稿.txt").exists());
        assert_eq!(fs::read(sibling).unwrap(), b"other");
        assert_eq!(
            fs::read(f.data.join("settings/config.json")).unwrap(),
            b"backend data"
        );
        assert_eq!(
            fs::read(f.data.join("jobs/task.json")).unwrap(),
            b"backend data"
        );
        assert!(
            fs::read_to_string(f.data.join("logs/webview2-migration.log"))
                .unwrap()
                .contains("用户文稿.txt")
        );
        assert_eq!(window_directory(&f.app).unwrap(), folder);
    }

    #[test]
    fn busy_old_updater_defers_until_first_window_and_never_overwrites_a_new_profile() {
        let f = Install::new(true);
        Install::write_profile(&f.old);
        f.bind(true);
        let busy = |_: &Path| Err(io::Error::other("模拟旧窗口占用"));
        assert!(prepare_profile(&f.data, Some(&f.old), false, &busy).is_err());
        assert!(!f.data.join(WEBVIEW_DIR).join(PROFILE).exists());
        let root = prepare_profile(&f.data, Some(&f.old), true, &busy).unwrap();
        assert!(f.old.join("Default/Preferences").exists());
        let log = fs::read_to_string(f.data.join("logs/webview2-migration.log")).unwrap();
        assert!(log.contains("模拟旧窗口占用") && log.contains(f.old.to_str().unwrap()));
        let new = root.join(PROFILE).join("Default/Preferences");
        fs::create_dir(new.parent().unwrap()).unwrap();
        fs::write(&new, b"new preference").unwrap();
        prepare_profile(&f.data, Some(&f.old), true, &|_| Ok(())).unwrap();
        assert_eq!(fs::read(new).unwrap(), b"new preference");
        assert!(f.old.join("Default/Local Storage/leveldb/CURRENT").exists());

        let retry = Install::new(true);
        Install::write_profile(&retry.old);
        retry.bind(true);
        assert!(prepare_profile(&retry.data, Some(&retry.old), false, &busy).is_err());
        let root = prepare_profile(&retry.data, Some(&retry.old), true, &|_| Ok(())).unwrap();
        assert!(root.join(PROFILE).join("Default/Preferences").is_file());
        assert!(!retry.old.exists());
    }

    #[test]
    fn foreign_or_replaced_profiles_and_unrecognized_databases_are_kept() {
        let f = Install::new(true);
        Install::write_profile(&f.old);
        f.bind(false);
        prepare_profile(&f.data, Some(&f.old), true, &|_| Ok(())).unwrap();
        let notices = cleanup_profiles(&f.data, Some(&f.old), &|_| Ok(())).unwrap();
        assert!(notices
            .iter()
            .any(|n| n.contains("归属记录") && n.contains(f.old.to_str().unwrap())));
        assert!(f.old.join("Local State").is_file());

        let f = Install::new(true);
        Install::write_profile(&f.old);
        f.bind(true);
        let backup = f.base.join("原目录");
        fs::rename(&f.old, &backup).unwrap();
        Install::write_profile(&f.old);
        prepare_profile(&f.data, Some(&f.old), true, &|_| Ok(())).unwrap();
        let notices = cleanup_profiles(&f.data, Some(&f.old), &|_| Ok(())).unwrap();
        assert!(!notices.is_empty());
        assert!(backup.join("Local State").exists() && f.old.join("Local State").exists());

        let f = Install::new(true);
        Install::write_profile(&f.old);
        let newer = f.old.join("Default/Local Storage/leveldb/unknown-format");
        fs::write(&newer, b"unknown").unwrap();
        f.bind(true);
        assert!(prepare_profile(&f.data, Some(&f.old), false, &|_| Ok(())).is_err());
        assert!(
            newer.exists()
                && f.old
                    .join("Default/Local Storage/leveldb/000321.ldb")
                    .exists()
        );
    }

    #[test]
    fn selected_profile_is_cleaned_only_when_idle_and_can_be_recreated_on_reinstall() {
        let f = Install::new(false);
        let root = prepare_profile(&f.data, None, true, &|_| Ok(())).unwrap();
        assert_eq!(managed_directory(&f.data).unwrap(), root);
        let engine = root.join(PROFILE);
        Install::write_profile(&engine);
        fs::write(f.data.join("settings/personal.json"), b"settings").unwrap();
        let busy = cleanup_profiles(&f.data, None, &|_| Err(io::Error::other("busy"))).unwrap();
        assert!(busy.iter().any(|n| n.contains("busy")));
        assert!(engine.join("Local State").is_file());
        assert!(cleanup_profiles(&f.data, None, &|_| Ok(()))
            .unwrap()
            .is_empty());
        assert!(!root.exists());
        assert_eq!(
            fs::read(f.data.join("settings/personal.json")).unwrap(),
            b"settings"
        );
        bind_folder(&f.data, false, None).unwrap();
        assert_eq!(window_directory(&f.app).unwrap(), root);
    }

    #[test]
    fn partial_migration_retains_originals_if_they_change_during_the_copy() {
        let f = Install::new(true);
        Install::write_profile(&f.old);
        f.bind(true);
        let source = f.old.join("Default/Preferences");
        let calls = std::cell::Cell::new(0);
        let recheck = |_: &Path| {
            calls.set(calls.get() + 1);
            if calls.get() == 2 {
                fs::write(&source, b"changed after copy")?;
            }
            Ok(())
        };
        let root = prepare_profile(&f.data, Some(&f.old), false, &recheck).unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(fs::read(&source).unwrap(), b"changed after copy");
        assert_eq!(
            fs::read(root.join(PROFILE).join("Default/Preferences")).unwrap(),
            br#"{"profile":{}}"#
        );
        assert!(f
            .old
            .join("Default/Local Storage/leveldb/000321.ldb")
            .exists());
    }

    #[cfg(unix)]
    #[test]
    fn redirected_or_shared_browser_files_are_not_removed() {
        let f = Install::new(false);
        let root = prepare_profile(&f.data, None, true, &|_| Ok(())).unwrap();
        let engine = root.join(PROFILE);
        Install::write_profile(&engine);
        let original = f.base.join("另存文件");
        fs::write(&original, b"personal").unwrap();
        let db = engine.join("Default/Local Storage/leveldb/000321.ldb");
        fs::remove_file(&db).unwrap();
        fs::hard_link(&original, &db).unwrap();
        assert!(!cleanup_profiles(&f.data, None, &|_| Ok(()))
            .unwrap()
            .is_empty());
        assert!(db.exists() && engine.join("Default/Preferences").exists());
        fs::remove_file(&db).unwrap();
        std::os::unix::fs::symlink(&original, &db).unwrap();
        assert!(!cleanup_profiles(&f.data, None, &|_| Ok(()))
            .unwrap()
            .is_empty());
        assert!(db.is_symlink());
        assert_eq!(fs::read(original).unwrap(), b"personal");
    }

    #[test]
    fn interrupted_profile_publication_resumes_only_the_registered_stage() {
        let f = Install::new(false);
        let root = f.data.join(WEBVIEW_DIR);
        let stage = root.join(".tingmo-webview-interrupted");
        let other = root.join(".tingmo-webview-foreign");
        Install::write_profile(&stage);
        Install::write_profile(&other);
        let mut folders = data_folders(&f.data).unwrap();
        let relative = Path::new(WEBVIEW_DIR).join(PROFILE);
        let mut proof = Folder::new(&stage, true).unwrap();
        proof.path = f.data.join(&relative);
        folders.children.insert(relative, proof);
        write_json(&f.data.join(DATA), &folders).unwrap();
        assert_eq!(window_directory(&f.app).unwrap(), root);
        assert!(!stage.exists());
        assert!(other
            .join("Default/Local Storage/leveldb/000321.ldb")
            .is_file());
        assert!(root.join(PROFILE).join("Default/Preferences").is_file());
    }

    #[test]
    fn new_database_files_after_copy_keep_the_entire_old_database() {
        let f = Install::new(true);
        Install::write_profile(&f.old);
        f.bind(true);
        let calls = std::cell::Cell::new(0);
        let active = f.old.join("Default/Local Storage/leveldb");
        let check = |_: &Path| {
            calls.set(calls.get() + 1);
            if calls.get() == 2 {
                fs::write(active.join("000322.log"), b"latest task")?;
            }
            Ok(())
        };
        prepare_profile(&f.data, Some(&f.old), false, &check).unwrap();
        for name in ["CURRENT", "000321.ldb", "000322.log"] {
            assert!(active.join(name).is_file());
        }
    }

    #[test]
    fn setup_timing_is_append_only_and_recognized_by_the_normal_log_inventory() {
        let f = Install::new(false);
        let helper = f.base.join("TingMo-layout.exe");
        let scratch = helper.with_file_name("tingmo-install-timing.log");
        let session = OsStr::new("2026-12-19_072730-42");
        let log = f
            .data
            .join("logs")
            .join("installer-2026-12-19_072730-42.log");
        let legacy = "installer-42-1700000000000.log";
        append_log(&f.data, legacy, b"previous installation\n").unwrap();
        for mark in ["stage=install_start\n", "stage=first_launch_requested\n"] {
            fs::write(&scratch, mark).unwrap();
            save_install_log(&f.app, &helper, session).unwrap();
            assert!(owned_or_new(&log));
        }
        let inventory = super::super::custom_cleanup::backend(&f.app, None).unwrap();
        let preview: serde_json::Value = serde_json::from_slice(&inventory).unwrap();
        for path in [&log, &f.data.join("logs").join(legacy)] {
            assert!(preview["cleanup_targets"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item["kind"] == "logs" && item["path"] == path.to_str().unwrap()));
        }
        assert_eq!(
            fs::read_to_string(&log).unwrap(),
            "stage=install_start\nstage=first_launch_requested\n"
        );
        fs::write(&log, b"my own file").unwrap();
        assert!(save_install_log(&f.app, &helper, session).is_err());
        for invalid in [
            "../settings",
            "2026-12-19_072730-../42",
            "2026-12-19_07/730-42",
        ] {
            assert!(save_install_log(&f.app, &helper, OsStr::new(invalid)).is_err());
        }
        assert_eq!(fs::read(log).unwrap(), b"my own file");
    }
}
