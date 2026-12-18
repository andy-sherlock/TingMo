//! Windows 只从 App 启动。程序和 Data 的文件身份采用与后台相同的凭据。
//! 安装助手由安装包临时释放，先核对本包清单，绝不扫描用户目录补认归属。

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Write},
    path::{Component, Path, PathBuf},
    time::UNIX_EPOCH,
};

#[path = "../windows/installer_data.rs"]
pub(crate) mod windows_data;

pub(crate) const WEBVIEW_DIR: &str = "webview2";
const PROGRAM: &str = ".tingmo-program.json";
const DATA: &str = ".tingmo-data.json";
const LEASE: &str = ".tingmo-setup.lock";
const PENDING: &str = ".tingmo-install-pending";
const DIRECTORIES: [&str; 12] = [
    "temp",
    "logs",
    "models",
    "jobs",
    "projects",
    "settings",
    "license",
    "updates",
    "cuda-runtime",
    ".file-owners",
    ".output-owners",
    WEBVIEW_DIR,
];

fn unsafe_path() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "无法确认位置、文件身份或写权限",
    )
}

pub(crate) fn data_for_app(app: &Path) -> io::Result<PathBuf> {
    let root = app.parent().ok_or_else(unsafe_path)?;
    if !app.is_absolute()
        || !app
            .file_name()
            .is_some_and(|p| p.eq_ignore_ascii_case("App"))
        || !root
            .file_name()
            .is_some_and(|p| !p.eq_ignore_ascii_case("App") && !p.eq_ignore_ascii_case("Data"))
        || app.components().any(|c| c == Component::ParentDir)
    {
        return Err(unsafe_path());
    }
    #[cfg(windows)]
    if !matches!(app.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), std::path::Prefix::Disk(_)))
    {
        return Err(unsafe_path());
    }
    Ok(root.join("Data"))
}

pub(crate) fn check_direct(path: &Path) -> io::Result<()> {
    if !path.is_absolute() || path.components().any(|part| part == Component::ParentDir) {
        return Err(unsafe_path());
    }
    for current in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        match fs::symlink_metadata(current) {
            Ok(meta) if crate::update::cache::is_redirect(&meta) => return Err(unsafe_path()),
            Ok(_) => (),
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(crate) fn directory(path: &Path) -> io::Result<()> {
    check_direct(path)?;
    fs::create_dir_all(path)?;
    check_direct(path)
}

#[cfg(unix)]
pub(crate) fn identity(path: &Path) -> io::Result<(u64, u128)> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::symlink_metadata(path)?;
    if meta.is_file() && meta.nlink() != 1 {
        return Err(unsafe_path());
    }
    Ok((meta.dev(), meta.ino().into()))
}

#[cfg(windows)]
pub(crate) fn identity(path: &Path) -> io::Result<(u64, u128)> {
    use std::os::windows::{
        fs::OpenOptionsExt,
        io::{AsRawHandle, RawHandle},
    };
    #[repr(C)]
    struct FileId {
        volume: u64,
        id: [u8; 16],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            out: *mut std::ffi::c_void,
            size: u32,
        ) -> i32;
    }
    // 目录使用 BACKUP_SEMANTICS。OPEN_REPARSE_POINT 禁止跟随最后一级链接。
    let file = File::options()
        .access_mode(0x80)
        .custom_flags(0x02200000)
        .open(path)?;
    let meta = file.metadata()?;
    let mut info = FileId {
        volume: 0,
        id: [0; 16],
    };
    let mut standard = [0u64; 3];
    unsafe {
        if GetFileInformationByHandleEx(file.as_raw_handle(), 18, (&raw mut info).cast(), 24) == 0
            || GetFileInformationByHandleEx(
                file.as_raw_handle(),
                1,
                standard.as_mut_ptr().cast(),
                24,
            ) == 0
        {
            return Err(io::Error::last_os_error());
        }
    }
    if crate::update::cache::is_redirect(&meta) || (meta.is_file() && standard[2] as u32 != 1) {
        return Err(unsafe_path());
    }
    Ok((info.volume, u128::from_le_bytes(info.id)))
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
struct Receipt {
    path: PathBuf,
    created: bool,
    device: u64,
    file_id: u128,
    size: u64,
    mtime_ns: u64,
    sha256: String,
}

fn receipt(path: &Path, known_hash: Option<&str>) -> io::Result<Receipt> {
    check_direct(path)?;
    let (device, file_id) = identity(path)?;
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || file_id == 0 {
        return Err(unsafe_path());
    }
    let sha256 = if let Some(value) = known_hash {
        value.to_owned()
    } else {
        let mut sha = Sha256::new();
        io::copy(&mut File::open(path)?, &mut sha)?;
        // 读取安装文件可能耗时。不能把核验期间换进来的同名文件当成旧程序。
        check_direct(path)?;
        let after = fs::symlink_metadata(path)?;
        if !after.is_file()
            || after.len() != meta.len()
            || after.modified()? != meta.modified()?
            || identity(path)? != (device, file_id)
        {
            return Err(unsafe_path());
        }
        format!("{:x}", sha.finalize())
    };
    let mtime_ns = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(|_| unsafe_path())?
        .as_nanos() as u64;
    Ok(Receipt {
        path: path.to_owned(),
        created: true,
        device,
        file_id,
        size: meta.len(),
        mtime_ns,
        sha256,
    })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> io::Result<T> {
    check_direct(path)?;
    identity(path)?;
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() > 64 * 1024 * 1024 {
        return Err(unsafe_path());
    }
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn write_json(path: &Path, data: &impl Serialize) -> io::Result<()> {
    check_direct(path)?;
    let tmp = path.with_extension(format!("{}.tmp", crate::desktop_token()?));
    let mut output = File::create_new(&tmp)?;
    let result = (|| {
        output.write_all(&serde_json::to_vec(data)?)?;
        output.sync_all()?;
        drop(output);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

// 日志、更新包与后台共用 Data/.file-owners。非安装版不写任何凭据。
fn marker(path: &Path) -> Option<PathBuf> {
    let folder = path.parent()?;
    let root = folder.parent()?;
    if root.file_name()? != "Data"
        || !matches!(folder.file_name()?.to_str()?, "logs" | "updates" | "temp")
    {
        return None;
    }
    let name = path.to_str()?;
    #[cfg(windows)]
    let name = name.to_lowercase();
    let digest = Sha256::digest(name.as_bytes());
    Some(root.join(".file-owners").join(format!("{digest:x}.json")))
}

pub(crate) fn owned_or_new(path: &Path) -> bool {
    let Some(marker) = marker(path) else {
        return true;
    };
    if check_direct(path).is_err() {
        return false;
    }
    match path.try_exists() {
        Ok(false) => true,
        Ok(true) => read_json::<Receipt>(&marker)
            .is_ok_and(|saved| receipt(path, None).is_ok_and(|file| file == saved)),
        Err(_) => false,
    }
}

pub(crate) fn register(path: &Path, digest: Option<&str>) -> io::Result<()> {
    let Some(marker) = marker(path) else {
        return Ok(());
    };
    let saved = receipt(path, digest)?;
    directory(marker.parent().ok_or_else(unsafe_path)?)?;
    if marker.try_exists()? && read_json::<Receipt>(&marker)?.path != path {
        return Err(unsafe_path());
    }
    write_json(&marker, &saved)
}

// 后台输出可能很密集。首写核对旧日志，此后只追加摘要，事件和输出流结束时才落盘。
#[derive(Default)]
pub(crate) struct LogState {
    hash: Sha256,
    last: Option<Receipt>,
}

impl LogState {
    pub(crate) fn check(&mut self, path: &Path) -> io::Result<()> {
        let Some(marker) = marker(path) else {
            return Ok(());
        };
        check_direct(path)?;
        if let Some(previous) = &self.last {
            if &receipt(path, Some(&previous.sha256))? != previous {
                return Err(unsafe_path());
            }
        } else if path.try_exists()? {
            let saved: Receipt = read_json(&marker)?;
            let mut hash = Sha256::new();
            io::copy(&mut File::open(path)?, &mut hash)?;
            let digest = format!("{:x}", hash.clone().finalize());
            if receipt(path, Some(&digest))? != saved {
                return Err(unsafe_path());
            }
            self.hash = hash;
            self.last = Some(saved);
        }
        Ok(())
    }

    pub(crate) fn written(&mut self, path: &Path, data: &[u8], flush: bool) -> io::Result<()> {
        if marker(path).is_none() {
            return Ok(());
        }
        self.hash.update(data);
        let digest = format!("{:x}", self.hash.clone().finalize());
        let next = receipt(path, Some(&digest))?;
        if next.size != self.last.as_ref().map_or(0, |old| old.size) + data.len() as u64
            || self
                .last
                .as_ref()
                .is_some_and(|old| (old.device, old.file_id) != (next.device, next.file_id))
        {
            return Err(unsafe_path());
        }
        self.last = Some(next);
        if flush {
            register(path, Some(&digest))?;
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize, PartialEq, Eq, Debug)]
struct Folder {
    path: PathBuf,
    id: (u64, u128),
    created: bool,
}

impl Folder {
    fn new(path: &Path, created: bool) -> io::Result<Self> {
        check_direct(path)?;
        if !path.is_dir() {
            return Err(unsafe_path());
        }
        Ok(Self {
            path: path.into(),
            id: identity(path)?,
            created,
        })
    }

    fn verify(&self, expected: &Path) -> io::Result<()> {
        if self != &Self::new(expected, self.created)? {
            return Err(unsafe_path());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Program {
    app: Folder,
    root: Folder,
    lease: Receipt,
    pending: Option<Receipt>,
    files: BTreeMap<PathBuf, Vec<Receipt>>,
    folders: BTreeMap<PathBuf, Folder>,
}

#[derive(Serialize, Deserialize)]
struct DataFolders {
    root: Folder,
    data: Folder,
    children: BTreeMap<PathBuf, Folder>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    legacy_webview: Option<Folder>,
}

fn data_folders(data: &Path) -> io::Result<DataFolders> {
    let saved: DataFolders = read_json(&data.join(DATA))?;
    saved.root.verify(data.parent().ok_or_else(unsafe_path)?)?;
    saved.data.verify(data)?;
    Ok(saved)
}

pub(crate) fn check_data(app: &Path) -> io::Result<()> {
    check_direct(app)?;
    let data = data_for_app(app)?;
    data_folders(&data)?;
    for name in DIRECTORIES {
        check_direct(&data.join(name))?;
    }
    Ok(())
}

fn program(app: &Path) -> io::Result<Program> {
    data_for_app(app)?;
    let saved: Program = read_json(&app.join(PROGRAM))?;
    saved.app.verify(app)?;
    saved.root.verify(app.parent().ok_or_else(unsafe_path)?)?;
    Ok(saved)
}

#[cfg(windows)]
fn private_folders(app: &Path, data: &Path) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    // 文件名仅通过子进程环境传入，绝不插入脚本。只为新目录设置权限；已有目录只核对。
    let script = r#"
$ErrorActionPreference='Stop'
$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value
foreach ($p in @($env:TINGMO_SETUP_APP, $env:TINGMO_SETUP_DATA)) {
    if (![IO.Directory]::Exists($p)) {
        $acl=New-Object System.Security.AccessControl.DirectorySecurity
        $acl.SetSecurityDescriptorSddlForm(('O:{0}D:P(A;OICI;FA;;;{0})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)' -f $sid))
        [void][IO.Directory]::CreateDirectory($p,$acl)
    }
    $acl=[IO.Directory]::GetAccessControl($p)
    if ($acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $sid) {exit 1}
    $private=$false
    foreach ($ace in $acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier])) {
        if ($ace.AccessControlType -ne 'Allow') {continue}
        if ($ace.IdentityReference.Value -eq $sid) {$private=$true}
        if ($ace.IdentityReference.Value -notin @($sid,'S-1-5-18','S-1-5-32-544')) {exit 1}
    }
    if (!$private) {exit 1}
}
"#;
    let status = std::process::Command::new(
        crate::windows_system32().join(r"WindowsPowerShell\v1.0\powershell.exe"),
    )
    .args([
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        script,
    ])
    .env("TINGMO_SETUP_APP", app)
    .env("TINGMO_SETUP_DATA", data)
    .creation_flags(0x08000000)
    .status()?;
    if !status.success() {
        return Err(unsafe_path());
    }
    Ok(())
}

fn prepare(app: &Path, updating: bool) -> io::Result<()> {
    let data = data_for_app(app)?;
    check_direct(app)?;
    check_direct(&data)?;
    let root = app.parent().ok_or_else(unsafe_path)?;
    let create_root = !root.try_exists()?;
    let create_app = !app.try_exists()?;
    let create_data = !data.try_exists()?;
    if updating && (create_app || create_data) {
        return Err(unsafe_path());
    }
    if !create_app {
        program(app)?;
    }
    if !create_data {
        check_data(app)?;
    }
    directory(root)?;
    #[cfg(windows)]
    private_folders(app, &data)?;
    #[cfg(not(windows))]
    {
        directory(app)?;
        directory(&data)?;
    }
    if create_data {
        let mut children = BTreeMap::new();
        for name in DIRECTORIES {
            let path = data.join(name);
            fs::create_dir(&path)?;
            children.insert(PathBuf::from(name), Folder::new(&path, true)?);
        }
        write_json(
            &data.join(DATA),
            &DataFolders {
                data: Folder::new(&data, true)?,
                root: Folder::new(root, create_root)?,
                children,
                legacy_webview: None,
            },
        )?;
    }
    if create_app {
        let lease = app.join(LEASE);
        File::create_new(&lease)?;
        let saved = Program {
            app: Folder::new(app, true)?,
            root: Folder::new(root, create_root)?,
            lease: receipt(&lease, None)?,
            pending: None,
            files: BTreeMap::new(),
            folders: BTreeMap::new(),
        };
        write_json(&app.join(PROGRAM), &saved)?;
    }
    // 更新时只检查 App 的写权限，不在原 Data 中写入任何东西。
    for dir in [Some(app), create_data.then_some(data.as_path())]
        .into_iter()
        .flatten()
    {
        let probe = dir.join(format!(".{}.probe", crate::desktop_token()?));
        File::create_new(&probe)?;
        fs::remove_file(probe)?;
    }
    Ok(())
}

fn begin(app: &Path, stage: &Path) -> io::Result<()> {
    let mut installed = program(app)?;
    if stage.parent() != Some(app)
        || !stage
            .file_name()
            .is_some_and(|s| s.to_string_lossy().starts_with(".tingmo-stage-"))
    {
        return Err(unsafe_path());
    }
    let pending = app.join(PENDING);
    if pending.try_exists()? {
        if installed.pending != Some(receipt(&pending, None)?) {
            return Err(unsafe_path());
        }
    } else {
        File::create_new(&pending)?;
        installed.pending = Some(receipt(&pending, None)?);
        write_json(&app.join(PROGRAM), &installed)?;
    }
    fs::create_dir(stage)
}

fn child_path(root: &Path, relative: &Path) -> io::Result<PathBuf> {
    if relative.as_os_str().is_empty()
        || relative.components().any(|c| !matches!(c, Component::Normal(s) if !s.to_string_lossy().contains(':') && !s.to_string_lossy().ends_with([' ', '.'])))
        || [PROGRAM, LEASE, PENDING, "desktop-instance.lock", "desktop-instance-address"].iter().any(|p| relative.as_os_str().eq_ignore_ascii_case(p))
    {
        return Err(unsafe_path());
    }
    let target = root.join(relative);
    check_direct(&target)?;
    Ok(target)
}

fn file_list(list: &Path) -> io::Result<Vec<PathBuf>> {
    let bytes = fs::read(list)?;
    if bytes.len() % 2 != 0 {
        return Err(unsafe_path());
    }
    let units = bytes
        .chunks_exact(2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .collect::<Vec<_>>();
    let names = String::from_utf16(&units).map_err(|_| unsafe_path())?;
    let files: Vec<_> = names
        .trim_start_matches('\u{feff}')
        .lines()
        .map(PathBuf::from)
        .collect();
    for required in [
        "TingMo.exe",
        "uninstall.exe",
        "backend-dist/tingmo-backend.exe",
    ] {
        if !files.iter().any(|p| p == Path::new(required)) {
            return Err(unsafe_path());
        }
    }
    Ok(files)
}

fn verified(app: &Path, saved: &Program, name: &Path) -> io::Result<bool> {
    let path = child_path(app, name)?;
    if !path.try_exists()? {
        return Ok(false);
    }
    let current = receipt(&path, None)?;
    Ok(saved
        .files
        .get(name)
        .is_some_and(|entries| entries.contains(&current)))
}

// NSIS 在独占锁下把包内文件写进新建的临时目录。只接收包内清单明列的文件。
// 移动之前先登记两组身份，若中途断电，重新运行只会替换仍能确认的旧版或新版文件。
fn publish(app: &Path, stage: &Path, list: &Path) -> io::Result<()> {
    let mut saved = program(app)?;
    if stage.parent() != Some(app)
        || !stage
            .file_name()
            .is_some_and(|s| s.to_string_lossy().starts_with(".tingmo-stage-"))
        || saved.pending != Some(receipt(&app.join(PENDING), None)?)
    {
        return Err(unsafe_path());
    }
    let mut incoming = BTreeMap::new();
    for name in file_list(list)? {
        let source = child_path(stage, &name)?;
        let target = child_path(app, &name)?;
        if target.try_exists()? && !verified(app, &saved, &name)? {
            return Err(unsafe_path());
        }
        let mut next = receipt(&source, None)?;
        next.path = target.clone();
        if incoming.insert(name, next).is_some() {
            return Err(unsafe_path());
        }
    }
    // 包内缺件或同名文件无法确认时，前面就已停止。此时才创建新程序目录。
    let mut checked = std::collections::BTreeSet::new();
    for (name, next) in &incoming {
        for parent in name
            .ancestors()
            .skip(1)
            .filter(|x| !x.as_os_str().is_empty())
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            if !checked.insert(parent) {
                continue;
            }
            let path = child_path(app, parent)?;
            if !path.try_exists()? {
                fs::create_dir(&path)?;
                saved
                    .folders
                    .insert(parent.to_owned(), Folder::new(&path, true)?);
            } else {
                saved
                    .folders
                    .get(parent)
                    .ok_or_else(unsafe_path)?
                    .verify(&path)?;
            }
        }
        let versions = saved.files.entry(name.clone()).or_default();
        if !versions.contains(next) {
            versions.push(next.clone());
        }
    }
    write_json(&app.join(PROGRAM), &saved)?;
    for (name, next) in incoming {
        let source = child_path(stage, &name)?;
        let target = child_path(app, &name)?;
        let mut check = receipt(&source, Some(&next.sha256))?;
        check.path = target.clone();
        if check != next || (target.try_exists()? && !verified(app, &saved, &name)?) {
            return Err(unsafe_path());
        }
        fs::rename(&source, &target)?;
        saved.files.insert(name.clone(), vec![next]);
        for parent in source.ancestors().skip(1).take_while(|p| *p != stage) {
            let _ = fs::remove_dir(parent);
        }
    }
    let _ = fs::remove_dir(stage);
    write_json(&app.join(PROGRAM), &saved)
}

fn confirm(app: &Path) -> io::Result<()> {
    if program(app)?.pending != Some(receipt(&app.join(PENDING), None)?) {
        return Err(unsafe_path());
    }
    preflight(app)
}

pub(crate) fn preflight(app: &Path) -> io::Result<()> {
    let saved = program(app)?;
    let data = data_for_app(app)?;
    data_folders(&data)?;
    for name in [
        "TingMo.exe",
        "uninstall.exe",
        "backend-dist/tingmo-backend.exe",
    ] {
        if !verified(app, &saved, Path::new(name))? {
            return Err(unsafe_path());
        }
    }
    Ok(())
}

// 这里只碰程序文件。维护面板已独立处理用户明确选择的资料。
fn remove_program(app: &Path) -> io::Result<()> {
    preflight(app)?;
    let saved = program(app)?;
    for name in saved.files.keys() {
        if let Ok(true) = verified(app, &saved, name) {
            fs::remove_file(child_path(app, name)?)?;
        }
    }
    for (name, dir) in saved.folders.iter().rev() {
        if let Ok(path) = child_path(app, name) {
            if dir.created && dir.verify(&path).is_ok() {
                let _ = fs::remove_dir(path);
            }
        }
    }
    Ok(())
}

fn finish_removal(app: &Path, full: bool) -> io::Result<()> {
    let mut saved = program(app)?;
    if app.join("TingMo.exe").try_exists()? || app.join("uninstall.exe").try_exists()? {
        return Err(unsafe_path());
    }
    let data = data_for_app(app)?;
    let marker = data.join(DATA);
    let owned = data_folders(&data)?;
    if full {
        for name in DIRECTORIES {
            let path = data.join(name);
            if owned
                .children
                .get(Path::new(name))
                .is_some_and(|folder| folder.created && folder.verify(&path).is_ok())
            {
                let _ = fs::remove_dir(path);
            }
        }
        if owned.data.created && fs::read_dir(&data)?.all(|p| p.is_ok_and(|e| e.path() == marker)) {
            fs::remove_file(marker)?;
            let _ = fs::remove_dir(data);
        }
    }
    // 旧版地址或用户文件可能仍在。保留目录凭据，让下次安装仍能核对这个 App。
    if fs::read_dir(app)?
        .all(|e| e.is_ok_and(|entry| entry.file_name() == PROGRAM || entry.file_name() == LEASE))
    {
        let path = app.join(LEASE);
        if receipt(&path, None).is_ok_and(|current| current == saved.lease) {
            fs::remove_file(path)?;
        }
        fs::remove_file(app.join(PROGRAM))?;
        if saved.app.created {
            let _ = fs::remove_dir(app);
        }
    } else {
        // 程序已经卸载。再装只复用目录身份，不沿用旧文件替换资格。
        saved.files.clear();
        saved.pending = None;
        write_json(&app.join(PROGRAM), &saved)?;
    }
    if full && owned.root.created {
        let _ = fs::remove_dir(saved.root.path);
    }
    Ok(())
}

pub(crate) fn run(args: &[std::ffi::OsString]) -> io::Result<()> {
    let [operation, app, rest @ ..] = args else {
        return Err(unsafe_path());
    };
    let exe = std::env::current_exe()?;
    if !exe
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("TingMo-layout.exe"))
    {
        return Err(unsafe_path());
    }
    let app = Path::new(app);
    #[cfg(windows)]
    if matches!(
        operation.to_str(),
        Some(
            "begin"
                | "publish"
                | "confirm"
                | "remove"
                | "webview-setup"
                | "webview-migrate"
                | "webview-cleanup"
        )
    ) && !crate::update::setup_lease_held(app)?
    {
        return Err(unsafe_path());
    }
    match (operation.to_str(), rest) {
        (Some("prepare"), [updating]) => prepare(app, updating == "1"),
        (Some("begin"), [stage]) => begin(app, Path::new(stage)),
        (Some("publish"), [stage, list]) => publish(app, Path::new(stage), Path::new(list)),
        (Some("confirm"), []) => confirm(app),
        (Some("preflight"), []) => preflight(app),
        (Some("remove"), []) => remove_program(app),
        (Some("finish"), [code])
            if code == "44" || code == "45" || code == "46" || code == "42" =>
        {
            finish_removal(app, code == "44")
        }
        _ => windows_data::run_setup_step(operation.to_str(), app, rest, &exe),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        base: PathBuf,
        app: PathBuf,
        data: PathBuf,
    }
    impl Fixture {
        fn new() -> Self {
            let base = std::env::temp_dir().join(crate::desktop_token().unwrap());
            let root = base.join("听墨 安装位置");
            let (app, data) = (root.join("App"), root.join("Data"));
            fs::create_dir(&base).unwrap();
            Self { base, app, data }
        }

        fn stage(&self, version: &str) -> (PathBuf, PathBuf) {
            let stage = self.app.join(format!(".tingmo-stage-{version}"));
            begin(&self.app, &stage).unwrap();
            let names = [
                "TingMo.exe",
                "uninstall.exe",
                "backend-dist/tingmo-backend.exe",
                "bin/程序.dll",
            ];
            let list = self.base.join("files.txt");
            fs::write(
                &list,
                names
                    .join("\r\n")
                    .encode_utf16()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            for name in names {
                let p = stage.join(name);
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                fs::write(p, version).unwrap();
            }
            (stage, list)
        }

        fn apply(&self, version: &str) {
            prepare(&self.app, version != "A").unwrap();
            let (stage, list) = self.stage(version);
            publish(&self.app, &stage, &list).unwrap();
            confirm(&self.app).unwrap();
            fs::remove_file(self.app.join(PENDING)).unwrap();
            preflight(&self.app).unwrap();
            assert!(!stage.exists());
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.base);
        }
    }

    #[test]
    fn fresh_install_and_legacy_upgrade_do_not_use_desktop_coordination_files() {
        let f = Fixture::new();
        f.apply("A");
        let lock = f.app.join("desktop-instance.lock");
        let address = f.app.join("desktop-instance-address");
        assert!(!lock.exists() && !address.exists());

        // 第 20 次包在程序登记里存过空锁的凭据。断电也可能留下通知地址。
        fs::write(&lock, b"").unwrap();
        fs::write(&address, b"135 127.0.0.1:10123").unwrap();
        let record = f.app.join(PROGRAM);
        let mut old: serde_json::Value = read_json(&record).unwrap();
        old["instance"] = serde_json::to_value(receipt(&lock, None).unwrap()).unwrap();
        write_json(&record, &old).unwrap();
        fs::write(&lock, b"keep").unwrap();
        let settings = f.data.join("settings/config.json");
        fs::write(&settings, b"user settings").unwrap();
        f.apply("B");
        preflight(&f.app).unwrap();
        assert!(read_json::<serde_json::Value>(&record)
            .unwrap()
            .get("instance")
            .is_none());
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, false).unwrap();
        assert!(program(&f.app).unwrap().files.is_empty());
        assert_eq!(fs::read(&lock).unwrap(), b"keep");
        assert_eq!(fs::read(&address).unwrap(), b"135 127.0.0.1:10123");
        assert_eq!(fs::read(&settings).unwrap(), b"user settings");
        f.apply("A"); // 仅卸程序后，带着旧文件的总目录仍可重新安装。
        assert_eq!(fs::read(lock).unwrap(), b"keep");
        assert_eq!(fs::read(address).unwrap(), b"135 127.0.0.1:10123");
        assert_eq!(fs::read(settings).unwrap(), b"user settings");
    }

    #[test]
    fn layout_first_install_update_and_remove_leave_all_user_data_in_place() {
        let f = Fixture::new();
        f.apply("A");
        let personal = f.data.join("成品/自放资料.txt");
        directory(personal.parent().unwrap()).unwrap();
        fs::write(&personal, b"original").unwrap();
        let proof = receipt(&personal, None).unwrap();
        let unknown = f.app.join("bin/个人文件");
        fs::write(&unknown, b"private").unwrap();
        f.apply("B");
        assert_eq!(proof, receipt(&personal, None).unwrap());
        assert_eq!(fs::read(f.app.join("TingMo.exe")).unwrap(), b"B");
        assert!(!f.app.join("App").exists());
        let changed = f.app.join("bin/程序.dll");
        fs::write(&changed, b"user edit").unwrap();
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, true).unwrap();
        assert_eq!(proof, receipt(&personal, None).unwrap());
        assert_eq!(fs::read(unknown).unwrap(), b"private");
        assert_eq!(fs::read(changed).unwrap(), b"user edit");
        assert!(!f.app.join("TingMo.exe").exists());
        assert!(!f.app.join("backend-dist").exists());
    }

    #[test]
    fn installer_commands_are_not_desktop_actions_and_confirm_rechecks_pending() {
        let f = Fixture::new();
        assert!(run(&["prepare".into(), f.app.clone().into_os_string(), "0".into()]).is_err());
        assert!(!f.app.exists());
        prepare(&f.app, false).unwrap();
        let (stage, list) = f.stage("initial");
        publish(&f.app, &stage, &list).unwrap();
        let pending = f.app.join(PENDING);
        fs::write(&pending, b"private").unwrap();
        assert!(confirm(&f.app).is_err());
        assert!(finish_removal(&f.app, true).is_err());
        assert_eq!(fs::read(pending).unwrap(), b"private");
    }

    #[test]
    fn installer_refuses_foreign_paths_and_never_updates_data() {
        let f = Fixture::new();
        assert!(prepare(&f.app, true).is_err());
        assert!(prepare(&f.app.join("App"), false).is_err());
        directory(&f.data).unwrap();
        fs::write(f.data.join("文稿.txt"), b"private").unwrap();
        assert!(prepare(&f.app, false).is_err());
        assert!(!f.app.exists());
        assert!(child_path(&f.app, Path::new("../Data/文稿.txt")).is_err());
        assert!(child_path(&f.app, Path::new("file:stream")).is_err());
        assert_eq!(fs::read(f.data.join("文稿.txt")).unwrap(), b"private");
    }

    #[test]
    fn interrupted_extract_can_retry_and_unknown_target_is_not_replaced() {
        let f = Fixture::new();
        f.apply("A");
        let (stage, list) = f.stage("interrupted");
        fs::remove_file(stage.join("TingMo.exe")).unwrap();
        assert!(publish(&f.app, &stage, &list).is_err());
        assert_eq!(fs::read(f.app.join("TingMo.exe")).unwrap(), b"A");
        f.apply("B");
        let original = f.app.join("bin/程序.dll");
        let different = f.base.join("another");
        fs::write(&different, b"B").unwrap();
        fs::rename(&different, &original).unwrap();
        let (stage, list) = f.stage("C");
        assert!(publish(&f.app, &stage, &list).is_err());
        assert_eq!(fs::read(&original).unwrap(), b"B");
        assert_eq!(fs::read(f.app.join("TingMo.exe")).unwrap(), b"B");
    }

    #[test]
    fn unmodified_program_and_empty_private_roots_can_be_removed() {
        let f = Fixture::new();
        f.apply("A");
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, true).unwrap();
        assert!(!f.app.parent().unwrap().exists());
    }

    #[test]
    fn program_only_preserves_the_empty_data_tree_for_reinstallation() {
        let f = Fixture::new();
        f.apply("A");
        let marker = receipt(&f.data.join(DATA), None).unwrap();
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, false).unwrap();
        assert!(!f.app.exists());
        assert!(f.data.join("settings").is_dir());
        f.apply("A");
        assert_eq!(receipt(&f.data.join(DATA), None).unwrap(), marker);
        let logs = f.data.join("logs");
        fs::rename(&logs, f.base.join("previous")).unwrap();
        fs::create_dir(&logs).unwrap();
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, true).unwrap();
        assert!(logs.is_dir());
    }

    #[test]
    fn only_installed_child_gets_the_private_temporary_directories() {
        let f = Fixture::new();
        f.apply("A");
        let original = std::env::var_os("TEMP");
        let mut cmd = std::process::Command::new("synthetic");
        crate::configure_backend_storage(&mut cmd, &f.app).unwrap();
        let values: BTreeMap<_, _> = cmd
            .get_envs()
            .map(|(k, v)| (k, PathBuf::from(v.unwrap())))
            .collect();
        for key in [
            "TMP",
            "TEMP",
            "TMPDIR",
            "MODELSCOPE_CACHE",
            "HF_HOME",
            "TORCH_HOME",
        ] {
            assert!(values[std::ffi::OsStr::new(key)].starts_with(f.data.join("temp")));
        }
        assert_eq!(std::env::var_os("TEMP"), original);
    }

    #[cfg(unix)]
    #[test]
    fn redirects_and_multi_linked_files_are_not_owned() {
        let f = Fixture::new();
        f.apply("A");
        let hidden = f.base.join("fake");
        fs::rename(&f.data, &hidden).unwrap();
        std::os::unix::fs::symlink(&hidden, &f.data).unwrap();
        assert!(prepare(&f.app, true).is_err());
        assert!(preflight(&f.app).is_err());
        assert!(!owned_or_new(&f.data.join("updates/new.exe")));
        let file = f.app.join("TingMo.exe");
        fs::hard_link(&file, f.base.join("user-file")).unwrap();
        assert!(receipt(&file, None).is_err());
    }

    #[test]
    fn desktop_receipt_matches_backend_contract_and_rejects_substitution() {
        let f = Fixture::new();
        f.apply("A");
        let log = f.data.join("logs/backend-startup.log");
        directory(log.parent().unwrap()).unwrap();
        fs::write(&log, b"test").unwrap();
        assert!(!owned_or_new(&log));
        register(&log, None).unwrap();
        assert!(owned_or_new(&log));
        let value: serde_json::Value = read_json(&marker(&log).unwrap()).unwrap();
        assert_eq!(value["path"], log.to_str().unwrap());
        assert_eq!(value["created"], true);
        assert_eq!(value["size"], 4);
        assert_eq!(value["sha256"], format!("{:x}", Sha256::digest(b"test")));
        fs::write(&log, b"edit").unwrap();
        assert!(!owned_or_new(&log));
    }
}
