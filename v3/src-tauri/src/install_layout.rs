//! Windows 只从 App 启动。安装包的运行库整目录交付，Data 文件仍使用与后台相同的凭据。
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

#[path = "../windows/custom_cleanup.rs"]
pub(crate) mod custom_cleanup;
#[path = "../windows/installer_data.rs"]
pub(crate) mod windows_data;

pub(crate) const WEBVIEW_DIR: &str = "webview2";
const RUNTIME: &str = "backend-dist/_internal";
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
    #[serde(default, skip_serializing_if = "String::is_empty")]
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

// 安装锁和未完成标记只能是空文件。旧记录也使用空内容的固定摘要。
fn empty_marker(path: &Path) -> io::Result<Receipt> {
    let proof = receipt(path, Some(&format!("{:x}", Sha256::digest([]))))?;
    if proof.size != 0 {
        return Err(unsafe_path());
    }
    Ok(proof)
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

fn owner_name(path: &Path) -> io::Result<String> {
    let text = path.to_str().ok_or_else(unsafe_path)?;
    #[cfg(windows)]
    let text = text.replace('/', r"\").to_lowercase();
    Ok(format!("{:x}.json", Sha256::digest(text.as_bytes())))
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
    Some(root.join(".file-owners").join(owner_name(path).ok()?))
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    incoming_runtime: Option<Folder>,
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

// 安装器传入「用户选择的总目录/App」。已登记的更新、修复和保留资料后的重装沿用原位置。
fn select_install_app(app: &Path, existing: bool) -> io::Result<PathBuf> {
    let root = app.parent().ok_or_else(unsafe_path)?;
    if !app.is_absolute()
        || app
            .file_name()
            .is_none_or(|s| !s.eq_ignore_ascii_case("App"))
    {
        return Err(unsafe_path());
    }
    if existing {
        return Ok(app.to_owned());
    }
    check_direct(root)?;
    let drive = root.parent().is_none();
    if !drive && (root.join(PROGRAM).try_exists()? || root.join(DATA).try_exists()?) {
        return Err(unsafe_path());
    }
    let nested = drive
        || (root.try_exists()?
            && fs::read_dir(root)?.next().transpose()?.is_some()
            && !app.join(PROGRAM).try_exists()?
            && !root.join("Data").join(DATA).try_exists()?);
    Ok(if nested {
        root.join("TingMo").join("App")
    } else {
        app.to_owned()
    })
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
    // 自动追加的 TingMo 也可能已被用户占用。没有旧安装可核对时只接受空目录。
    if create_app
        && create_data
        && !create_root
        && fs::read_dir(root)?.next().transpose()?.is_some()
    {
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
            lease: empty_marker(&lease)?,
            pending: None,
            files: BTreeMap::new(),
            folders: BTreeMap::new(),
            incoming_runtime: None,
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
        if installed.pending != Some(empty_marker(&pending)?) {
            return Err(unsafe_path());
        }
    } else {
        File::create_new(&pending)?;
        installed.pending = Some(empty_marker(&pending)?);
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
    // 新旧清单都只比对文件身份、大小和修改时间。视频工具的摘要留给显式修复检查。
    let current = receipt(&path, Some(""))?;
    Ok(saved.files.get(name).is_some_and(|entries| {
        entries.iter().any(|entry| {
            entry.created
                && entry.path == current.path
                && entry.device == current.device
                && entry.file_id == current.file_id
                && entry.size == current.size
                && entry.mtime_ns == current.mtime_ns
        })
    }))
}

// NSIS 在独占锁下把包内文件写进新建的临时目录。只接收包内清单明列的文件。
// 移动之前先登记两组身份，若中途断电，重新运行只会替换仍能确认的旧版或新版文件。
fn publish(app: &Path, stage: &Path, list: &Path, video_hashes: [&str; 2]) -> io::Result<()> {
    let mut saved = program(app)?;
    if stage.parent() != Some(app)
        || !stage
            .file_name()
            .is_some_and(|s| s.to_string_lossy().starts_with(".tingmo-stage-"))
        || saved.pending != Some(empty_marker(&app.join(PENDING))?)
    {
        return Err(unsafe_path());
    }
    let mut incoming = BTreeMap::new();
    let runtime = Path::new(RUNTIME);
    let mut has_runtime = false;
    for name in file_list(list)? {
        if name.starts_with(runtime) {
            has_runtime = true;
            continue;
        }
        let source = child_path(stage, &name)?;
        let target = child_path(app, &name)?;
        if target.try_exists()? && !verified(app, &saved, &name)? {
            return Err(unsafe_path());
        }
        let digest = if name == Path::new("bin/ffmpeg.exe") {
            video_hashes[0]
        } else if name == Path::new("bin/ffprobe.exe") {
            video_hashes[1]
        } else {
            ""
        };
        let mut next = receipt(&source, Some(digest))?;
        next.path = target.clone();
        if incoming.insert(name, next).is_some() {
            return Err(unsafe_path());
        }
    }
    // PyInstaller 的私有运行库占了几乎全部文件。解压由 NSIS 逐条检查，发布只切换目录。
    if has_runtime {
        let source = child_path(stage, runtime)?;
        let target = child_path(app, runtime)?;
        let mut next = Folder::new(&source, true)?;
        next.path = target.clone();
        if target.try_exists()? {
            let current = Folder::new(&target, true)?;
            if saved.folders.get(runtime) != Some(&current)
                && saved.incoming_runtime.as_ref() != Some(&current)
            {
                return Err(unsafe_path());
            }
            saved.folders.insert(runtime.to_owned(), current);
        }
        saved.incoming_runtime = Some(next);
        // 兼容旧版的逐文件清单，不再把它写回新清单。
        saved.files.retain(|name, _| !name.starts_with(runtime));
        saved
            .folders
            .retain(|name, _| name == runtime || !name.starts_with(runtime));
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
    if has_runtime {
        let source = child_path(stage, runtime)?;
        let target = child_path(app, runtime)?;
        let next = saved.incoming_runtime.take().ok_or_else(unsafe_path)?;
        if Folder::new(&source, true)?.id != next.id {
            return Err(unsafe_path());
        }
        let previous = stage.join(".previous-runtime");
        let replace = target.try_exists()?;
        if replace {
            saved
                .folders
                .get(runtime)
                .ok_or_else(unsafe_path)?
                .verify(&target)?;
            fs::rename(&target, &previous)?;
        }
        if let Err(error) = fs::rename(&source, &target) {
            if replace {
                let _ = fs::rename(previous, target);
            }
            return Err(error);
        }
        if replace {
            if Folder::new(&previous, true)?.id != saved.folders[runtime].id {
                return Err(unsafe_path());
            }
            fs::remove_dir_all(previous)?;
        }
        saved.folders.insert(runtime.to_owned(), next);
    }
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
    if program(app)?.pending != Some(empty_marker(&app.join(PENDING))?) {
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
    let runtime = Path::new(RUNTIME);
    if let Some(dir) = saved.folders.get(runtime) {
        let path = child_path(app, runtime)?;
        if dir.created && dir.verify(&path).is_ok() {
            fs::remove_dir_all(path)?;
        }
    }
    for name in saved.files.keys().filter(|name| !name.starts_with(runtime)) {
        if let Ok(true) = verified(app, &saved, name) {
            fs::remove_file(child_path(app, name)?)?;
        }
    }
    for (name, dir) in saved.folders.iter().rev() {
        if name.starts_with(runtime) {
            continue;
        }
        if let Ok(path) = child_path(app, name) {
            if dir.created && dir.verify(&path).is_ok() {
                let _ = fs::remove_dir(path);
            }
        }
    }
    Ok(())
}

fn safe_windows_root(path: &str, protected: &[&str]) -> bool {
    let path = path.to_lowercase();
    let Some((drive, rest)) = path.split_once(":\\") else {
        return false;
    };
    if drive.len() != 1
        || !drive.as_bytes()[0].is_ascii_alphabetic()
        || rest.contains([':', '/'])
        || rest
            .split('\\')
            .any(|s| s.is_empty() || s.ends_with([' ', '.']))
    {
        return false;
    }
    let parts: Vec<_> = rest.split('\\').collect();
    if matches!(
        parts[0],
        "windows" | "winnt" | "system volume information" | "$recycle.bin"
    ) || (parts[0] == "users" && parts.len() <= 2)
        || (parts.len() == 1
            && matches!(
                parts[0],
                "program files"
                    | "program files (x86)"
                    | "programdata"
                    | "documents and settings"
                    | "recovery"
                    | "boot"
                    | "perflogs"
            ))
    {
        return false;
    }
    protected.iter().all(|item| {
        let item = item.trim_end_matches('\\').to_lowercase();
        item != path
            && !item.starts_with(&format!("{path}\\"))
            && ![
                "desktop",
                "documents",
                "downloads",
                "pictures",
                "music",
                "videos",
                "appdata",
            ]
            .iter()
            .any(|name| path == format!("{item}\\{name}"))
    })
}

// 范围由安装位置及 App、Data 两份独立目录记录确定，网页不能传入删除目标。
pub(crate) fn removal_root(app: &Path) -> io::Result<PathBuf> {
    let saved = program(app)?;
    let data = data_for_app(app)?;
    let owned = data_folders(&data)?;
    let root = saved.root.path;
    if !saved.app.created
        || !owned.data.created
        || root.parent().is_none()
        || app.join(PENDING).try_exists()?
    {
        return Err(unsafe_path());
    }
    #[cfg(windows)]
    {
        let protected: Vec<_> = [
            "SystemRoot",
            "windir",
            "ProgramFiles",
            "ProgramFiles(x86)",
            "ProgramW6432",
            "ProgramData",
            "USERPROFILE",
            "PUBLIC",
            "LOCALAPPDATA",
            "APPDATA",
            "TEMP",
        ]
        .iter()
        .filter_map(|key| std::env::var(key).ok())
        .collect();
        let protected: Vec<_> = protected.iter().map(String::as_str).collect();
        // 也检查展开后的路径，避免用 PROGRA~1 等短文件名绕过根目录保护。
        let canonical = fs::canonicalize(&root)?;
        let canonical = canonical.to_str().ok_or_else(unsafe_path)?;
        if !safe_windows_root(root.to_str().ok_or_else(unsafe_path)?, &protected)
            || !safe_windows_root(canonical.trim_start_matches(r"\\?\"), &protected)
        {
            return Err(unsafe_path());
        }
    }
    Ok(root)
}

fn start_full_removal(app: &Path) -> io::Result<()> {
    preflight(app)?;
    removal_root(app)?;
    // 先在安装保护内撤下两个入口。锁文件仍被 NSIS 持有，释放后由临时助手收尾。
    fs::remove_file(app.join("TingMo.exe"))?;
    fs::remove_file(app.join("uninstall.exe"))
}

fn finish_removal(app: &Path, full: bool) -> io::Result<()> {
    if app.join("TingMo.exe").try_exists()? || app.join("uninstall.exe").try_exists()? {
        return Err(unsafe_path());
    }
    if full {
        let root = removal_root(app)?;
        // 仅卸载程序会移除后台；该分支不能再被当成完全卸载继续删除资料。
        if !verified(
            app,
            &program(app)?,
            Path::new("backend-dist/tingmo-backend.exe"),
        )? {
            return Err(unsafe_path());
        }
        // WebView2 在维护窗口退出后可能短暂占用缓存。只重试已经确认的同一目录。
        let original = Folder::new(&root, true)?;
        for attempt in 0..=20 {
            original.verify(&root)?;
            match fs::remove_dir_all(&root) {
                Ok(()) => return Ok(()),
                Err(e) if attempt < 20 && matches!(e.raw_os_error(), Some(5 | 32 | 145)) => {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                Err(e) => return Err(e),
            }
        }
    }
    let mut saved = program(app)?;
    // 旧版地址或用户文件可能仍在。保留目录凭据，让下次安装仍能核对这个 App。
    if fs::read_dir(app)?
        .all(|e| e.is_ok_and(|entry| entry.file_name() == PROGRAM || entry.file_name() == LEASE))
    {
        let path = app.join(LEASE);
        if empty_marker(&path).is_ok_and(|current| current == saved.lease) {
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
    Ok(())
}

pub(crate) fn run(args: &[std::ffi::OsString]) -> io::Result<i32> {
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
        (Some("prepare"), [updating, existing]) => {
            let actual = select_install_app(app, updating == "1" || existing == "1")?;
            prepare(&actual, updating == "1")?;
            // 10 通知 NSIS 把后续解压、登记、快捷方式一起切到 TingMo 子目录。
            return Ok(if actual == app { 0 } else { 10 });
        }
        (Some("begin"), [stage]) => begin(app, Path::new(stage)),
        (Some("publish"), [stage, list, ffmpeg, ffprobe]) => publish(
            app,
            Path::new(stage),
            Path::new(list),
            [
                ffmpeg.to_str().ok_or_else(unsafe_path)?,
                ffprobe.to_str().ok_or_else(unsafe_path)?,
            ],
        ),
        (Some("confirm"), []) => confirm(app),
        (Some("preflight"), []) => preflight(app),
        (Some("remove"), [code]) if code == "44" => start_full_removal(app),
        (Some("remove"), [code]) if code == "42" || code == "45" || code == "46" => {
            remove_program(app)
        }
        (Some("finish"), [code])
            if code == "44" || code == "45" || code == "46" || code == "42" =>
        {
            finish_removal(app, code == "44")
        }
        _ => windows_data::run_setup_step(operation.to_str(), app, rest, &exe),
    }?;
    Ok(0)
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
            let temp = std::env::temp_dir();
            #[cfg(unix)]
            let temp = temp.canonicalize().unwrap();
            let base = temp.join(crate::desktop_token().unwrap());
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
            publish(&self.app, &stage, &list, ["", ""]).unwrap();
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
    fn custom_cleanup_uses_saved_metadata_and_preserves_changed_or_unselected_files() {
        use crate::uninstall::{cleanup, parse_inventory, Mode};
        use custom_cleanup::backend;
        let f = Fixture::new();
        f.apply("A");
        let first = f.data.join("logs/first.log");
        let other = f.data.join("logs/second.log");
        let foreign = f.data.join("logs/mine.log");
        for path in [&first, &other, &foreign] {
            fs::write(path, b"sample").unwrap();
        }
        for path in [&first, &other] {
            // 故意给一个不同的旧摘要。自定义清理只核对原文件身份、大小与修改时间。
            register(path, Some(&"0".repeat(64))).unwrap();
        }
        let request = || {
            let bytes = backend(&f.app, None).unwrap();
            let preview = parse_inventory(&bytes).unwrap();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let item = value["cleanup_targets"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["path"] == first.to_str().unwrap())
                .unwrap();
            cleanup(
                &preview,
                Mode::Custom,
                vec![item["id"].as_str().unwrap().into()],
                vec![],
            )
            .unwrap()
        };
        let stale = request();
        fs::write(&first, b"new contents").unwrap();
        let result: crate::uninstall::Cleanup =
            serde_json::from_slice(&backend(&f.app, Some(stale)).unwrap()).unwrap();
        assert!(result.changed && first.exists());
        register(&first, None).unwrap();
        let result: crate::uninstall::Cleanup =
            serde_json::from_slice(&backend(&f.app, Some(request())).unwrap()).unwrap();
        assert!(!result.changed && result.notices.is_empty());
        assert!(!first.exists() && !marker(&first).unwrap().exists());
        assert!(other.exists() && foreign.exists());
    }

    #[test]
    fn custom_cleanup_keeps_last_copies_and_external_files_and_can_remove_keys_alone() {
        use crate::uninstall::{cleanup, parse_inventory, Mode};
        use custom_cleanup::backend;
        use serde_json::{json, Value};
        let f = Fixture::new();
        f.apply("A");
        let config = f.data.join("settings/config.json");
        let job = f.data.join("jobs/0123456789/draft.txt");
        let output = f.data.join("成品/字幕.srt");
        let outside = f.base.join("个人文件.txt");
        let cuda = f
            .data
            .join("cuda-runtime/cu126/site-packages/torch/lib/tool.dll");
        let manifest = f.data.join("cuda-runtime/cu126/manifest.json");
        for path in [&job, &output, &outside, &cuda] {
            directory(path.parent().unwrap()).unwrap();
            fs::write(path, b"sample").unwrap();
        }
        write_json(&config, &json!({"apiKeys":["secret"],"model":"large-v2"})).unwrap();
        let mut member = json!(receipt(&cuda, None).unwrap());
        member.as_object_mut().unwrap().remove("sha256");
        member["crc32"] = json!(123);
        write_json(&manifest, &json!({"files":[member]})).unwrap();
        for path in [&job, &outside, &config, &manifest] {
            let marker = f.data.join(".file-owners").join(owner_name(path).unwrap());
            write_json(&marker, &receipt(path, None).unwrap()).unwrap();
        }
        let out = output.parent().unwrap();
        let (device, file_id) = identity(out).unwrap();
        let record = json!({"folder":{"schema_version":1,"path":out,"device":device,"file_id":file_id},
            "file":receipt(&output, None).unwrap()});
        write_json(
            &f.data
                .join(".output-owners")
                .join(owner_name(&output).unwrap()),
            &record,
        )
        .unwrap();
        let execute = |kinds: &[&str], consent: bool| {
            let raw = backend(&f.app, None).unwrap();
            assert!(!String::from_utf8_lossy(&raw).contains("secret"));
            let preview = parse_inventory(&raw).unwrap();
            assert!(!preview.unresolved.is_empty()); // 越界登记绝不能进入可选名单。
            let value: Value = serde_json::from_slice(&raw).unwrap();
            let selected: Vec<String> = value["cleanup_targets"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| kinds.contains(&item["kind"].as_str().unwrap()))
                .map(|item| item["id"].as_str().unwrap().to_owned())
                .collect();
            assert_eq!(kinds.len(), selected.len());
            let approved = if consent { selected.clone() } else { vec![] };
            let request = cleanup(&preview, Mode::Custom, selected, approved).unwrap();
            let result: crate::uninstall::Cleanup =
                serde_json::from_slice(&backend(&f.app, Some(request)).unwrap()).unwrap();
            assert!(!result.changed && result.notices.is_empty());
        };
        execute(&["jobs", "output", "keys", "runtime"], false);
        assert!(job.exists() && output.exists() && outside.exists());
        assert!(!cuda.exists() && !manifest.exists());
        assert_eq!(
            read_json::<Value>(&config).unwrap(),
            json!({"model":"large-v2"})
        );
        execute(&["jobs", "output"], true);
        assert!(!job.exists() && !output.exists() && config.exists() && outside.exists());
    }

    #[test]
    fn video_digests_come_from_the_bundle_and_foreign_runtime_cannot_be_adopted() {
        let f = Fixture::new();
        prepare(&f.app, false).unwrap();
        let (stage, list) = f.stage("A");
        let extra = "\r\nbin/ffmpeg.exe\r\nbin/ffprobe.exe\r\nbackend-dist/_internal/file";
        File::options()
            .append(true)
            .open(&list)
            .unwrap()
            .write_all(
                &extra
                    .encode_utf16()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        for file in extra.lines().skip(1) {
            directory(stage.join(file).parent().unwrap()).unwrap();
            fs::write(stage.join(file), b"sample").unwrap();
        }
        let foreign = f.app.join(RUNTIME);
        directory(&foreign).unwrap();
        fs::write(foreign.join("private"), b"keep").unwrap();
        assert!(publish(&f.app, &stage, &list, ["", ""]).is_err());
        assert_eq!(fs::read(foreign.join("private")).unwrap(), b"keep");
        fs::rename(f.app.join("backend-dist"), f.base.join("moved")).unwrap();
        publish(&f.app, &stage, &list, [&"1".repeat(64), &"2".repeat(64)]).unwrap();
        let saved = program(&f.app).unwrap();
        assert_eq!(
            saved.files[Path::new("bin/ffmpeg.exe")][0].sha256,
            "1".repeat(64)
        );
        assert_eq!(
            saved.files[Path::new("bin/ffprobe.exe")][0].sha256,
            "2".repeat(64)
        );
    }

    #[test]
    fn new_install_nests_only_for_drive_root_or_foreign_contents() {
        let f = Fixture::new();
        let root = f.app.parent().unwrap();
        assert_eq!(select_install_app(&f.app, false).unwrap(), f.app);
        directory(root).unwrap();
        assert_eq!(select_install_app(&f.app, false).unwrap(), f.app);
        fs::write(root.join("私人资料"), b"original").unwrap();
        let nested = root.join("TingMo/App");
        assert_eq!(select_install_app(&f.app, false).unwrap(), nested);
        assert_eq!(select_install_app(&f.app, true).unwrap(), f.app);
        prepare(&nested, false).unwrap();
        assert_eq!(select_install_app(&nested, false).unwrap(), nested);
        assert_eq!(fs::read(root.join("私人资料")).unwrap(), b"original");
        let drive = root.ancestors().last().unwrap();
        assert_eq!(
            select_install_app(&drive.join("App"), false).unwrap(),
            drive.join("TingMo/App")
        );
        let other = Fixture::new();
        other.apply("A");
        assert_eq!(select_install_app(&other.app, false).unwrap(), other.app);
        remove_program(&other.app).unwrap();
        finish_removal(&other.app, false).unwrap();
        assert_eq!(select_install_app(&other.app, false).unwrap(), other.app);
    }

    #[test]
    fn full_removal_after_install_in_a_private_tingmo_folder_keeps_originals() {
        let mut f = Fixture::new();
        let private = f.base.join("TingMo");
        directory(&private).unwrap();
        let requested = private.join("App");
        assert_eq!(select_install_app(&requested, false).unwrap(), requested);
        let original = private.join("私人资料.txt");
        fs::write(&original, b"keep").unwrap();
        let nested = private.join("TingMo");
        f.app = select_install_app(&requested, false).unwrap();
        assert_eq!(f.app, nested.join("App"));
        f.data = nested.join("Data");
        f.apply("A");
        assert_eq!(select_install_app(&f.app, false).unwrap(), f.app);
        assert_eq!(removal_root(&f.app).unwrap(), nested);
        start_full_removal(&f.app).unwrap();
        finish_removal(&f.app, true).unwrap();
        assert!(!nested.exists());
        assert_eq!(fs::read(original).unwrap(), b"keep");
    }

    #[test]
    fn automatic_tingmo_subfolder_cannot_claim_a_second_private_folder() {
        let f = Fixture::new();
        let root = f.app.parent().unwrap();
        let nested = root.join("TingMo");
        directory(&nested.join("个人文稿")).unwrap();
        let actual = select_install_app(&f.app, false).unwrap();
        assert_eq!(actual, nested.join("App"));
        assert!(prepare(&actual, false).is_err());
        assert!(!actual.exists() && !nested.join("Data").exists());
        assert!(nested.join("个人文稿").is_dir());
    }

    #[test]
    fn full_removal_only_accepts_a_dedicated_non_system_location() {
        for path in [
            r"C:\",
            r"d:\",
            r"C:\WINDOWS",
            r"C:\Windows\system32",
            r"D:\Users",
            r"C:\Users\andy",
            r"C:\Program Files",
            r"C:\Program Files (x86)",
            r"C:\ProgramData",
            r"F:\My Home",
            r"F:\My Home\Documents",
            r"C:\TingMo\..",
            r"\\server\share\TingMo",
            r"C:relative",
            r"C:\Users. ",
            r"\\?\C:\Windows",
        ] {
            assert!(!safe_windows_root(path, &[r"F:\My Home"]), "{path}");
        }
        for path in [
            r"G:\TingMo",
            r"D:\视频 工具\听墨",
            r"C:\Users\andy\AppData\Local\TingMo",
            r"C:\Program Files\TingMo",
            r"F:\My Home\Documents\TingMo",
        ] {
            assert!(safe_windows_root(path, &[r"F:\My Home"]), "{path}");
        }
    }

    #[test]
    fn full_removal_clears_the_confirmed_root_only_including_precreated_folders() {
        let f = Fixture::new();
        let root = f.app.parent().unwrap();
        directory(root).unwrap();
        f.apply("A");
        let outside = f.base.join("外部成品.txt");
        fs::write(&outside, b"keep").unwrap();
        fs::write(f.data.join("jobs/未保存稿.txt"), b"remove").unwrap();
        fs::write(root.join("自放文件"), b"also remove").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("shortcut")).unwrap();
        assert!(finish_removal(&f.app, true).is_err());
        assert_eq!(removal_root(&f.app).unwrap(), root);
        start_full_removal(&f.app).unwrap();
        finish_removal(&f.app, true).unwrap();
        assert!(!root.exists());
        assert_eq!(fs::read(outside).unwrap(), b"keep");
    }

    #[test]
    fn runtime_tree_is_published_as_a_unit_without_hashing_installed_files() {
        let f = Fixture::new();
        for version in ["A", "B"] {
            prepare(&f.app, version == "B").unwrap();
            let (stage, list) = f.stage(version);
            let mut names = File::options().append(true).open(&list).unwrap();
            for i in 0..40 {
                let name = format!("backend-dist/_internal/torch/lib/{version}-{i}.dll");
                let path = stage.join(&name);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, version).unwrap();
                names
                    .write_all(
                        &format!("\r\n{name}")
                            .encode_utf16()
                            .flat_map(u16::to_le_bytes)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
            }
            drop(names);
            publish(&f.app, &stage, &list, ["", ""]).unwrap();
            confirm(&f.app).unwrap();
            fs::remove_file(f.app.join(PENDING)).unwrap();
            let saved = program(&f.app).unwrap();
            assert_eq!(saved.files.len(), 4);
            assert!(saved.files.values().flatten().all(|f| f.sha256.is_empty()));
            assert!(f
                .app
                .join(format!("backend-dist/_internal/torch/lib/{version}-39.dll"))
                .is_file());
        }
        assert!(!f
            .app
            .join("backend-dist/_internal/torch/lib/A-39.dll")
            .exists());
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, false).unwrap();
        assert!(!f.app.exists() && f.data.exists());
    }

    #[test]
    fn legacy_program_digests_are_not_reread_by_preflight_or_uninstall() {
        let f = Fixture::new();
        f.apply("A");
        let mut legacy = program(&f.app).unwrap();
        for file in legacy.files.values_mut().flatten() {
            file.sha256 = "0".repeat(64);
        }
        write_json(&f.app.join(PROGRAM), &legacy).unwrap();
        preflight(&f.app).unwrap();
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, false).unwrap();
        assert!(!f.app.exists());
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
        finish_removal(&f.app, false).unwrap();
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
        publish(&f.app, &stage, &list, ["", ""]).unwrap();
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
        assert!(publish(&f.app, &stage, &list, ["", ""]).is_err());
        assert_eq!(fs::read(f.app.join("TingMo.exe")).unwrap(), b"A");
        f.apply("B");
        let original = f.app.join("bin/程序.dll");
        let different = f.base.join("another");
        fs::write(&different, b"B").unwrap();
        fs::rename(&different, &original).unwrap();
        let (stage, list) = f.stage("C");
        assert!(publish(&f.app, &stage, &list, ["", ""]).is_err());
        assert_eq!(fs::read(&original).unwrap(), b"B");
        assert_eq!(fs::read(f.app.join("TingMo.exe")).unwrap(), b"B");
    }

    #[test]
    fn unmodified_program_and_empty_private_roots_can_be_removed() {
        let f = Fixture::new();
        f.apply("A");
        start_full_removal(&f.app).unwrap();
        finish_removal(&f.app, true).unwrap();
        assert!(!f.app.parent().unwrap().exists());
    }

    #[test]
    fn program_only_preserves_the_empty_data_tree_for_reinstallation() {
        let f = Fixture::new();
        f.apply("A");
        let marker = receipt(&f.data.join(DATA), None).unwrap();
        remove_program(&f.app).unwrap();
        assert!(finish_removal(&f.app, true).is_err());
        finish_removal(&f.app, false).unwrap();
        assert!(!f.app.exists());
        assert!(f.data.join("settings").is_dir());
        f.apply("A");
        assert_eq!(receipt(&f.data.join(DATA), None).unwrap(), marker);
        let logs = f.data.join("logs");
        fs::rename(&logs, f.base.join("previous")).unwrap();
        fs::create_dir(&logs).unwrap();
        remove_program(&f.app).unwrap();
        finish_removal(&f.app, false).unwrap();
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
