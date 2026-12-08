use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Component, Path, PathBuf},
    time::SystemTime,
};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ProcessCheck {
    Busy,
    Unknown,
}

pub(crate) fn require_no_other_processes(
    listing: &[u8],
    panel_pid: u32,
) -> Result<(), ProcessCheck> {
    let listing = String::from_utf8_lossy(listing);
    let mut seen_panel = false;
    for row in listing.trim_start_matches('\u{feff}').lines() {
        let mut fields = row.trim().split('"');
        if fields.next() != Some("") {
            continue;
        }
        let image = fields.next().unwrap_or_default();
        let panel = image.eq_ignore_ascii_case("TingMo.exe");
        if !panel
            && !image.eq_ignore_ascii_case("video-subber-desktop.exe")
            && !image.eq_ignore_ascii_case("tingmo-backend.exe")
        {
            continue;
        }
        if fields.next() != Some(",") {
            return Err(ProcessCheck::Unknown);
        }
        let pid = fields
            .next()
            .and_then(|field| field.parse::<u32>().ok())
            .ok_or(ProcessCheck::Unknown)?;
        if panel && pid == panel_pid {
            seen_panel = true
        } else {
            return Err(ProcessCheck::Busy);
        }
    }
    seen_panel.then_some(()).ok_or(ProcessCheck::Unknown)
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub(crate) struct Inventory {
    schema_version: u32,
    pub(crate) current_output: Option<PathBuf>,
    pub(crate) output_dirs: Vec<PathBuf>,
    protected_cache_paths: Vec<PathBuf>,
    pub(crate) unresolved: Vec<Notice>,
    cleanup_targets: Vec<Target>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub(crate) struct Notice {
    path: PathBuf,
    reason: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Models,
    Jobs,
    Settings,
    License,
    Output,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
struct Target {
    kind: Kind,
    path: PathBuf,
}

pub(crate) fn parse_inventory(raw: &[u8]) -> Result<Inventory, String> {
    // A missing current_output is different from an explicit null.
    let data: serde_json::Value =
        serde_json::from_slice(raw).map_err(|_| "卸载清单格式不正确。")?;
    if data
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        != Some(1)
        || data.get("current_output").is_none()
    {
        return Err("卸载清单版本或字段不完整。".into());
    }
    let inventory: Inventory =
        serde_json::from_slice(raw).map_err(|_| "卸载清单字段格式不正确。")?;
    if inventory
        .current_output
        .iter()
        .chain(&inventory.protected_cache_paths)
        .any(|path| !normal_absolute(path))
    {
        return Err("无法确认现有成品或任务缓存的实际位置。".into());
    }
    if inventory
        .cleanup_targets
        .iter()
        .any(|t| t.kind == Kind::Output)
    {
        return Err("卸载清单混入了未经确认的成品。".into());
    }
    Ok(inventory)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Plan {
    pub(crate) output_dirs: Vec<PathBuf>,
    #[serde(skip)]
    targets: Vec<VerifiedTarget>,
    pub(crate) notices: Vec<Notice>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VerifiedTarget {
    target: Target,
    created: Option<SystemTime>,
}

impl Plan {
    #[cfg(windows)]
    pub(crate) fn reviewed_paths(&self) -> impl Iterator<Item = &Path> {
        self.targets
            .iter()
            .map(|target| target.target.path.as_path())
            .chain(self.notices.iter().map(|notice| notice.path.as_path()))
    }
}

pub(crate) struct Locations {
    pub(crate) install: PathBuf,
    pub(crate) home: PathBuf,
    pub(crate) appdata: PathBuf,
    pub(crate) protected_roots: Vec<PathBuf>,
    pub(crate) protected_trees: Vec<PathBuf>,
}

pub(crate) fn plan(inventory: &Inventory, locations: &Locations) -> Plan {
    let mut plan = Plan {
        output_dirs: Vec::new(),
        targets: Vec::new(),
        notices: inventory.unresolved.clone(),
    };
    for path in &inventory.protected_cache_paths {
        plan.notices
            .push(notice(path, "这里留有成品副本，已列为保留位置。"));
    }
    for target in
        inventory
            .cleanup_targets
            .iter()
            .cloned()
            .chain(inventory.output_dirs.iter().cloned().map(|path| Target {
                kind: Kind::Output,
                path,
            }))
    {
        let path = &target.path;
        let reason = if !has_expected_name(&target, locations) {
            Some("无法确认这是听墨专用的位置。")
        } else if forbidden(&target, locations) {
            Some("这是安装、用户或系统目录，不能整删。")
        } else if inventory
            .protected_cache_paths
            .iter()
            .any(|saved| overlaps(path, saved))
        {
            Some("目录中或上层有需要保留的成品副本。")
        } else if inventory
            .unresolved
            .iter()
            .any(|item| normal_absolute(&item.path) && overlaps(path, &item.path))
        {
            Some("目录中有尚无法核实的位置。")
        } else if target.kind != Kind::Output
            && inventory
                .current_output
                .iter()
                .chain(&inventory.output_dirs)
                .any(|output| overlaps(path, output))
        {
            Some("此路径与成品目录重叠。")
        } else if target.kind == Kind::Output
            && inventory
                .output_dirs
                .iter()
                .any(|other| !same_path(other, path) && overlaps(path, other))
        {
            Some("此路径与另一个成品目录重叠。")
        } else {
            None
        };
        if let Some(reason) = reason {
            plan.notices.push(notice(path, reason));
            continue;
        }
        let metadata = match inspect(&target, locations) {
            Ok(metadata) => metadata,
            Err(reason) => {
                plan.notices.push(notice(path, &reason));
                continue;
            }
        };
        if plan
            .targets
            .iter()
            .any(|item| same_path(&item.target.path, path))
        {
            continue;
        }
        if target.kind == Kind::Output {
            plan.output_dirs.push(path.clone());
        }
        plan.targets.push(VerifiedTarget {
            target,
            created: metadata.created().ok(),
        });
    }
    plan
}

pub(crate) fn cleanup(
    plan: &Plan,
    delete_outputs: bool,
    delete_settings: bool,
    locations: &Locations,
) -> Vec<Notice> {
    let mut notices = plan.notices.clone();
    for verified in &plan.targets {
        let target = &verified.target;
        if (target.kind == Kind::Output && !delete_outputs)
            || (is_personal_config(target) && !delete_settings)
        {
            continue;
        }
        let result = inspect(target, locations).and_then(|metadata| {
            if verified.created.is_some() && metadata.created().ok() != verified.created {
                return Err("该位置在核对后发生变化。".into());
            }
            if metadata.is_dir() {
                fs::remove_dir_all(&target.path)
            } else {
                fs::remove_file(&target.path)
            }
            .map_err(|err| format!("删除未完成（{err}）。"))
        });
        if let Err(reason) = result {
            notices.push(notice(&target.path, &reason));
        }
    }
    notices
}

fn notice(path: &Path, reason: &str) -> Notice {
    Notice {
        path: path.to_path_buf(),
        reason: reason.to_string(),
    }
}

fn is_personal_config(target: &Target) -> bool {
    target.kind == Kind::Settings
        && target
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("config.json"))
}

fn is_install_config(target: &Target, locations: &Locations) -> bool {
    is_personal_config(target) && same_path(&target.path, &locations.install.join("config.json"))
}

fn has_expected_name(target: &Target, locations: &Locations) -> bool {
    let path = &target.path;
    if !normal_absolute(path) {
        return false;
    }
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let Some(parent) = path.parent() else {
        return false;
    };
    let folder = parent
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    match target.kind {
        Kind::Models => {
            (folder == "models" && ["whisper", "qwen_asr", "qwen_fa", "sensevoice"].contains(&name))
                || (folder == "cuda-runtime" && cuda_runtime_name(name))
        }
        Kind::Jobs => folder == "jobs",
        Kind::Settings => {
            is_install_config(target, locations)
                || ((is_personal_config(target) || name == "data-paths.json")
                    && [".tingmo", ".video-subber"]
                        .iter()
                        .any(|dir| same_path(parent, &locations.home.join(dir))))
        }
        Kind::License => {
            name == "license.json"
                && ["TingMo", "VideoSubber"]
                    .iter()
                    .any(|dir| same_path(parent, &locations.appdata.join(dir)))
        }
        Kind::Output => ["成品", "听墨成品"].contains(&name),
    }
}

fn cuda_runtime_name(name: &str) -> bool {
    let name = name.strip_prefix(".installing-").unwrap_or(name);
    let mut fields = name.split('-');
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|ch| ch.is_ascii_digit());
    let python = fields
        .next()
        .and_then(|p| p.strip_prefix("py"))
        .is_some_and(digits);
    let torch = fields
        .next()
        .and_then(|p| p.strip_prefix("torch"))
        .and_then(|p| p.split_once('.'))
        .is_some_and(|(major, minor)| digits(major) && digits(minor));
    let cuda = fields
        .next()
        .and_then(|p| p.strip_prefix("cu"))
        .is_some_and(digits);
    python && torch && cuda && fields.next().is_none()
}

fn normal_absolute(path: &Path) -> bool {
    if !path.is_absolute() || path.parent().is_none() {
        return false;
    }
    #[cfg(windows)]
    if !matches!(path.components().next(), Some(Component::Prefix(prefix))
        if matches!(prefix.kind(), std::path::Prefix::Disk(_) | std::path::Prefix::UNC(_, _)))
    {
        return false;
    }
    path.components().all(|part| match part {
        Component::CurDir | Component::ParentDir => false,
        Component::Normal(name) if cfg!(windows) => name.to_str().is_some_and(|name| {
            !name.contains(':')
                && !name.ends_with(['.', ' '])
                && !name.chars().any(char::is_control)
        }),
        _ => true,
    })
}

fn path_key(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let path = path.to_string_lossy().replace('/', "\\");
        if let Some(relative) = path.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{relative}").to_lowercase());
        }
        PathBuf::from(path.strip_prefix(r"\\?\").unwrap_or(&path).to_lowercase())
    }
    #[cfg(not(windows))]
    path.to_path_buf()
}

fn same_path(left: &Path, right: &Path) -> bool {
    path_key(left) == path_key(right)
}
fn inside(child: &Path, parent: &Path) -> bool {
    path_key(child).starts_with(path_key(parent))
}
fn overlaps(left: &Path, right: &Path) -> bool {
    inside(left, right) || inside(right, left)
}

fn forbidden(target: &Target, locations: &Locations) -> bool {
    let path = &target.path;
    (overlaps(path, &locations.install) && !is_install_config(target, locations))
        || inside(&locations.home, path)
        || inside(&locations.appdata, path)
        || locations
            .protected_roots
            .iter()
            .any(|root| inside(root, path))
        || locations
            .protected_trees
            .iter()
            .any(|root| overlaps(root, path))
}

fn redirect(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    metadata.file_type().is_symlink()
}

fn inspect(target: &Target, locations: &Locations) -> Result<fs::Metadata, String> {
    let path = &target.path;
    for ancestor in path.ancestors() {
        if ancestor.parent().is_none() {
            break;
        }
        let metadata =
            fs::symlink_metadata(ancestor).map_err(|err| format!("位置不可用（{err}）。"))?;
        if redirect(&metadata) {
            return Err("路径包含指向其他位置的链接。".into());
        }
    }
    let actual = fs::canonicalize(path).map_err(|err| format!("无法核对实际位置（{err}）。"))?;
    if !same_path(&actual, path) || forbidden(target, locations) {
        return Err("实际位置与清单不一致，或涉及受保护目录。".into());
    }
    let metadata = fs::symlink_metadata(path).map_err(|err| format!("无法读取位置（{err}）。"))?;
    let needs_directory = matches!(target.kind, Kind::Models | Kind::Jobs | Kind::Output);
    if redirect(&metadata)
        || (needs_directory && !metadata.is_dir())
        || (!needs_directory && !metadata.is_file())
    {
        return Err("文件类型与清单不一致。".into());
    }
    Ok(metadata)
}

pub(crate) fn feedback_email(value: &'static str) -> Option<&'static str> {
    let (local, domain) = value.split_once('@')?;
    if local.is_empty()
        || local.starts_with('.')
        || local.ends_with('.')
        || local.contains("..")
        || !local
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || b"._+-".contains(&ch))
        || !domain.contains('.')
        || domain.split('.').any(|part| {
            part.is_empty()
                || part.starts_with('-')
                || part.ends_with('-')
                || !part
                    .bytes()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == b'-')
        })
    {
        return None;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            let base = path_key(&std::env::temp_dir().canonicalize().unwrap());
            let dir = base.join(format!(
                "tingmo-uninstall-{}",
                crate::desktop_token().unwrap()
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn file(&self, suffix: &str) -> PathBuf {
            let path = self.0.join(suffix);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, b"isolated user data").unwrap();
            path
        }

        fn locations(&self) -> Locations {
            Locations {
                install: self.0.join("TingMo"),
                home: self.0.join("fake-home"),
                appdata: self.0.join("fake-appdata"),
                protected_roots: vec![self.0.join("fake-home/Videos")],
                protected_trees: vec![self.0.join("fake-system")],
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn cancel_or_residual_backend_leaves_uninstall_data_untouched() {
        let fixture = Fixture::new();
        let locations = fixture.locations();
        let settings = fixture.file("fake-home/.tingmo/data-paths.json");
        let original = fs::read(&settings).unwrap();
        let inventory = Inventory {
            schema_version: 1,
            current_output: None,
            output_dirs: vec![],
            protected_cache_paths: vec![],
            unresolved: vec![],
            cleanup_targets: vec![Target {
                kind: Kind::Settings,
                path: settings.clone(),
            }],
        };
        let preview = plan(&inventory, &locations);
        let only_panel = b"\"TingMo.exe\",\"17\",\"Console\",\"1\"\r\n";
        assert_eq!(fs::read(&settings).unwrap(), original);
        for listing in [
            &b"\"TingMo.exe\",\"17\"\r\n\"tingmo-backend.exe\",\"81\"\r\n"[..],
            &b"\"TingMo.exe\",\"17\"\r\n\"video-subber-desktop.exe\",\"82\"\r\n"[..],
            &b"\"TingMo.exe\",\"17\"\r\n\"TingMo.exe\",\"83\"\r\n"[..],
        ] {
            let result = require_no_other_processes(listing, 17)
                .map(|_| cleanup(&preview, false, false, &locations));
            assert_eq!(result, Err(ProcessCheck::Busy));
            assert_eq!(fs::read(&settings).unwrap(), original);
        }
        let unavailable = require_no_other_processes(b"query failed", 17)
            .map(|_| cleanup(&preview, false, false, &locations));
        assert_eq!(unavailable, Err(ProcessCheck::Unknown));
        assert_eq!(fs::read(&settings).unwrap(), original);
        let result = require_no_other_processes(only_panel, 17)
            .map(|_| cleanup(&preview, false, false, &locations));
        assert_eq!(result, Ok(vec![]));
        assert!(!settings.exists());
    }

    #[test]
    fn incomplete_or_wrong_version_inventory_cannot_authorize_cleanup() {
        assert!(parse_inventory(br#"{"schema_version":1}"#).is_err());
        assert!(parse_inventory(br#"{"schema_version":2,"current_output":null,"output_dirs":[],"protected_cache_paths":[],"unresolved":[],"cleanup_targets":[]}"#).is_err());
        assert!(parse_inventory(br#"{"schema_version":1,"current_output":null,"output_dirs":[],"protected_cache_paths":[],"unresolved":[],"cleanup_targets":[]}"#).is_ok());
    }

    #[test]
    fn windows_uninstall_without_settings_consent_preserves_config() {
        for delete_outputs in [false, true] {
            let fixture = Fixture::new();
            let locations = fixture.locations();
            let settings = fixture.file("fake-home/.tingmo/config.json");
            let legacy = fixture.file("fake-home/.video-subber/config.json");
            let installed = fixture.file("TingMo/config.json");
            let output = fixture.file("TingMo-data/成品/video.mp4");
            let data = serde_json::to_vec(&json!({
                "schema_version": 1,
                "current_output": output.parent(),
                "output_dirs": [output.parent()],
                "protected_cache_paths": [],
                "unresolved": [],
                "cleanup_targets": [
                    {"kind":"settings", "path":settings},
                    {"kind":"settings", "path":legacy},
                    {"kind":"settings", "path":installed}
                ]
            }))
            .unwrap();
            let inventory = parse_inventory(&data).unwrap();
            let pending = plan(&inventory, &locations);
            assert!(cleanup(&pending, delete_outputs, false, &locations).is_empty());
            for config in [&settings, &legacy, &installed] {
                assert_eq!(
                    fs::read(config).expect("未勾选个人设置却删除了配置"),
                    b"isolated user data"
                );
            }
            assert_eq!(output.is_file(), !delete_outputs);
            if !delete_outputs {
                assert!(cleanup(&pending, false, true, &locations).is_empty());
                assert!(!settings.exists());
                assert!(!legacy.exists());
                assert!(!installed.exists());
                assert!(output.is_file());
            }
        }
    }

    #[test]
    fn cancel_and_default_preserve_outputs_and_unique_cache_copies() {
        let fixture = Fixture::new();
        let locations = fixture.locations();
        let output = fixture.file("TingMo-data/成品/视频.mp4");
        let keep = fixture.file("TingMo-data/jobs/deadbeef00/唯一副本.srt");
        let remove = fixture.file("TingMo-data/jobs/deadbeef01/cache/sample.bin");
        let model = fixture.file("TingMo-data/models/whisper/weights.bin");
        let cuda =
            fixture.file("TingMo-data/cuda-runtime/.installing-py312-torch2.8-cu126/data.dll");
        let settings = fixture.file("fake-home/.tingmo/config.json");
        let license = fixture.file("fake-appdata/VideoSubber/license.json");
        let personal = fixture.file("fake-home/Videos/config.json");
        let owned = output.parent().unwrap();
        let data = serde_json::to_vec(&json!({
            "schema_version":1, "current_output":owned, "output_dirs":[owned],
            "protected_cache_paths":[keep.parent().unwrap()], "unresolved":[], "cleanup_targets":[
                {"kind":"jobs", "path":keep.parent().unwrap()},
                {"kind":"jobs", "path":remove.parent().unwrap().parent().unwrap()},
                {"kind":"models", "path":model.parent().unwrap()},
                {"kind":"models", "path":cuda.parent().unwrap()},
                {"kind":"settings", "path":settings},
                {"kind":"settings", "path":personal},
                {"kind":"license", "path":license}
            ]
        }))
        .unwrap();
        let inventory = parse_inventory(&data).unwrap();
        let pending = plan(&inventory, &locations);
        assert_eq!(pending.output_dirs, [owned]);
        for file in [
            &keep, &remove, &output, &model, &cuda, &settings, &license, &personal,
        ] {
            assert!(file.is_file());
        }
        let notices = cleanup(&pending, false, false, &locations);
        for file in [&keep, &output, &personal, &settings] {
            assert!(file.is_file());
        }
        for file in [&remove, &model, &cuda, &license] {
            assert!(!file.exists());
        }
        assert!(notices
            .iter()
            .any(|item| item.path == keep.parent().unwrap()));
        assert!(notices.iter().any(|item| item.path == personal));
    }

    #[test]
    fn opt_in_deletes_the_listed_folder_and_leaves_other_paths() {
        let fixture = Fixture::new();
        let locations = fixture.locations();
        let personal_copy = fixture.file("外部/听墨成品/原片/父样本.mp4");
        let other = fixture.file("外部/同级个人目录/私人.mp4");
        let unknown = fixture.file("fake-system/听墨成品/不能删.txt");
        let output = personal_copy.parent().unwrap().parent().unwrap();
        let inventory = Inventory {
            schema_version: 1,
            current_output: Some(output.to_path_buf()),
            output_dirs: vec![
                output.to_path_buf(),
                other.parent().unwrap().into(),
                unknown.parent().unwrap().into(),
            ],
            protected_cache_paths: Vec::new(),
            unresolved: Vec::new(),
            cleanup_targets: Vec::new(),
        };
        let pending = plan(&inventory, &locations);
        assert_eq!(pending.output_dirs, [output]);
        assert_eq!(cleanup(&pending, true, false, &locations).len(), 2);
        assert!(!output.exists());
        assert!(other.exists());
        assert!(unknown.exists());
    }

    #[cfg(unix)]
    #[test]
    fn replaced_path_is_reported_without_following_its_link() {
        let fixture = Fixture::new();
        let location = fixture.locations();
        let work = fixture.file("parent/听墨成品/sample.srt");
        let protected = fixture.file("personal/family.mp4");
        let output = work.parent().unwrap().to_path_buf();
        let inventory = Inventory {
            schema_version: 1,
            current_output: Some(output.clone()),
            output_dirs: vec![output.clone()],
            protected_cache_paths: Vec::new(),
            unresolved: Vec::new(),
            cleanup_targets: Vec::new(),
        };
        let before = plan(&inventory, &location);
        let kept = fixture.0.join("kept");
        fs::rename(&output, &kept).unwrap();
        std::os::unix::fs::symlink(protected.parent().unwrap(), &output).unwrap();
        let after = cleanup(&before, true, false, &location);
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].path, output);
        assert!(protected.is_file());
        assert!(kept.join("sample.srt").is_file());
    }

    #[test]
    fn feedback_is_only_clickable_for_a_valid_address() {
        assert_eq!(feedback_email(""), None);
        assert_eq!(
            feedback_email("team+test@example.invalid"),
            Some("team+test@example.invalid")
        );
        for address in [
            "mailto:team@example.invalid",
            "x@example.invalid?cc=y",
            "x@example..invalid",
            "a@x.invalid\r\n",
        ] {
            assert_eq!(feedback_email(address), None);
        }
    }
}
