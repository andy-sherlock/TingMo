use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    path::{Component, Path, PathBuf},
};

// 只对可能属于本次安装的进程打开查询句柄。维护窗口自己也叫 TingMo.exe。
pub(crate) fn process_target(install: &Path, name: &str, pid: u32, panel: u32) -> Option<PathBuf> {
    if pid == panel {
        return None;
    }
    if name.eq_ignore_ascii_case("tingmo-backend.exe") {
        Some(install.join("backend-dist").join("tingmo-backend.exe"))
    } else if name.eq_ignore_ascii_case("TingMo.exe")
        || name.eq_ignore_ascii_case("video-subber-desktop.exe")
    {
        Some(install.join(name))
    } else {
        None
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Inventory {
    schema_version: u32,
    pub(crate) ready: bool,
    pub(crate) data_root: PathBuf,
    snapshot: String,
    pub(crate) unresolved: Vec<Notice>,
    pub(crate) cleanup_targets: Vec<Target>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Notice {
    pub(crate) path: PathBuf,
    pub(crate) reason: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Models,
    Runtime,
    Jobs,
    Projects,
    Settings,
    Keys,
    License,
    Logs,
    Updates,
    Temp,
    Records,
    Webview,
    Output,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Target {
    id: String,
    kind: Kind,
    path: PathBuf,
    size: u64,
    risks: Vec<Risk>,
}

// 本项只由本机维护面板追加。后台只接收原有的逐项文件编号。
pub(crate) const WEBVIEW_SELECTION: &str = "window-profile";

impl Target {
    pub(crate) fn webview(path: PathBuf) -> Self {
        Self {
            id: WEBVIEW_SELECTION.into(),
            kind: Kind::Webview,
            path,
            size: 0,
            risks: vec![],
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Risk {
    path: PathBuf,
    peer: Option<String>,
    #[serde(default)]
    uncertain: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Mode {
    Full,
    Custom,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cleanup {
    #[serde(default)]
    pub(crate) cancelled: bool,
    pub(crate) changed: bool,
    pub(crate) notices: Vec<Notice>,
}

pub(crate) fn full_removal_text(root: &Path) -> String {
    format!(
        "确定要永久删除这个文件夹和里面的所有内容吗？\n\n{}\n\n包括程序、模型、任务、设置、激活信息、未保存的文稿、成品和你自己放进去的文件。删除后无法恢复。\n\n桌面和开始菜单里的听墨快捷方式也会移除。需要保留文件，请点“取消”，先把它们移到上面这个文件夹之外。",
        root.display()
    )
}

fn digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|ch| ch.is_ascii_hexdigit())
}

pub(crate) fn parse_inventory(raw: &[u8]) -> Result<Inventory, String> {
    let inventory: Inventory =
        serde_json::from_slice(raw).map_err(|_| "无法核对资料清单的版本和字段。")?;
    let root = &inventory.data_root;
    let targets = &inventory.cleanup_targets;
    let ids: BTreeSet<_> = targets.iter().map(|item| &item.id).collect();
    let confined = |path: &Path| normal_absolute(path) && path != root && path.starts_with(root);
    if inventory.schema_version != 2
        || !normal_absolute(root)
        || !root.ends_with("Data")
        || (inventory.ready && !digest(&inventory.snapshot))
        || (!inventory.ready && (!targets.is_empty() || !inventory.snapshot.is_empty()))
        || ids.len() != targets.len()
        || targets.iter().any(|item| {
            matches!(item.kind, Kind::Webview)
                || !digest(&item.id)
                || !confined(&item.path)
                || item.risks.iter().any(|risk| {
                    !confined(&risk.path)
                        || !risk.path.starts_with(&item.path)
                        || risk
                            .peer
                            .as_ref()
                            .is_some_and(|peer| peer == &item.id || !ids.contains(peer))
                })
                || (matches!(item.kind, Kind::Output) && item.risks.is_empty())
        })
    {
        return Err("资料清单不完整或包含无效位置。".into());
    }
    Ok(inventory)
}

// 只把本次预览已核实的编号和后端摘要送入管道。页面不能指定路径、摘要或额外清理范围。
pub(crate) fn cleanup(
    inventory: &Inventory,
    mode: Mode,
    selected: Vec<String>,
    consent: Vec<String>,
) -> Result<Vec<u8>, String> {
    if !inventory.ready {
        return Err("请先完成资料核对。".into());
    }
    let ids: BTreeSet<_> = selected.iter().collect();
    let approved: BTreeSet<_> = consent.iter().collect();
    let known: BTreeSet<_> = inventory
        .cleanup_targets
        .iter()
        .map(|item| &item.id)
        .collect();
    let risks = inventory
        .cleanup_targets
        .iter()
        .filter(|item| {
            ids.contains(&item.id)
                && item
                    .risks
                    .iter()
                    .any(|risk| risk.peer.as_ref().is_none_or(|peer| ids.contains(peer)))
        })
        .map(|item| &item.id)
        .collect::<BTreeSet<_>>();
    if ids.len() != selected.len()
        || approved.len() != consent.len()
        || !ids.is_subset(&known)
        || !approved.is_subset(&risks)
        || (mode == Mode::Full && !ids.is_empty())
        || (mode == Mode::Custom && ids.is_empty())
    {
        return Err("选择与资料清单不符，请重新查看。".into());
    }
    serde_json::to_vec(&serde_json::json!({
        "snapshot": inventory.snapshot, "mode": mode, "selected": selected, "consent": consent,
    }))
    .map_err(|_| "无法读取选择。".into())
}

// 浏览器资料等窗口关闭后再处理。其选择不能成为后台的文件编号或最后副本授权。
pub(crate) fn cleanup_request(
    inventory: &Inventory,
    mode: Mode,
    mut selected: Vec<String>,
    consent: Vec<String>,
    verified_webview: impl FnOnce() -> bool,
) -> Result<(Option<Vec<u8>>, bool), String> {
    let webview = selected.iter().position(|id| id == WEBVIEW_SELECTION);
    if let Some(index) = webview {
        if !inventory.ready || mode != Mode::Custom || !verified_webview() {
            return Err("窗口目录与清单不符，请重新核对。".into());
        }
        selected.remove(index);
        if selected.is_empty() && consent.is_empty() {
            return Ok((None, true));
        }
    }
    let request = cleanup(inventory, mode, selected, consent)?;
    Ok((Some(request), webview.is_some()))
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

#[cfg(test)]
mod review_checks {
    use super::*;

    #[test]
    fn retired_directory_inventory_cannot_authorize_cleanup() {
        let legacy = br#"{"schema_version":1,"current_output":null,"output_dirs":[],"protected_cache_paths":[],"unresolved":[],"cleanup_targets":[]}"#;
        assert!(parse_inventory(legacy).is_err());
    }
}

#[cfg(test)]
mod panel_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn confirmation_shows_the_whole_installation_path_and_irreversible_scope() {
        let path = format!(r"G:\{}\TingMo", "长目录".repeat(60));
        let text = full_removal_text(Path::new(&path));
        assert!(text.contains(&path));
        for warning in ["无法恢复", "未保存", "自己放进去的文件", "取消"] {
            assert!(text.contains(warning));
        }
    }

    #[test]
    fn native_process_query_only_checks_the_current_installation_and_skips_panel() {
        let install = Path::new("TingMo/App");
        assert_eq!(process_target(install, "TingMo.exe", 17, 17), None);
        assert_eq!(process_target(install, "other.exe", 18, 17), None);
        assert_eq!(
            process_target(install, "TingMo.exe", 18, 17),
            Some(install.join("TingMo.exe"))
        );
        assert_eq!(
            process_target(install, "video-subber-desktop.exe", 19, 17),
            Some(install.join("video-subber-desktop.exe"))
        );
        assert_eq!(
            process_target(install, "TINGMO-BACKEND.EXE", 20, 17),
            Some(install.join("backend-dist").join("tingmo-backend.exe"))
        );
    }

    fn example() -> serde_json::Value {
        let root = std::env::temp_dir().join("demo/Data");
        let path = root.join("成品/成品.txt");
        json!({"schema_version":2, "ready":true,"data_root":root,"snapshot":"2".repeat(64),
          "unresolved":[],"cleanup_targets":[
            {"id":"a".repeat(64),"kind":"output","path":path,"size":8,
             "risks":[{"path":path,"peer":null}]}]})
    }

    #[test]
    fn invalid_inventory_cannot_expand_cleaning_scope() {
        let parse = |value| parse_inventory(&serde_json::to_vec(&value).unwrap());
        assert!(parse(example()).is_ok());
        for path in ["../其他目录", "D:/other/file", "Data/../其他目录", ""] {
            let mut value = example();
            value["cleanup_targets"][0]["path"] = json!(path);
            assert!(parse(value).is_err());
        }
        let mut missing = example();
        missing["cleanup_targets"][0]["risks"] = json!([]);
        assert!(parse(missing).is_err());
        let mut stale = example();
        stale["ready"] = json!(false);
        assert!(parse(stale).is_err());
    }

    #[test]
    fn window_selection_never_authorizes_backend_data_or_last_copies() {
        let preview = parse_inventory(&serde_json::to_vec(&example()).unwrap()).unwrap();
        let window = Target::webview(preview.data_root.join(crate::install_layout::WEBVIEW_DIR)).id;
        let output = "a".repeat(64);
        let request =
            |mode, ids, consent, valid| cleanup_request(&preview, mode, ids, consent, || valid);
        assert_eq!(
            request(Mode::Custom, vec![window.clone()], vec![], true).unwrap(),
            (None, true)
        );
        let (body, delete_window) = request(
            Mode::Custom,
            vec![window.clone(), output.clone()],
            vec![],
            true,
        )
        .unwrap();
        assert!(delete_window);
        let body: serde_json::Value = serde_json::from_slice(&body.unwrap()).unwrap();
        assert_eq!(body["selected"], json!([output]));
        assert_eq!(body["consent"], json!([]));
        for (mode, ids, consent, verified) in [
            (Mode::Full, vec![window.clone()], vec![], true),
            (Mode::Custom, vec![window.clone()], vec![], false),
            (
                Mode::Custom,
                vec![window.clone(), window.clone()],
                vec![],
                true,
            ),
            (
                Mode::Custom,
                vec![window.clone()],
                vec![output.clone()],
                true,
            ),
        ] {
            assert!(request(mode, ids, consent, verified).is_err());
        }
        assert!(!request(Mode::Custom, vec![output], vec![], true).unwrap().1);
    }

    #[test]
    fn pipe_request_only_accepts_reviewed_ids_and_native_snapshot() {
        let inventory = parse_inventory(&serde_json::to_vec(&example()).unwrap()).unwrap();
        let id = "a".repeat(64);
        let raw = cleanup(&inventory, Mode::Custom, vec![id.clone()], vec![id.clone()]).unwrap();
        let req: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(
            req,
            json!({"mode":"custom","snapshot":"2".repeat(64),
                               "selected":[id],"consent":[id]})
        );
        assert!(cleanup(
            &inventory,
            Mode::Custom,
            vec!["D:/用户文件.mp4".into()],
            vec![]
        )
        .is_err());
        assert!(cleanup(&inventory, Mode::Custom, vec![], vec![id.clone()]).is_err());
        assert!(cleanup(&inventory, Mode::Full, vec![id], vec![]).is_err());
        assert!(cleanup(&inventory, Mode::Full, vec![], vec![]).is_ok());
    }
}
