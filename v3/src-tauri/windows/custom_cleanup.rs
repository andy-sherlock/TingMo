//! 仅在展开自定义清理时读取现有登记。沿用维护页的选择协议，不启动 Python 或读取模型内容。
use super::*;
use crate::uninstall::{Cleanup, Notice};
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Deserialize)]
struct Output {
    folder: OutputFolder,
    file: Receipt,
}

#[derive(Deserialize)]
struct OutputFolder {
    schema_version: u32,
    path: PathBuf,
    device: u64,
    file_id: u128,
}

#[derive(Deserialize)]
struct Runtime {
    files: Vec<Member>,
}

// 兼容旧显卡包的 SHA-256 与新包的 CRC 记录。这里只比较元数据。
#[derive(Deserialize)]
struct Member {
    path: PathBuf,
    created: bool,
    device: u64,
    file_id: u128,
    size: u64,
    mtime_ns: u64,
}

#[derive(Serialize)]
struct Item {
    file: Receipt,
    marker: Option<Receipt>,
}

#[derive(Deserialize)]
struct Selection {
    snapshot: String,
    mode: crate::uninstall::Mode,
    selected: BTreeSet<String>,
    consent: BTreeSet<String>,
}

fn id(kind: &str, path: &Path) -> String {
    format!("{:x}", Sha256::digest(format!("{kind}:{}", path.display())))
}

fn registered(data: &Path, marker: &Path, output: bool) -> io::Result<Item> {
    let file = if output {
        let Output { folder, file } = read_json(marker)?;
        if folder.schema_version != 1
            || folder.path != data.join("成品")
            || file.path.parent() != Some(&folder.path)
            || identity(&folder.path)? != (folder.device, folder.file_id)
        {
            return Err(unsafe_path());
        }
        file
    } else {
        read_json(marker)?
    };
    let relative = file.path.strip_prefix(data).map_err(|_| unsafe_path())?;
    if !file.created
        || file.sha256.len() != 64
        || output != relative.starts_with("成品")
        || marker.file_name() != Some(std::ffi::OsStr::new(&owner_name(&file.path)?))
        || child_path(data, relative)? != file.path
        || receipt(&file.path, Some(&file.sha256))? != file
    {
        return Err(unsafe_path());
    }
    Ok(Item {
        file,
        marker: Some(receipt(marker, Some(""))?),
    })
}

fn runtime_members(path: &Path) -> io::Result<Vec<Item>> {
    let directory = path.with_file_name("site-packages");
    let manifest: Runtime = read_json(path)?;
    manifest
        .files
        .into_iter()
        .map(|saved| {
            let name = saved
                .path
                .strip_prefix(&directory)
                .map_err(|_| unsafe_path())?;
            let file = receipt(&child_path(&directory, name)?, Some(""))?;
            if !saved.created
                || (saved.device, saved.file_id, saved.size, saved.mtime_ns)
                    != (file.device, file.file_id, file.size, file.mtime_ns)
            {
                return Err(unsafe_path());
            }
            Ok(Item { file, marker: None })
        })
        .collect()
}

fn group(data: &Path, path: &Path) -> Option<(&'static str, PathBuf)> {
    let mut parts = path.strip_prefix(data).ok()?.iter();
    let category = parts.next()?.to_str()?;
    let kind = match category {
        "models" => "models",
        "cuda-runtime" => "runtime",
        "jobs" | "hash-index.json" => "jobs",
        "projects" => "projects",
        "logs" => "logs",
        "updates" => "updates",
        "temp" | ".version" => "temp",
        "settings" => "settings",
        "license" => "license",
        "成品" => "output",
        _ => return None,
    };
    let path = match (kind, parts.next(), parts.next()) {
        ("models" | "runtime" | "jobs", Some(name), Some(_)) => data.join(category).join(name),
        _ => path.to_owned(),
    };
    Some((kind, path))
}

fn remove(item: &Item, part: Option<&str>) -> io::Result<()> {
    let file = &item.file;
    let path = &file.path;
    let config = if let Some(kind) = part {
        let mut config: serde_json::Map<String, Value> = read_json(path)?;
        if kind == "keys" {
            config.remove("apiKeys");
        } else {
            config.retain(|key, _| matches!(key.as_str(), "configVersion" | "apiKeys"));
        }
        Some(config)
    } else {
        None
    };
    if let Some(marker) = &item.marker {
        if receipt(&marker.path, Some(""))? != *marker {
            return Err(unsafe_path());
        }
    }
    if receipt(path, Some(&file.sha256))? != *file {
        return Err(unsafe_path());
    }
    if let Some(config) = config {
        let marker = item.marker.as_ref().ok_or_else(unsafe_path)?;
        write_json(path, &config)?;
        // 只有用户选择保留一部分设置时，才为新写入的小配置创建后台能识别的凭据。
        return write_json(&marker.path, &receipt(path, None)?);
    }
    fs::remove_file(path)?;
    if let Some(marker) = &item.marker {
        fs::remove_file(&marker.path)?;
    }
    Ok(())
}

pub(crate) fn backend(app: &Path, request: Option<Vec<u8>>) -> Result<Vec<u8>, String> {
    process(app, request).map_err(|e| format!("自定义清理未完成，请重新读取资料。{e}"))
}

fn process(app: &Path, request: Option<Vec<u8>>) -> io::Result<Vec<u8>> {
    let data = data_for_app(app)?;
    let folders = data_folders(&data)?;
    let mut groups = BTreeMap::<(&str, PathBuf), Vec<Item>>::new();
    let mut notices = Vec::new();
    let mut sources = BTreeSet::new();
    for name in [".file-owners", ".output-owners"] {
        let dir = data.join(name);
        folders
            .children
            .get(Path::new(name))
            .ok_or_else(unsafe_path)?
            .verify(&dir)?;
        for entry in fs::read_dir(&dir)? {
            let marker = entry?.path();
            let Ok(item) = registered(&data, &marker, name == ".output-owners") else {
                notices.push(Notice {
                    path: marker,
                    reason: "文件已变更或无法核实，保留原位。".into(),
                });
                continue;
            };
            let path = &item.file.path;
            let Some((kind, key)) = group(&data, path) else {
                continue;
            };
            let mut files = vec![];
            if kind == "runtime" && path == &key.join("manifest.json") {
                match runtime_members(path) {
                    Ok(members) => files = members,
                    Err(_) => {
                        notices.push(Notice {
                            path: key,
                            reason: "显卡组件记录已变化，保留原位。".into(),
                        });
                        continue;
                    }
                }
            }
            if kind == "jobs" && path == &key.join("meta.json") {
                if let Ok(meta) = read_json::<Value>(path) {
                    if let Some(source) = meta["source_path"].as_str() {
                        sources.insert(PathBuf::from(source));
                    }
                }
            }
            files.push(item);
            groups.entry((kind, key)).or_default().extend(files);
        }
    }
    let mut targets = vec![];
    let mut entries = BTreeMap::new();
    let settings = data.join("settings/config.json");
    let mut split_settings = false;
    for ((kind, path), mut files) in groups {
        files.retain(|item| !sources.contains(&item.file.path));
        if files.is_empty() {
            continue;
        }
        files.sort_by_key(|item| {
            (
                item.file.path.ends_with("manifest.json"),
                item.file.path.clone(),
            )
        });
        let mut size: u64 = files.iter().map(|item| item.file.size).sum();
        if path == settings {
            let config: Value = read_json(&settings)?;
            if !config["apiKeys"].is_null() {
                split_settings = true;
                let keys = serde_json::to_vec(&config["apiKeys"])?.len() as u64;
                size = size.saturating_sub(keys);
                targets.push(
                    json!({"id":id("keys",&path),"kind":"keys","path":path,"size":keys,"risks":[]}),
                );
            }
        }
        // 不读外部成品来推断是否有另一份。涉稿任务和默认成品逐项另行征得同意。
        let risks = if kind == "output" || (kind == "jobs" && path.starts_with(data.join("jobs"))) {
            vec![json!({"path":path, "peer":null, "uncertain":true})]
        } else {
            vec![]
        };
        let key = id(kind, &path);
        targets.push(json!({"id":key,"kind":kind,"path":path,"size":size,"risks":risks}));
        entries.insert(key, (kind, path, files));
    }
    let snapshot = format!("{:x}", Sha256::digest(serde_json::to_vec(&entries)?));
    let Some(request) = request else {
        return Ok(serde_json::to_vec(
            &json!({"schema_version":2, "data_root":data, "ready":true,
            "snapshot":snapshot,"cleanup_targets":targets,"unresolved":notices}),
        )?);
    };
    let selection: Selection = serde_json::from_slice(&request)?;
    if selection.mode != crate::uninstall::Mode::Custom {
        return Err(unsafe_path());
    }
    let mut result = Cleanup {
        changed: selection.snapshot != snapshot,
        ..Cleanup::default()
    };
    if !result.changed {
        for (key, (kind, path, files)) in entries {
            let chosen = selection.selected.contains(&key);
            let keys = split_settings
                && path == settings
                && selection.selected.contains(&id("keys", &path));
            if !chosen && !keys {
                continue;
            }
            if (kind == "output" || (kind == "jobs" && path.starts_with(data.join("jobs"))))
                && !selection.consent.contains(&key)
            {
                continue;
            }
            let part = (split_settings && path == settings && chosen != keys).then_some(if keys {
                "keys"
            } else {
                "settings"
            });
            for item in files {
                if let Err(error) = remove(&item, part) {
                    result.notices.push(Notice {
                        path: item.file.path,
                        reason: error.to_string(),
                    });
                    break;
                }
                for parent in item
                    .file
                    .path
                    .ancestors()
                    .skip(1)
                    .take_while(|p| *p != data && p.parent() != Some(&data))
                {
                    if fs::remove_dir(parent).is_err() {
                        break;
                    }
                }
            }
        }
    }
    Ok(serde_json::to_vec(&result)?)
}
