"""在任务缓存外保存逐句项目档。项目编号沿用任务编号。"""

from pathlib import Path

from . import config_manager, job_state, runtime_paths
from .core.checkpoint import UnsafeCachePath, ensure_no_symlink
from .core.safe_archive import write_json_archive


class ProjectArchiveError(RuntimeError):
    """本轮字幕已送达，项目档还没有成功写入。"""


def project_path(project_id):
    root = runtime_paths.installed_data_dir() or Path(config_manager.CONFIG_PATH).parent
    return root / "projects" / f"{project_id}.json"


def save_project(project_id, run_id, source_sha256, segments, still_current, *,
                 sound_conflicts=None):
    if (
        not project_id
        or Path(project_id).name != project_id
        or project_id in {".", ".."}
    ):
        raise ProjectArchiveError("无效的项目编号")
    target = project_path(project_id)
    root = target.parent
    try:
        ensure_no_symlink(root.parent, root, target)
        if runtime_paths.installed_data_dir() is None:
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
        else:
            runtime_paths.check_installed_directory(root, create=True)
        rows = [
            {
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "translation": (
                    seg.zh
                    if not getattr(seg, "kept_original", False)
                    and job_state.is_valid_saved_translation(seg.zh)
                    else None
                ),
                **(
                    {"translation_status": "unverified"}
                    if getattr(seg, "translation_origin_unknown", False)
                    else {}
                ),
                # 旧定稿可能只保存了原文、译文和时间；没有存疑记录不等于不存疑。
                "uncertain": (
                    seg.uncertain if isinstance(getattr(seg, "uncertain", None), bool)
                    else None
                ),
            }
            for seg in segments
        ]
        payload = {
            "version": 1,
            "project_id": project_id,
            "source_sha256": source_sha256,
            "run_id": run_id,
            "sentences": rows,
            "sound_conflicts": list(sound_conflicts or ()),
        }

        def can_publish():
            ensure_no_symlink(root.parent, root)
            return still_current()

        if write_json_archive(
            target, payload, allow_nan=False, before_replace=can_publish, raise_oserror=True
        ):
            return True
        if not still_current():
            return False
    except (OSError, UnsafeCachePath) as exc:
        raise ProjectArchiveError("无法写入本机项目档") from exc
    raise ProjectArchiveError("无法写入本机项目档")
