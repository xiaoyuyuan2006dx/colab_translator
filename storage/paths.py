"""Google Drive / Local fallback storage directory resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


DEFAULT_DRIVE_MOUNT_ROOT = Path("/content/drive/MyDrive")
DEFAULT_DRIVE_SUBDIR_NAME = "ACGN_Translator"
DEFAULT_LOCAL_FALLBACK_DIR = Path("./.acgn_data")


def resolve_storage_root(
    custom_root: Optional[Path | str] = None,
    drive_mount_root: Path = DEFAULT_DRIVE_MOUNT_ROOT,
) -> Tuple[Path, str]:
    """Resolve persistence root directory (`Google Drive` when mounted, else `./.acgn_data/`)."""
    if custom_root is not None and str(custom_root).strip():
        root = Path(custom_root)
        backend_desc = f"自定义持久化目录 ({root})"
    elif drive_mount_root.exists():
        root = drive_mount_root / DEFAULT_DRIVE_SUBDIR_NAME
        backend_desc = f"Google Drive ({root})"
    else:
        root = DEFAULT_LOCAL_FALLBACK_DIR
        backend_desc = f"本地目录 ({root})"

    (root / "works").mkdir(parents=True, exist_ok=True)
    (root / "exports").mkdir(parents=True, exist_ok=True)
    return root, backend_desc
