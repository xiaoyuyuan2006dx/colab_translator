"""Per-work JSON glossary & naming-policy persistence with atomic writes."""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.chunker import (
    GlossaryEntry,
    build_jp_name_lock_entries,
    format_glossary_entries,
    parse_glossary,
)
from core.config import DEFAULT_NAMING_POLICY, NamingPolicy, parse_naming_policy


DEFAULT_WORK_ID = "default"
DEFAULT_WORK_TITLE = "默认通用作品"


def _utc_now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclasses.dataclass
class WorkProfile:
    """Isolated glossary and naming policy profile for a specific anime/novel work."""

    work_id: str
    title: str
    naming_policy: str
    entries: List[GlossaryEntry]
    created_at: str
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "work_id": self.work_id,
            "title": self.title,
            "naming_policy": parse_naming_policy(self.naming_policy).value,
            "entries": [
                {"src": e.src, "dst": e.dst, "note": e.note, "kind": e.kind, "reading": e.reading}
                for e in self.entries
                if e.src and e.dst
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkProfile":
        raw_entries = data.get("entries") or []
        entries: List[GlossaryEntry] = []
        seen: set[str] = set()
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            src = str(item.get("src") or "").strip()
            dst = str(item.get("dst") or "").strip()
            note = str(item.get("note") or "").strip()
            if src and dst and src not in seen:
                seen.add(src)
                entries.append(GlossaryEntry(
                    src=src, dst=dst, note=note, source="work",
                    kind=str(item.get("kind") or ""), reading=str(item.get("reading") or ""),
                ))
        entries.sort(key=lambda e: (-len(e.src), e.src))
        now = _utc_now_iso()
        return cls(
            work_id=str(data.get("work_id") or uuid.uuid4().hex[:10]),
            title=str(data.get("title") or "未命名作品").strip(),
            naming_policy=parse_naming_policy(data.get("naming_policy")).value,
            entries=entries,
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
        )


def _clean_df_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    if s.lower() == "nan":
        return ""
    return s


class WorkGlossaryStore:
    """Thread-safe JSON persistence manager for per-work glossaries and naming policies."""

    def __init__(
        self,
        storage_root: Path | str,
        initial_policy: Optional[NamingPolicy | str] = None,
    ) -> None:
        self.root = Path(storage_root)
        self.works_dir = self.root / "works"
        self.works_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.ensure_default_work(initial_policy=initial_policy)

    def _file_for_work_id(self, work_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(work_id).strip()) or DEFAULT_WORK_ID
        return self.works_dir / f"{safe_id}.json"

    def _write_profile_atomic(self, profile: WorkProfile) -> None:
        self.works_dir.mkdir(parents=True, exist_ok=True)
        target = self._file_for_work_id(profile.work_id)
        tmp_path = target.with_suffix(".json.tmp")
        payload = json.dumps(profile.to_dict(), ensure_ascii=False, indent=2)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, target)

    def ensure_default_work(
        self, initial_policy: Optional[NamingPolicy | str] = None
    ) -> WorkProfile:
        with self._lock:
            existing = self.get_work(DEFAULT_WORK_ID)
            if existing is not None:
                return existing
            all_works = self._load_all_unlocked()
            if all_works:
                return all_works[0]
            now = _utc_now_iso()
            chosen_policy = (
                parse_naming_policy(initial_policy).value
                if initial_policy is not None
                else DEFAULT_NAMING_POLICY.value
            )
            default_profile = WorkProfile(
                work_id=DEFAULT_WORK_ID,
                title=DEFAULT_WORK_TITLE,
                naming_policy=chosen_policy,
                entries=[],
                created_at=now,
                updated_at=now,
            )
            self._write_profile_atomic(default_profile)
            return default_profile

    def _load_all_unlocked(self) -> List[WorkProfile]:
        profiles: List[WorkProfile] = []
        if not self.works_dir.exists():
            return profiles
        for path in sorted(self.works_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    profiles.append(WorkProfile.from_dict(raw))
            except Exception:
                continue
        profiles.sort(
            key=lambda p: (0 if p.work_id == DEFAULT_WORK_ID else 1, p.title.lower())
        )
        return profiles

    def list_works(self) -> List[WorkProfile]:
        with self._lock:
            works = self._load_all_unlocked()
            if not works:
                return [self.ensure_default_work()]
            return works

    def get_work(self, work_id: str) -> Optional[WorkProfile]:
        clean_id = (work_id or "").strip()
        if not clean_id:
            return None
        with self._lock:
            direct_path = self._file_for_work_id(clean_id)
            if direct_path.exists():
                try:
                    loaded = WorkProfile.from_dict(
                        json.loads(direct_path.read_text(encoding="utf-8"))
                    )
                    if loaded.work_id == clean_id:
                        return loaded
                except Exception:
                    pass
            for p in self._load_all_unlocked():
                if p.work_id == clean_id or p.title == clean_id:
                    return p
            return None

    def create_work(
        self,
        title: str,
        naming_policy: NamingPolicy | str = DEFAULT_NAMING_POLICY,
    ) -> WorkProfile:
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("作品名称不能为空")
        with self._lock:
            for existing in self._load_all_unlocked():
                if existing.title == clean_title:
                    raise ValueError(f"作品「{clean_title}」已存在")
            work_id = f"work_{uuid.uuid4().hex[:8]}"
            now = _utc_now_iso()
            profile = WorkProfile(
                work_id=work_id,
                title=clean_title,
                naming_policy=parse_naming_policy(naming_policy).value,
                entries=[],
                created_at=now,
                updated_at=now,
            )
            self._write_profile_atomic(profile)
            return profile

    def delete_work(self, work_id: str) -> bool:
        clean_id = (work_id or "").strip()
        if not clean_id:
            return False
        with self._lock:
            deleted = False
            for p in self._load_all_unlocked():
                if p.work_id == clean_id:
                    self._file_for_work_id(p.work_id).unlink(missing_ok=True)
                    deleted = True
                    break
            if not self._load_all_unlocked():
                self.ensure_default_work()
            return deleted

    def update_naming_policy(
        self,
        work_id: str,
        naming_policy: NamingPolicy | str,
    ) -> WorkProfile:
        with self._lock:
            profile = self.get_work(work_id) or self.ensure_default_work()
            profile.naming_policy = parse_naming_policy(naming_policy).value
            profile.updated_at = _utc_now_iso()
            self._write_profile_atomic(profile)
            return profile

    def upsert_entry(
        self,
        work_id: str,
        src: str,
        dst: str,
        note: str = "",
    ) -> WorkProfile:
        clean_src = (src or "").strip()
        clean_dst = (dst or "").strip()
        clean_note = (note or "").strip()
        if not clean_src or not clean_dst:
            raise ValueError("术语原文与译文均不能为空")

        with self._lock:
            profile = self.get_work(work_id) or self.ensure_default_work()
            remaining = [e for e in profile.entries if e.src != clean_src]
            remaining.append(
                GlossaryEntry(src=clean_src, dst=clean_dst, note=clean_note, source="work")
            )
            remaining.sort(key=lambda e: (-len(e.src), e.src))
            profile.entries = remaining
            profile.updated_at = _utc_now_iso()
            self._write_profile_atomic(profile)
            return profile

    def delete_entry(self, work_id: str, src: str) -> WorkProfile:
        clean_src = (src or "").strip()
        with self._lock:
            profile = self.get_work(work_id) or self.ensure_default_work()
            profile.entries = [e for e in profile.entries if e.src != clean_src]
            profile.updated_at = _utc_now_iso()
            self._write_profile_atomic(profile)
            return profile

    def replace_entries_from_rows(
        self,
        work_id: str,
        rows: Sequence[Sequence[Any]],
    ) -> WorkProfile:
        """Replace entries from UI Dataframe rows `[[src, dst, note], ...]`."""
        with self._lock:
            profile = self.get_work(work_id) or self.ensure_default_work()
            new_entries: List[GlossaryEntry] = []
            seen: set[str] = set()
            for row in rows or []:
                if not row or len(row) < 2:
                    continue
                src = _clean_df_cell(row[0])
                dst = _clean_df_cell(row[1])
                note = _clean_df_cell(row[2]) if len(row) >= 3 else ""
                if src and dst and src not in seen:
                    seen.add(src)
                    new_entries.append(
                        GlossaryEntry(src=src, dst=dst, note=note, source="work")
                    )
            new_entries.sort(key=lambda e: (-len(e.src), e.src))
            profile.entries = new_entries
            profile.updated_at = _utc_now_iso()
            self._write_profile_atomic(profile)
            return profile

    def add_jp_name_locks(
        self,
        work_id: str,
        raw_names_text: str,
        note: str = "日文原名锁定",
        overwrite_existing: bool = False,
    ) -> Tuple[WorkProfile, int, int]:
        """Batch-add `原名=原名` lock entries from pasted Japanese name lines.

        Returns `(updated_profile, added_count, skipped_existing_count)`.
        """
        lock_entries = build_jp_name_lock_entries(raw_names_text, note=note)
        with self._lock:
            profile = self.get_work(work_id) or self.ensure_default_work()
            by_src: Dict[str, GlossaryEntry] = {e.src: e for e in profile.entries}
            added = 0
            skipped = 0
            for item in lock_entries:
                if item.src in by_src and not overwrite_existing:
                    skipped += 1
                    continue
                by_src[item.src] = dataclasses.replace(item, source="work")
                added += 1
            merged = sorted(by_src.values(), key=lambda e: (-len(e.src), e.src))
            profile.entries = merged
            profile.updated_at = _utc_now_iso()
            self._write_profile_atomic(profile)
            return profile, added, skipped

    def import_glossary_text(
        self,
        work_id: str,
        raw_text: str,
        merge: bool = True,
    ) -> Tuple[WorkProfile, int]:
        """Import `原文=译文=备注` lines (merging over existing entries or replacing all)."""
        incoming = parse_glossary(raw_text, source="work")
        with self._lock:
            profile = self.get_work(work_id) or self.ensure_default_work()
            if merge:
                by_src: Dict[str, GlossaryEntry] = {e.src: e for e in profile.entries}
                for item in incoming:
                    by_src[item.src] = item
                profile.entries = sorted(by_src.values(), key=lambda e: (-len(e.src), e.src))
            else:
                profile.entries = incoming
            profile.updated_at = _utc_now_iso()
            self._write_profile_atomic(profile)
            return profile, len(incoming)

    def export_glossary_text(self, work_id: str) -> str:
        with self._lock:
            profile = self.get_work(work_id)
            if profile is None:
                return ""
            return format_glossary_entries(profile.entries)
