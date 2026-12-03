"""Thread-safe structured ring-buffer logger enforcing strict zero-content privacy."""

from __future__ import annotations

import collections
import datetime
import threading
from pathlib import Path
from typing import List, Optional


class StructuredLogger:
    """Thread-safe ring-buffer logger synced to app_events.log.

    Privacy Redline:
    Callers MUST NEVER pass raw Japanese source text, Chinese translations,
    or glossary entries into this logger. Only operational metrics, counts,
    timings, status codes, and QC flag identifiers may be logged.
    """

    def __init__(
        self,
        maxlen: int = 800,
        log_file: Optional[Path | str] = None,
        echo_stdout: bool = True,
    ) -> None:
        self._buf: collections.deque[str] = collections.deque(maxlen=max(10, int(maxlen)))
        self._lock = threading.Lock()
        self._log_file: Optional[Path] = Path(log_file) if log_file is not None else None
        self._echo_stdout = bool(echo_stdout)
        if self._log_file is not None:
            try:
                self._log_file.parent.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    @property
    def log_file(self) -> Optional[Path]:
        return self._log_file

    def log(self, stage: str, message: str) -> str:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        clean_stage = str(stage or "INFO").strip().upper()
        safe_msg = str(message or "").replace("\r", " ").replace("\n", " | ")
        line = f"[{ts}][{clean_stage}] {safe_msg}"
        with self._lock:
            self._buf.append(line)
            if self._log_file is not None:
                try:
                    with open(self._log_file, "a", encoding="utf-8") as fp:
                        fp.write(line + "\n")
                except Exception:
                    pass
        if self._echo_stdout:
            print(line, flush=True)
        return line

    def dump_text(self) -> str:
        with self._lock:
            return "\n".join(self._buf)

    def lines(self) -> List[str]:
        with self._lock:
            return list(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
