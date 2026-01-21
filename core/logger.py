from __future__ import annotations
import datetime as _dt
from pathlib import Path
from typing import Optional, Callable

class RunLogger:
    def __init__(self, ui_append: Optional[Callable[[str], None]] = None, log_file: Optional[Path] = None):
        self.ui_append = ui_append
        self.log_file = log_file
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def _write_file(self, line: str) -> None:
        if not self.log_file:
            return
        try:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def info(self, msg: str) -> None:
        ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] INFO  {msg}"
        if self.ui_append:
            self.ui_append(line)
        self._write_file(line)

    def warn(self, msg: str) -> None:
        ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] WARN  {msg}"
        if self.ui_append:
            self.ui_append(line)
        self._write_file(line)

    def error(self, msg: str) -> None:
        ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] ERROR {msg}"
        if self.ui_append:
            self.ui_append(line)
        self._write_file(line)
