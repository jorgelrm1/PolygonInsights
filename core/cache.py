from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import joblib


def _sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def stable_json(obj: Any) -> str:
    """Stable JSON serialization for hashing (sorted keys, no whitespace)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def hash_obj(obj: Any) -> str:
    return _sha1_text(stable_json(obj))


def fingerprint_files(files: Iterable[Path]) -> str:
    """Hash filenames + size + mtime_ns. Order-independent."""
    parts = []
    for p in files:
        try:
            st = p.stat()
            parts.append(f"{p.name}|{st.st_size}|{st.st_mtime_ns}")
        except Exception:
            parts.append(f"{p.name}|na|na")
    parts.sort()
    return _sha1_text("\n".join(parts))


def hash_file_bytes(path: Path, limit_bytes: int = 2_000_000) -> str:
    """Hash file bytes (up to limit_bytes) for stable cache keys."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        remaining = limit_bytes
        while remaining > 0:
            chunk = f.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


@dataclass
class CacheManager:
    base_dir: Path
    enabled: bool = True

    def __post_init__(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _key_dir(self, key: str) -> Path:
        # Keep paths short (Windows path limits); use hashed directory name
        kd = self.base_dir / _sha1_text(key)[:16]
        kd.mkdir(parents=True, exist_ok=True)
        # Keep a human-readable manifest for debugging
        manifest = kd / "key_manifest.json"
        if not manifest.exists():
            try:
                manifest.write_text(stable_json({"key": key}), encoding="utf-8")
            except Exception:
                pass
        return kd

    def path(self, key: str, name: str, ext: str) -> Path:
        return self._key_dir(key) / f"{name}.{ext.lstrip('.')}"

    def exists(self, key: str, name: str, ext: str) -> bool:
        if not self.enabled:
            return False
        return self.path(key, name, ext).exists()

    def load_joblib(self, key: str, name: str) -> Any:
        p = self.path(key, name, "joblib")
        return joblib.load(p)

    def save_joblib(self, key: str, name: str, obj: Any, compress: int = 3) -> Path:
        p = self.path(key, name, "joblib")
        joblib.dump(obj, p, compress=compress)
        return p

    def load_json(self, key: str, name: str) -> Any:
        p = self.path(key, name, "json")
        return json.loads(p.read_text(encoding="utf-8"))

    def save_json(self, key: str, name: str, obj: Any) -> Path:
        p = self.path(key, name, "json")
        p.write_text(stable_json(obj), encoding="utf-8")
        return p
