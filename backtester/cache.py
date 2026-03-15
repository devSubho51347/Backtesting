from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class Cache:
    root: Path = Path("data/cache")

    def key_to_path(self, key: dict) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(key, sort_keys=True, ensure_ascii=True).encode("utf-8")
        h = hashlib.sha256(payload).hexdigest()[:24]
        return self.root / f"{h}.csv"
