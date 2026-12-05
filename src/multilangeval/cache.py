"""Append-only JSONL cache so paid API calls (Pangram, OpenRouter, Google) never repeat.

Cache files live under data/ and are committed, so both of us share results
instead of each spending credits on the same text.
"""

import hashlib
import json
import threading
from pathlib import Path

_LOCK = threading.Lock()


class JsonlCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._store: dict[str, object] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._store[row["key"]] = row["value"]

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def __getitem__(self, key: str):
        return self._store[key]

    def __len__(self) -> int:
        return len(self._store)

    def put(self, key: str, value) -> None:
        # Lock so translations run in threads never interleave lines in the file.
        with _LOCK:
            self._store[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
