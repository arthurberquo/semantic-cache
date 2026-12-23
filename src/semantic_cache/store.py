"""Keep answers in SQLite and search their vectors in memory."""

import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from semantic_cache.embedding import embed
from semantic_cache.matching import best_match

TABLES = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY, scope TEXT NOT NULL, prompt TEXT NOT NULL,
    answer TEXT NOT NULL, cost REAL NOT NULL, vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, hit INTEGER, saved REAL);
"""


@dataclass(frozen=True)
class Hit:
    prompt: str
    answer: str


@dataclass(frozen=True)
class Stats:
    requests: int
    hits: int
    dollars_saved: float


class SemanticCache:
    """Answers are shared only inside one `scope`, such as a model and prompt version.

    Never put personal data in the cache: one user's answer can reach another user.
    """

    def __init__(
        self,
        path: Path | str,
        threshold: float,
        embedder: Callable[[Sequence[str]], np.ndarray] = embed,
    ) -> None:
        self.threshold = threshold
        self._embed = embedder
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(TABLES)
        self._ids: dict[str, list[int]] = {}
        self._vectors: dict[str, list[np.ndarray]] = {}
        for row_id, scope, vector in self._db.execute("SELECT id, scope, vector FROM entries"):
            self._index(scope, row_id, np.frombuffer(vector, dtype=np.float32))

    def _index(self, scope: str, row_id: int, vector: np.ndarray) -> None:
        self._ids.setdefault(scope, []).append(row_id)
        self._vectors.setdefault(scope, []).append(vector)

    def get(self, prompt: str, scope: str) -> Hit | None:
        vector = self._embed([prompt])[0]
        with self._lock:
            stored = self._vectors.get(scope, [])
            row = best_match(vector, np.array(stored), self.threshold) if stored else None
            hit, saved = None, 0.0
            if row is not None:
                query = "SELECT prompt, answer, cost FROM entries WHERE id = ?"
                found = self._db.execute(query, [self._ids[scope][row]]).fetchone()
                hit, saved = Hit(found[0], found[1]), found[2]
            self._db.execute(
                "INSERT INTO requests (hit, saved) VALUES (?, ?)", [hit is not None, saved]
            )
            self._db.commit()
        return hit

    def put(self, prompt: str, answer: str, cost: float, scope: str) -> None:
        vector = self._embed([prompt])[0].astype(np.float32)
        with self._lock:
            row = self._db.execute(
                "INSERT INTO entries (scope, prompt, answer, cost, vector) VALUES (?, ?, ?, ?, ?)",
                [scope, prompt, answer, cost, vector.tobytes()],
            )
            self._db.commit()
            self._index(scope, row.lastrowid, vector)

    def stats(self) -> Stats:
        query = "SELECT count(*), coalesce(sum(hit), 0), coalesce(sum(saved), 0) FROM requests"
        with self._lock:
            return Stats(*self._db.execute(query).fetchone())

    def stats_dict(self) -> dict:
        return asdict(self.stats())
