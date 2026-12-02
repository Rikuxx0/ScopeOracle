"""SQLite cache for classification values only; no prompts or model text."""

import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path


class SQLiteClassificationCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.corrupt_entries = 0
        self._connect()

    def _connect(self) -> None:
        if hasattr(self, "connection"):
            self.connection.close()
        try:
            self.connection = sqlite3.connect(self.path, timeout=10)
            integrity = self.connection.execute("PRAGMA quick_check").fetchone()
            if integrity != ("ok",):
                raise sqlite3.DatabaseError("SQLite integrity check failed")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS classifications (cache_key TEXT PRIMARY KEY, values_json TEXT NOT NULL)"
            )
            self.connection.commit()
        except sqlite3.DatabaseError:
            if hasattr(self, "connection"):
                self.connection.close()
            if self.path.exists():
                self.path.replace(
                    self.path.with_name(f"{self.path.name}.corrupt.{time.time_ns()}")
                )
            self.corrupt_entries += 1
            self.connection = sqlite3.connect(self.path, timeout=10)
            self.connection.execute(
                "CREATE TABLE classifications (cache_key TEXT PRIMARY KEY, values_json TEXT NOT NULL)"
            )
            self.connection.commit()

    def get(
        self, key: str, validator: Callable[[dict[str, str | None]], bool] | None = None
    ) -> dict[str, str | None] | None:
        try:
            row = self.connection.execute(
                "SELECT values_json FROM classifications WHERE cache_key=?", (key,)
            ).fetchone()
        except sqlite3.DatabaseError:
            self._connect()
            row = None
        if row is None:
            self.misses += 1
            return None
        try:
            values = json.loads(row[0])
            if not isinstance(values, dict) or set(values) != {
                "data",
                "tool",
                "reversibility",
            }:
                raise ValueError("Invalid cached axes")
            if any(
                value is not None and not isinstance(value, str)
                for value in values.values()
            ):
                raise ValueError("Invalid cached value")
            if validator is not None and not validator(values):
                raise ValueError("Cached class is not valid")
        except (ValueError, TypeError):
            self.corrupt_entries += 1
            self.connection.execute(
                "DELETE FROM classifications WHERE cache_key=?", (key,)
            )
            self.connection.commit()
            self.misses += 1
            return None
        self.hits += 1
        return values

    def set(self, key: str, values: dict[str, str | None]) -> None:
        if set(values) != {"data", "tool", "reversibility"}:
            raise ValueError("Three axes are required")
        try:
            self.connection.execute(
                "INSERT OR REPLACE INTO classifications(cache_key, values_json) VALUES (?, ?)",
                (key, json.dumps(values, sort_keys=True)),
            )
            self.connection.commit()
        except sqlite3.DatabaseError:
            self._connect()
            self.connection.execute(
                "INSERT OR REPLACE INTO classifications(cache_key, values_json) VALUES (?, ?)",
                (key, json.dumps(values, sort_keys=True)),
            )
            self.connection.commit()

    def clear(self) -> None:
        self.connection.execute("DELETE FROM classifications")
        self.connection.commit()

    def delete(self, key: str) -> None:
        self.connection.execute("DELETE FROM classifications WHERE cache_key=?", (key,))
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
