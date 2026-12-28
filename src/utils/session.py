"""Thread-safe in-memory session storage with TTL and bounded size."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict


class SessionStore:
    def __init__(self, max_turns: int = 5, ttl_seconds: int = 300, max_sessions: int = 5000) -> None:
        self.max_turns = max(1, int(max_turns))
        self.ttl = max(1, int(ttl_seconds))
        self.max_sessions = max(1, int(max_sessions))
        self._lock = threading.RLock()
        self._store: OrderedDict[str, list[tuple[float, str, float]]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        while self._store:
            oldest_key, turns = next(iter(self._store.items()))
            if not turns or now - turns[-1][0] >= self.ttl:
                self._store.popitem(last=False)
            else:
                break

    def get_history(self, session_id: str) -> list[tuple[float, str, float]]:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            history = self._store.get(session_id)
            if not history:
                return []
            if now - history[-1][0] >= self.ttl:
                self._store.pop(session_id, None)
                return []
            self._store.move_to_end(session_id)
            return list(history)

    def add_turn(self, session_id: str, label: str, confidence: float) -> None:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            history = self._store.get(session_id, [])
            history.append((now, label, float(confidence)))
            if len(history) > self.max_turns:
                history = history[-self.max_turns:]
            self._store[session_id] = history
            self._store.move_to_end(session_id)
            while len(self._store) > self.max_sessions:
                self._store.popitem(last=False)
