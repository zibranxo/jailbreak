"""Classification caching layer using Redis with thread-safe TTL+LRU fallback."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any

try:
    import redis

    _HAS_REDIS = True
except ImportError:
    _HAS_REDIS = False


class ClassificationCache:
    def __init__(self, redis_url: str | None = None, ttl: int = 3600, max_entries: int = 1000) -> None:
        self.ttl = max(1, int(ttl))
        self.max_entries = max(1, int(max_entries))
        self._redis = None
        self._lock = threading.Lock()
        # key -> (expires_at_monotonic, value)
        self._local: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

        if redis_url and _HAS_REDIS:
            try:
                client = redis.Redis.from_url(
                    redis_url,
                    socket_connect_timeout=1.5,
                    socket_timeout=1.5,
                )
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @property
    def backend(self) -> str:
        return "redis" if self._redis is not None else "in-memory-lru"

    def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            try:
                data = self._redis.get(key)
                return json.loads(data) if data else None
            except Exception:
                return None

        now = time.monotonic()
        with self._lock:
            entry = self._local.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._local.pop(key, None)
                return None
            self._local.move_to_end(key)
            return dict(value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(key, self.ttl, json.dumps(value))
                return
            except Exception:
                pass

        expires_at = time.monotonic() + self.ttl
        with self._lock:
            self._local[key] = (expires_at, dict(value))
            self._local.move_to_end(key)
            while len(self._local) > self.max_entries:
                self._local.popitem(last=False)
