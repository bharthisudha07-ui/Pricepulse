"""Tiny cache: Redis if REDIS_URL is set (and reachable), else in-memory dict."""
import json
import os
import time


class PriceCache:
    def __init__(self, ttl_seconds: int = 30):
        self.ttl = ttl_seconds
        self._mem: dict = {}
        self._redis = None
        url = os.getenv("REDIS_URL")
        if url:
            try:
                import redis  # optional dependency
                self._redis = redis.Redis.from_url(url, socket_timeout=1)
                self._redis.ping()
            except Exception:
                self._redis = None

    def get(self, key: str):
        if self._redis:
            v = self._redis.get(key)
            return json.loads(v) if v else None
        item = self._mem.get(key)
        if item and time.time() - item[0] < self.ttl:
            return item[1]
        return None

    def set(self, key: str, value: dict) -> None:
        if self._redis:
            self._redis.setex(key, self.ttl, json.dumps(value))
        else:
            self._mem[key] = (time.time(), value)
