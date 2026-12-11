"""Demand aggregation with sliding windows (5-minute window, 1-minute slide)."""
from collections import deque
from datetime import datetime, timedelta
from typing import Optional


class SlidingWindowDemand:
    def __init__(self, window_minutes: int = 5, slide_minutes: int = 1):
        self.window = timedelta(minutes=window_minutes)
        self.slide = timedelta(minutes=slide_minutes)
        self.events: deque = deque()   # (timestamp, quantity)
        self._last_emit: Optional[datetime] = None

    def add(self, quantity: int = 1, ts: Optional[datetime] = None) -> None:
        ts = ts or datetime.utcnow()
        self.events.append((ts, quantity))
        self._evict(ts)

    def _evict(self, now: datetime) -> None:
        while self.events and self.events[0][0] < now - self.window:
            self.events.popleft()

    def current(self, now: Optional[datetime] = None) -> int:
        now = now or datetime.utcnow()
        self._evict(now)
        return sum(q for _, q in self.events)

    def emit_if_due(self, now: Optional[datetime] = None) -> Optional[int]:
        """Return the window total once per slide interval, else None."""
        now = now or datetime.utcnow()
        if self._last_emit is None or now - self._last_emit >= self.slide:
            self._last_emit = now
            return self.current(now)
        return None
