"""Flash-sale detection - Python equivalent of a Flink CEP pattern.

Pattern: within a sliding window (default 5 min), order volume reaches at least
`ratio` x the running baseline AND at least `min_orders`. When matched, an
emergency price multiplier (capped) is emitted for a cooldown period.
"""
from collections import deque
from dataclasses import dataclass, field

from src.config import FLASH_MAX_MULTIPLIER


@dataclass
class FlashSaleDetector:
    window_minutes: int = 5
    ratio: float = 3.0
    min_orders: int = 20
    cooldown_minutes: int = 10
    alpha: float = 0.05            # baseline smoothing (EMA)
    _buf: deque = field(default_factory=deque)
    _baseline: float = 0.0
    _active_until: int = -1

    def update(self, minute: int, orders: int) -> dict:
        self._buf.append((minute, orders))
        while self._buf and self._buf[0][0] <= minute - self.window_minutes:
            self._buf.popleft()
        window_total = sum(o for _, o in self._buf)
        window_baseline = self._baseline * self.window_minutes

        triggered = (self._baseline > 0
                     and window_total >= self.min_orders
                     and window_total >= self.ratio * window_baseline)
        if triggered:
            self._active_until = minute + self.cooldown_minutes

        # only learn the baseline from normal traffic
        if not triggered and minute > self._active_until:
            self._baseline = (orders if self._baseline == 0
                              else (1 - self.alpha) * self._baseline + self.alpha * orders)

        active = minute <= self._active_until
        spike_ratio = window_total / window_baseline if window_baseline else 1.0
        mult = 1.0
        if active:
            mult = min(FLASH_MAX_MULTIPLIER, 1.0 + 0.05 * spike_ratio)
        return {"flash_sale": active, "multiplier": round(mult, 3),
                "window_orders": window_total, "spike_ratio": round(spike_ratio, 2)}
