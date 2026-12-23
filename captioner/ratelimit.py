"""A small in-memory, per-client sliding-window rate limit (one process only)."""
import threading
import time
from collections import deque


class RateLimiter:
    def __init__(self, limit=20, window=60.0, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits = {}
        self._lock = threading.Lock()

    def allow(self, key):
        now = self.clock()
        cutoff = now - self.window
        with self._lock:
            # Forget idle clients so memory cannot grow without bound.
            if len(self._hits) > 10_000:
                self._hits = {k: v for k, v in self._hits.items() if v[-1] > cutoff}
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True
