# SPDX-License-Identifier: Apache-2.0
"""Bounded diagnostic timestamps, using this host's common monotonic clock."""
import os
import threading
import time
from contextlib import contextmanager


class Diagnostics:
    def __init__(self, limit=10000):
        self.enabled = os.environ.get("EC_SSD_OBSERVATION") != "summary"
        self._lock = threading.Lock()
        self._rows = {}
        self._timers = {}
        self.epoch = 0
        self.limit = limit
        self.dropped = 0

    def event_ids(self, request, identifier, name, timestamp=None, **fields):
        if not self.enabled:
            return
        stamp = time.monotonic_ns() if timestamp is None else timestamp
        with self._lock:
            key = (self.epoch, request, identifier)
            row = self._rows.get(key)
            if row is None:
                if len(self._rows) >= self.limit:
                    self.dropped += 1
                    return
                row = dict(epoch=self.epoch, request=request, identifier=identifier)
                self._rows[key] = row
            row.setdefault(name, stamp)
            row.update(fields)

    def event(self, spec, name, timestamp=None, **fields):
        if not self.enabled:
            return
        output = getattr(spec, "output", None)
        if output is not None:
            fields.update(output_shape=list(output.shape), output_dtype=output.dtype,
                          output_nbytes=output.nbytes)
        self.event_ids(spec.request_id, spec.identifier, name, timestamp, **fields)

    def duration(self, name, value):
        if not self.enabled:
            return
        with self._lock:
            row = self._timers.setdefault(name, dict(count=0, sum_ns=0, max_ns=0,
                buckets=[0]*8))
            row['count'] += 1
            row['sum_ns'] += value
            row['max_ns'] = max(row['max_ns'], value)
            limits = (10000, 50000, 100000, 500000, 1000000, 5000000, 50000000)
            index = sum(value > limit for limit in limits)
            row['buckets'][index] += 1

    def next_epoch(self):
        with self._lock:
            self.epoch += 1

    def snapshot(self):
        if not self.enabled:
            return dict(enabled=False, epoch=self.epoch, limit=0, dropped=0, timers={}, records=[])
        with self._lock:
            return dict(clock='host monotonic_ns; same-host cross-process only',
                epoch=self.epoch, limit=self.limit, dropped=self.dropped,
                timers={k: {**v, 'buckets':list(v['buckets'])} for k,v in self._timers.items()},
                records=[dict(v) for v in self._rows.values()])


class TimedRLock:
    def __init__(self, diagnostics, name):
        self._lock = threading.RLock()
        self._local = threading.local()
        self.diag, self.name = diagnostics, name

    def __enter__(self):
        start = time.monotonic_ns()
        self._lock.acquire()
        acquired = time.monotonic_ns()
        stack = getattr(self._local, 'stack', None)
        if stack is None:
            stack = self._local.stack = []
        stack.append((acquired, acquired-start))
        return self

    def __exit__(self, *_):
        acquired, wait = self._local.stack.pop()
        hold = time.monotonic_ns()-acquired
        self._lock.release()
        thread = threading.current_thread().name
        self.diag.duration(self.name+'.'+thread+'.wait', wait)
        self.diag.duration(self.name+'.'+thread+'.hold', hold)
        # Nested RLock timings overlap; don't sum them as wall-clock elapsed.
        return False


@contextmanager
def measured(diag, name):
    start = time.monotonic_ns()
    try:
        yield
    finally:
        diag.duration(name, time.monotonic_ns()-start)
