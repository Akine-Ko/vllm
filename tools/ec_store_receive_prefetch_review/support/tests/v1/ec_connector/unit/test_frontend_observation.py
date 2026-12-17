"""Actual CPU executor/middleware tests without model or device access."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading

import frontend_observation as observation


def test_executor_queue_and_work_are_distinct_and_payload_identity_is_preserved():
    async def run():
        entered, release = threading.Event(), threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            blocking = executor.submit(lambda: (entered.set(), release.wait(5)))
            assert entered.wait(5)
            trace = {"lock": threading.Lock(), "events": [], "dropped": 0}
            token = observation._TRACE.set(trace)
            payload = object()
            try:
                future = observation.observed_mm_async(lambda arg: arg, executor)(payload)
                assert not future.done()
                release.set()
                assert await future is payload
                blocking.result(timeout=5)
                rows = {r["stage"]: r for r in trace["events"]}
                assert set(rows) == {"mm_queue", "mm_execute"}
                assert rows["mm_queue"]["end_ns"] == rows["mm_execute"]["start_ns"]
                assert rows["mm_queue"]["start_ns"] <= rows["mm_queue"]["end_ns"]
            finally:
                release.set()
                observation._TRACE.reset(token)
    asyncio.run(run())


def test_actual_asgi_middleware_records_stage_and_request_without_reading_body():
    async def run():
        seen = []
        async def app(scope, receive, send):
            assert observation._TRACE.get()["request"] == "test-request"
            with observation.stage("media"):
                observation.mark("ready")
            seen.extend(observation._TRACE.get()["events"])
        async def unused(*args):
            raise AssertionError("Timing must not consume request or response payload")
        middleware = observation.FrontendTimingMiddleware(app)
        await middleware({"type": "http", "path": "/v1/chat/completions",
                          "headers": [(b"x-request-id", b"test-request")]}, unused, unused)
        assert observation._TRACE.get() is None
        assert {r.get("stage") for r in seen} == {None, "media"}
    asyncio.run(run())
