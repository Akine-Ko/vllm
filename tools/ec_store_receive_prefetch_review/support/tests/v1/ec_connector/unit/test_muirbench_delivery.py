"""Validate the packaged real workload and HTTP client against an external server."""

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from experiment import BASELINE
from muirbench_client import load_rows, payload, run_phase, validate_dataset


def test_all_packaged_muirbench_rows_render_complete_original_images():
    root = Path(os.environ["EC_SSD_DATASET"])
    assert validate_dataset(root) == {
        "warmup": {"requests": 16, "images": 75},
        "measurement": {"requests": 1050, "images": 4581},
    }
    for split in ("warmup", "measurement"):
        for row in load_rows(root, split):
            body = payload(row, root, "/local/model")
            parts = body["messages"][0]["content"]
            images = [p for p in parts if p["type"] == "image_url"]
            assert len(images) == len(row["images"])
            for part, image in zip(images, row["images"], strict=True):
                assert (
                    base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                    == (root / image["path"]).read_bytes()
                )
            assert [p["text"] for p in parts if p["type"] == "text"] == [
                p["text"] for p in row["content_parts"] if p["type"] == "text"
            ]


@pytest.mark.parametrize("encoder_count,pd_count", [(2, 3), (2, 2)])
def test_population_and_measurement_client_preserve_opposite_encoder_routes(
    tmp_path, monkeypatch, encoder_count, pd_count
):
    monkeypatch.setitem(BASELINE, "encoder_count", encoder_count)
    monkeypatch.setitem(BASELINE, "pd_count", pd_count)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    monkeypatch.setenv("EC_SSD_BENCH_TOKENIZER", str(tmp_path / "tokenizer"))
    root = Path(os.environ["EC_SSD_DATASET"])
    rows = load_rows(root, "measurement")[:10]
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.server.server_port, body))
            messages = [
                {"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}},
            ]
            data = (
                b"".join(b"data: " + json.dumps(m).encode() + b"\n\n" for m in messages)
                + b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    servers = [
        ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        for _ in range(encoder_count * pd_count)
    ]
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True) for server in servers
    ]
    for thread in threads:
        thread.start()
    try:
        routes = [
            [
                f"http://127.0.0.1:{servers[e * pd_count + p].server_port}"
                for p in range(pd_count)
            ]
            for e in range(encoder_count)
        ]
        cold, cold_summary = run_phase(
            rows,
            routes,
            root,
            "/local/model",
            "population",
            tmp_path / "cold.jsonl",
        )
        warm, warm_summary = run_phase(
            rows,
            routes,
            root,
            "/local/model",
            "replay-1",
            tmp_path / "replay-1.jsonl",
            route_phase="measurement",
        )
        again, again_summary = run_phase(
            rows,
            routes,
            root,
            "/local/model",
            "replay-2",
            tmp_path / "replay-2.jsonl",
            route_phase="measurement",
        )
        third, third_summary = run_phase(
            rows, routes, root, "/local/model", "replay-3",
            tmp_path / "replay-3.jsonl", route_phase="measurement",
        )
        assert (
            cold_summary["concurrency"] == 8 and cold_summary["client_processes"] == 1
        )
        for summary in (warm_summary, again_summary, third_summary):
            assert summary["concurrency"] == 72 and summary["client_processes"] == 8
        assert len({r["client_pid"] for r in warm.values()}) == 8
        assert len({r["client_pid"] for r in third.values()}) == 8
        assert len(third) == len(rows)
        assert all(third[row["request_id"]]["encoder"] == row["measurement_encoder"] % encoder_count for row in rows)
        assert (
            cold_summary["total_input_tokens"]
            == warm_summary["total_input_tokens"]
            == again_summary["total_input_tokens"]
            == third_summary["total_input_tokens"]
            == 100
        )
        assert len(seen) == 40
        for ordinal, row in enumerate(rows):
            expected_body = payload(row, root, "/local/model")
            assert sorted(
                port for port, body in seen if body == expected_body
            ) == sorted(
                [
                    servers[
                        (row["population_encoder"] % encoder_count) * pd_count
                        + ordinal % pd_count
                    ].server_port,
                    servers[
                        (row["measurement_encoder"] % encoder_count) * pd_count
                        + ordinal % pd_count
                    ].server_port,
                    servers[
                        (row["measurement_encoder"] % encoder_count) * pd_count
                        + ordinal % pd_count
                    ].server_port,
                    servers[
                        (row["measurement_encoder"] % encoder_count) * pd_count
                        + ordinal % pd_count
                    ].server_port,
                ]
            )
            key = row["request_id"]
            assert cold[key]["encoder"] == row["population_encoder"] % encoder_count
            assert warm[key]["encoder"] == row["measurement_encoder"] % encoder_count
            assert (cold[key]["encoder"] != warm[key]["encoder"]) == (encoder_count > 1)
            assert cold[key]["text"] == warm[key]["text"] == again[key]["text"] == third[key]["text"] == "ok"
            assert again[key]["encoder"] == row["measurement_encoder"] % encoder_count
            assert (
                cold[key]["pd"]
                == warm[key]["pd"]
                == again[key]["pd"]
                == third[key]["pd"]
                == ordinal % pd_count
            )
            assert cold[key]["usage"]["completion_tokens"] == 1
            assert cold[key]["ttft_s"] <= cold[key]["e2e_s"]
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=5)


def test_route_connector_retires_idle_socket_and_preserves_active_reuse():
    """A peer close queued during CPU work must not fail the next benchmark POST."""
    import asyncio
    import socket
    import time

    import aiohttp
    from bench_routes import _proxy_connector

    peers = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            peers.append(self.client_address)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            self.wfile.flush()
            if len(peers) == 1:
                connection = self.connection

                def expire():
                    time.sleep(5)
                    try:
                        connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

                threading.Thread(target=expire, daemon=True).start()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def requests():
        async with aiohttp.ClientSession(connector=_proxy_connector()) as session:
            url = f"http://127.0.0.1:{server.server_port}/"
            async with session.post(url, data=b"one") as response:
                assert response.status == 200
                await response.read()
            # Hold the client loop so the FIN cannot update is_connected().
            time.sleep(5.1)
            for body in (b"two", b"three"):
                async with session.post(url, data=body) as response:
                    assert response.status == 200
                    await response.read()

    try:
        asyncio.run(requests())
        assert len(peers) == 3
        assert peers[0] != peers[1]  # Expired connection was retired.
        assert peers[1] == peers[2]  # Hot connections still get reused.
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
