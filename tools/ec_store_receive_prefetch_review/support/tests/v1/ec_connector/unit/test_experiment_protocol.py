"""Protocol checks using real CLI configuration and external HTTP reset endpoints."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from experiment import (
    BASELINE,
    GROUPS,
    REPLAYS,
    compare_outputs,
    reset_local_caches,
    server_arguments,
    service_layout,
    service_rdma_device,
    store_commands,
    store_config,
)


def test_eight_gpu_tp2_layout_and_parameters():
    assert service_layout([str(x) for x in range(8)]) == [
        (False, 0, "2,3"), (False, 1, "4,5"), (False, 2, "6,7"),
        (True, 0, "0"), (True, 1, "1"),
    ]
    assert service_rdma_device(True) == "mlx5_6"
    assert service_rdma_device(False) == "mlx5_6"
    assert BASELINE["mm_processor_cache_gb"] == 0.3
    assert BASELINE["encoder_count"] == 2 and BASELINE["pd_count"] == 3
    assert BASELINE["population"]["concurrency"] == 8
    assert BASELINE["measurement"]["concurrency"] == 72
    assert "store_max_pending_items" not in BASELINE
    assert BASELINE["store_max_pending_bytes"] == 4 * 1024**3
    assert REPLAYS == ("replay-1", "replay-2", "replay-3")
    for group in GROUPS:
        for producer in (False, True):
            args = server_arguments("test", producer, 19019, group)
            assert "--no-enable-prefix-caching" in args
            assert "--language-model-only" not in args
            assert "--skip-mm-profiling" not in args
            assert args[args.index("--gpu-memory-utilization") + 1] == "0.94"
            assert args[args.index("--max-model-len") + 1] == "98304"
            ec = json.loads(args[args.index("--ec-transfer-config") + 1])
            assert ec["ec_buffer_size"] == 3 * 1024**3
            assert ec["ec_connector_extra_config"]["mooncake_protocol"] == "rdma"
        assert store_config({}, group)["enable_offload"] == (group == "C")
        assert bool(store_commands(group)) == (group != "A")


@pytest.mark.parametrize("service_count", [4,5])
def test_replay_reset_calls_all_services_for_three_rounds_without_resetting_store(service_count):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.server.server_port)
            assert self.path == "/reset_encoder_cache"
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    class Endpoint:
        def __init__(self, server):
            self.server = server

        def url_for(self, method):
            return f"http://127.0.0.1:{self.server.server_port}/{method}"

    servers = [ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(service_count)]
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for t in threads:
        t.start()
    try:
        endpoints = [Endpoint(s) for s in servers]
        for _ in REPLAYS:
            reset_local_caches(endpoints)
        assert calls == [s.server_port for s in servers] * 3
    finally:
        for s in servers:
            s.shutdown()
            s.server_close()
        for t in threads:
            t.join(timeout=5)


def test_output_differences_are_diagnostic_but_missing_requests_still_fail():
    reference = {"r": {"text": "A", "usage": {"completion_tokens": 1}}}
    assert compare_outputs(reference, dict(reference))["output_exact_equal"]
    changed = {"r": {"text": "B", "usage": {"completion_tokens": 2}}}
    result = compare_outputs(reference, changed)
    assert not result["output_exact_equal"]
    assert result["output_comparison_is_diagnostic"]
    assert result["output_text_difference_count"] == 1
    assert result["output_token_count_difference_count"] == 1
    assert result["output_text_difference_requests"] == ["r"]
    assert result["output_token_count_difference_requests"] == ["r"]
    with pytest.raises(AssertionError, match="Request set"):
        compare_outputs(reference, {})


def test_matrix_runs_all_groups_and_preserves_results_on_child_failure(tmp_path):
    import os
    import sys

    from matrix import run_matrix

    # Only the external child command is substituted. The real process launcher,
    # directory handoff, status collection and cross-group comparison all run.
    script = r"""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--group');p.add_argument('--model');p.add_argument('--gpus');p.add_argument('--ssd-mount');p.add_argument('--topology')
a=p.parse_args();root=Path(__file__).parent
with (root/'calls.txt').open('a') as f:f.write(a.group+'\n')
case=root/'gpu-results'/'case';case.mkdir(parents=True)
rows=[
 {'request_id':f'r{i}',
  'text':'B' if a.model=='different' and a.group=='B' else 'A',
  'usage':{'completion_tokens':1}}
 for i in range(1050)
]
for phase in ('population','replay-1','replay-2','replay-3'):
 (case/(phase+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
(case/'summary.json').write_text(json.dumps({'group':a.group}))
(root/f'store-{a.group}.json').write_text(json.dumps({'enable_offload':a.group=='C'}))
raise SystemExit(9 if a.model=='fail-B' and a.group=='B' else 0)
"""
    (tmp_path / "run.py").write_text(script)
    code = run_matrix(
        tmp_path,
        sys.executable,
        os.environ.copy(),
        "fail-B",
        "2,3,4,5,6,7",
        str(tmp_path),
    )
    assert code == 1
    assert (tmp_path / "calls.txt").read_text().splitlines() == ["A", "B"]
    (output,) = tmp_path.glob("matrix-*")
    assert json.loads((output / "exit-codes.json").read_text()) == {
        "A": 0,
        "B": 9,
    }
    assert not json.loads((output / "matrix-summary.json").read_text())[
        "cross_group_output_exact_equal"
    ]
    for group in ("A", "B"):
        for phase in REPLAYS:
            assert (output / group / "gpu-results/case" / (phase + ".jsonl")).is_file()
    assert (
        run_matrix(
            tmp_path,
            sys.executable,
            os.environ.copy(),
            "ok",
            "2,3,4,5,6,7",
            str(tmp_path),
        )
        == 0
    )
    assert (tmp_path / "calls.txt").read_text().splitlines() == [
        "A",
        "B",
        "A",
        "B",
        "C",
    ]
    newest = max(tmp_path.glob("matrix-*"))
    assert json.loads((newest / "matrix-summary.json").read_text())[
        "cross_group_output_exact_equal"
    ]

    assert (
        run_matrix(
            tmp_path,
            sys.executable,
            os.environ.copy(),
            "different",
            "2,3,4,5,6,7",
            str(tmp_path),
        )
        == 0
    )
    newest = max(tmp_path.glob("matrix-*"))
    summary = json.loads((newest / "matrix-summary.json").read_text())
    assert not summary["cross_group_output_exact_equal"]
    assert summary["output_comparison_is_diagnostic"]
    assert (
        summary["cross_group_output_comparisons"]["B"]["replay-1"][
            "output_text_difference_count"
        ]
        == 1050
    )


@pytest.mark.parametrize("fail_first", [False, True])
def test_topologies_run_sequentially_preserve_results_and_stop_after_failure(
    tmp_path, fail_first
):
    import os
    import signal
    import sys

    from topology_runs import run_topologies

    script = """import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('topology','model','gpus','ssd-mount','group'):p.add_argument('--'+name)
a=p.parse_args();root=Path(__file__).parent
assert a.gpus=='4,5,6,7'
with (root/'calls.txt').open('a') as f:f.write(a.topology+'\\n')
out=root/('matrix-'+a.topology);out.mkdir()
(out/'marker.json').write_text(json.dumps(vars(a)))
(root/'runtime-info.json').write_text(json.dumps({'topology':a.topology}))
raise SystemExit(9 if a.model=='fail' and a.topology=='2e2pd' else 0)
"""
    (tmp_path / "run.py").write_text(script)
    old_handlers = {
        sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        code = run_topologies(
            tmp_path,
            sys.executable,
            os.environ.copy(),
            "fail" if fail_first else "ok",
            "4,5,6,7",
            str(tmp_path),
            "A",
        )
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    expected = ["2e2pd"] if fail_first else ["2e2pd", "1e3pd"]
    assert (tmp_path / "calls.txt").read_text().splitlines() == expected
    assert code == (1 if fail_first else 0)
    (output,) = tmp_path.glob("topologies-*")
    assert json.loads((output / "exit-codes.json").read_text()) == {
        topology: 9 if fail_first else 0 for topology in expected
    }
    for topology in expected:
        path = output / topology / ("matrix-" + topology) / "marker.json"
        assert json.loads(path.read_text())["group"] == "A"
        assert (
            json.loads((output / topology / "runtime-info.json").read_text())[
                "topology"
            ]
            == topology
        )


def test_wait_logs_nested_store_counts_and_bounds_replica_output(capsys):
    from tests.v1.ec_connector.integration.test_cross_encoder_store_ssd import _wait

    replicas = {f"disk-{i}": ["local_disk"] for i in range(100)}
    replicas.update({"mixed": ["memory", "local_disk"], "pending": ["memory"]})
    state = {
        "states": [
            {
                "encoded_items": 12,
                "pending_puts": 1,
                "published": {"a": "digest"},
                "replicas": replicas,
                "put_rejections": {"failed": "space"},
            },
            {
                "encoded_items": 8,
                "pending_puts": 0,
                "published": {"b": "digest"},
                "replicas": {},
                "put_rejections": {},
            },
        ]
    }
    assert _wait(lambda: state, lambda v: True, phase="CPU wait log") is state
    output = capsys.readouterr().out
    assert "'encoded_items': 20" in output
    assert "'pending_puts': 1" in output
    assert "'published': 2" in output
    assert "'disk_only': 100" in output
    assert "'memory_and_disk': 1" in output
    assert "'not_on_disk': 1" in output and "pending" in output
    assert "'put_rejections': 1" in output
    assert "disk-99" not in output and "None" not in output


def test_c_records_memory_and_disk_residency_without_full_persistence_gate(tmp_path):
    from tests.v1.ec_connector.integration.test_muirbench_store_ssd import (
        _record_store_residency,
    )

    states = [
        {
            "encoded_items": 3,
            "pending_puts": 0,
            "published": {"a": "digest", "b": "digest", "c": "digest"},
            "replicas": {
                "a": ["local_disk"],
                "b": ["memory"],
                "c": ["memory", "local_disk"],
            },
        }
    ]
    path = tmp_path / "persistence.json"
    result = _record_store_residency(states, path)
    saved = json.loads(path.read_text())
    assert saved["state"]["replicas"] == states[0]["replicas"]
    assert saved["all_objects_on_disk_required"] is False
    assert result["all_objects_on_disk"] is False
    assert result["all_objects_on_disk_required"] is False
    assert result["summary"]["disk_only"] == 1
    assert result["summary"]["memory_only"] == 1
    assert result["summary"]["memory_and_disk"] == 1
    assert result["summary"]["published"] == 3


@pytest.mark.parametrize("workers", ["2", "4"])
def test_prefetch_workers_reaches_each_encoder_without_other_protocol_changes(monkeypatch, workers):
    from experiment import select_topology
    original = dict(BASELINE)
    try:
        monkeypatch.setenv('EC_STORE_PREFETCH_WORKERS', workers)
        select_topology('2e3pd-tp2')
        assert BASELINE['store_prefetch_workers'] == int(workers)
        assert {k: v for k, v in BASELINE.items() if k != 'store_prefetch_workers'} == {
            k: v for k, v in original.items() if k != 'store_prefetch_workers'
        }
        for producer, index, gpu in service_layout(list(map(str, range(8)))):
            args = server_arguments('test', producer, 19019, 'C')
            extra = json.loads(args[args.index('--ec-transfer-config') + 1])['ec_connector_extra_config']
            assert extra.get('store_prefetch_workers') == (int(workers) if producer else None)
    finally:
        BASELINE.clear(); BASELINE.update(original)
