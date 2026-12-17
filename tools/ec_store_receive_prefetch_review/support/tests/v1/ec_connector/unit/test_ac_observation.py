"""CPU protocol tests; CUDA events/replay are mocked, no hardware timings."""

import base64
import copy
import gzip
import io
import json
import os
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from ec_observation import EncoderGPUObservation


class Event:
    def __init__(self, trace):
        self.trace = trace
        self.done = False

    def record(self, stream):
        self.trace.append("event")

    def query(self):
        return self.done

    def elapsed_time(self, other):
        assert other.done
        return 7.5


def observer(limit=10):
    trace, events = [], []
    def make():
        event = Event(trace)
        events.append(event)
        return event
    result = EncoderGPUObservation("cpu", limit=limit, event_factory=make, stream=lambda: "stream")
    result.items = [{"identifier": "a", "request_id": "r", "output_tokens": 2}]
    return result, events, trace


def test_event_lifetime_is_asynchronous_bounded_and_keeps_batch_identity():
    timer, events, trace = observer(limit=1)
    timer.begin_batch([0], "image", {"pixel_values": torch.ones(1, 3)})
    assert timer.forward("graph_replay", lambda: trace.append("replay")) is None
    timer.end_batch([torch.ones(2, 4)])
    assert trace == ["event", "replay", "event"]
    assert timer.snapshot()["pending"] == 1
    assert timer.snapshot()["records"] == []
    # No eviction/reuse of incomplete timing events when the cap is reached.
    timer.forward("eager", lambda: trace.append("untimed"))
    assert len(events) == 2 and timer.snapshot()["dropped"] == 1
    events[-1].done = True
    snapshot = timer.snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["records"][0]["gpu_ms"] == 7.5
    assert snapshot["batches"][0]["items"][0]["identifier"] == "a"
    assert snapshot["batches"][0]["output_shapes"] == [[2, 4]]
    snapshot["records"].clear()
    assert len(timer.snapshot()["records"]) == 1


def test_actual_graph_replay_boundary_excludes_buffer_copies_and_keeps_graph():
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    timer, events, trace = observer()
    timer.begin_batch([0], "image", {})
    manager = object.__new__(EncoderCudaGraphManager)
    manager._ec_gpu_observation = timer
    manager._get_item_specs = lambda _: [object()]
    manager._shared_input_keys = {}
    manager.max_batch_size = 1
    manager.graph_hits = manager.graph_misses = 0
    manager._replay_exceeds_capture = lambda *_: False
    manager.model = SimpleNamespace(prepare_encoder_cudagraph_replay_buffers=lambda *_: SimpleNamespace(values={"x": torch.tensor(2.)}))
    buffer = MagicMock(ndim=0)
    buffer.copy_.side_effect = lambda _: trace.append("buffer_copy")
    graph = SimpleNamespace(replay=lambda: trace.append("replay"))
    meta = SimpleNamespace(input_buffers={"x": buffer}, max_frames_per_batch=1, axis_keys=(), graph=graph, output_buffer=torch.ones(2, 4))
    manager._get_graph_set = lambda _: {128: meta}
    output = manager._run_budget_graph({}, 128)
    assert output is meta.output_buffer
    assert trace == ["buffer_copy", "event", "replay", "event"]
    assert manager.graph_hits == 1
    events[-1].done = True
    assert timer.snapshot()["records"][0]["kind"] == "graph_replay"
    assert timer.snapshot()["records"][0]["capture_tokens"] == 128


@pytest.mark.parametrize("graph_supported", [False, True])
def test_actual_encoder_dispatch_records_graph_or_natural_eager_fallback(monkeypatch, graph_supported):
    from vllm.v1.worker.gpu.mm import encoder_runner as module

    timer, events, trace = observer()
    runner = object.__new__(module.EncoderRunner)
    runner.device = torch.device("cpu")
    runner._ec_gpu_observation = timer
    outputs = [torch.ones(2, 4)]
    runner.model = SimpleNamespace(embed_multimodal=lambda **_: outputs)
    runner.cudagraph_manager = SimpleNamespace(
        is_captured=lambda: True, supports_batch=lambda *_: graph_supported,
        execute=lambda _: timer.forward("graph_replay", lambda: outputs),
    )
    monkeypatch.setattr(module, "group_and_batch_mm_kwargs", lambda *_, **__: iter([("image", 1, {})]))
    assert runner.execute_mm_encoder([("image", {})])[0] is outputs[0]
    events[-1].done = True
    snapshot = timer.snapshot()
    assert snapshot["records"][0]["kind"] == ("graph_replay" if graph_supported else "eager_embed_multimodal")
    assert snapshot["batches"][0]["num_items"] == 1
    assert runner.cudagraph_manager.is_captured()


def test_manager_eager_fallback_is_observed_without_forcing_graph_off():
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    timer, events, trace = observer()
    timer.begin_batch([0], "image", {})
    manager = object.__new__(EncoderCudaGraphManager)
    manager._ec_gpu_observation = timer
    manager.model = SimpleNamespace(encoder_eager_forward=lambda *_, **__: "result")
    assert manager._ec_observed_eager({}, "vision") == "result"
    events[-1].done = True
    assert timer.snapshot()["records"][0]["kind"] == "eager_encoder_forward"


@pytest.mark.parametrize("failure", [None, "A", "C"])
@pytest.mark.parametrize("topology", ["2e3pd-tp2", "2e2pd-tp2"])
def test_actual_ac_launcher_runs_only_ac_sequentially_and_preserves_failures(tmp_path, failure, topology):
    from ac_runs import run_ac

    script = '''import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('group','model','gpus','ssd-mount','prefetch-workers','topology'):p.add_argument('--'+name)
a=p.parse_args();root=Path(__file__).parent
assert a.group in ('A','C')
assert a.prefetch_workers=='4'
assert a.topology==os.environ['EC_SSD_TOPOLOGY']
assert len(a.gpus.split(','))==(6 if a.topology=='2e2pd-tp2' else 8)
out=root.parent
with (out/'calls.txt').open('a') as f:f.write(a.group+'\\n')
marker=out/'active'
assert not marker.exists()
marker.write_text(a.group)
try:
 (root/'fake-result.json').write_text(json.dumps(vars(a)))
 raise SystemExit(9 if a.model==a.group else 0)
finally:marker.unlink()
'''
    (tmp_path / "run.py").write_text(script)
    (tmp_path / "FILES.json").write_text(json.dumps({"run.py": "unused"}))
    for name in ("source", "dataset"):
        (tmp_path / name).mkdir()
    env={**os.environ,"EC_SSD_TOPOLOGY":topology}
    gpus="0,1,2,3,4,5" if topology=="2e2pd-tp2" else "0,1,2,3,4,5,6,7"
    code = run_ac(tmp_path, sys.executable, env, failure or "ok", gpus, str(tmp_path), 4)
    result = next(tmp_path.glob("ac-*"))
    assert (result / "calls.txt").read_text().splitlines() == (["A"] if failure == "A" else ["A", "C"])
    assert code == (1 if failure else 0)
    assert json.loads((result / "ac-status.json").read_text())["complete"] == (failure is None)
    assert not (result / "active").exists()
    assert (result / "A/fake-result.json").is_file()
    assert not (result / "B").exists()


def test_real_entry_rejects_unknown_group_before_any_runtime_preparation(monkeypatch):
    import run
    monkeypatch.setattr(sys, "argv", ["run.py", "--group", "D"])
    monkeypatch.setattr(run, "prepare", lambda: pytest.fail("must not prepare"))
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2


def test_queue_metrics_use_real_sum_count_boundary():
    from phase_observation import timing_delta, values
    before = values('vllm:request_queue_time_seconds_sum{model_name="m"} 2\nvllm:request_queue_time_seconds_count{model_name="m"} 10')
    after = values('vllm:request_queue_time_seconds_sum{model_name="m"} 2.039\nvllm:request_queue_time_seconds_count{model_name="m"} 11')
    assert timing_delta(before, after)["request_queue_time_seconds"]["mean_ms"] == pytest.approx(39)


def test_actual_ac_extractor_retains_partial_groups_and_refuses_overwrite(tmp_path):
    from EXTRACT import extract
    result = tmp_path / "package/ac-1"
    result.mkdir(parents=True)
    (result / "ac-status.json").write_text(json.dumps({"exit_codes": {"A": 9}, "complete": False}))
    (result / "A").mkdir()
    (result / "A/launcher.log").write_text("Traceback useful failure\n")
    out = extract(result.parent, result)
    with tarfile.open(fileobj=io.BytesIO(base64.b85decode(out.read_bytes())), mode="r:gz") as tar:
        source = json.loads(gzip.decompress(tar.extractfile("SOURCE.json.gz").read()))
        assert source["groups"] == ["A", "C"] and source["skipped"] == []
        assert b"useful failure" in gzip.decompress(tar.extractfile("A/launcher.log.selected.gz").read())
    with pytest.raises(FileExistsError):
        extract(result.parent, result)


def test_batch_gpu_aggregation_keeps_batch_work_not_fake_per_image_cost():
    from ANALYZE import gpu_phase
    before = {"encoder_gpu": {"records": [], "batches": [], "dropped": 0, "pending": 0}}
    after = copy.deepcopy(before)
    after["encoder_gpu"].update(records=[{"event_id": 1, "batch_id": 1, "kind": "graph_replay", "path": "vision", "capture_tokens": 128, "gpu_ms": 7.5}], batches=[{"batch_id": 1, "num_items": 2, "items": [{"output_tokens": 2}, {"output_tokens": 3}], "output_shapes": [[2, 4], [3, 4]]}])
    result = gpu_phase({"before": [before], "after": [after]})
    assert result["groups"][0]["batch_items"] == 2
    assert result["groups"][0]["output_tokens"] == 5
    assert result["batch_gpu_work_ms"]["mean_ms"] == 7.5


def test_default_entry_is_abc_without_starting_services(monkeypatch):
    import run
    original = run.argparse.ArgumentParser.parse_args
    class Parsed(Exception):
        pass
    def parse(self, *args, **kwargs):
        value = original(self, *args, **kwargs)
        assert value.group == 'ABC' and value.prefetch_workers == 4
        assert value.topology == '2e3pd-tp2'
        raise Parsed
    monkeypatch.setattr(run.argparse.ArgumentParser, 'parse_args', parse)
    monkeypatch.setattr(sys, 'argv', ['run.py'])
    with pytest.raises(Parsed):
        run.main()
    monkeypatch.setattr(sys, 'argv', ['run.py', '--group', 'D'])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2


def test_complete_ac_analysis_and_extractor_include_both_groups_and_only_replays(tmp_path):
    from ANALYZE import analyze
    from EXTRACT import extract
    root = tmp_path / 'package/ac-2'
    root.mkdir(parents=True)
    (root / 'ac-status.json').write_text(json.dumps({'exit_codes': {'A': 0, 'C': 0}, 'complete': True}))
    for group in ('A', 'C'):
        result = root / group / 'gpu-results' / (group+'-1')
        result.mkdir(parents=True)
        (result / 'summary.json').write_text(json.dumps({'baseline': {'store_prefetch_workers': 4}, 'model': 'same', 'gpus': ['2','3','4','5','6','7'], 'dataset': {'images': 1}}))
        for phase in ('warmup', 'population', 'replay-1', 'replay-2'):
            bench = {'requests': 16 if phase == 'warmup' else 512, 'elapsed_s': 10 if phase.startswith('replay') else 999,
                     'requests_per_s': 51.2, 'mean_ttft_s': 1 if group == 'A' else .8, 'mean_e2e_s': 2}
            (result / (phase+'.summary.json')).write_text(json.dumps(bench))
            before = {'encoded_items': 0, 'load_count': 0, 'published': {'ns@id:a': None}, 'loaded': {}, 'store_prefetch': {},
                      'prefetch_diagnostics': {'records': [], 'dropped': 0},
                      'encoder_gpu': {'records': [], 'batches': [], 'dropped': 0, 'pending': 0}}
            after = copy.deepcopy(before)
            after['encoded_items'] = 1
            if group == 'C':
                after['loaded'] = {'ns@id:a': None}
                after['load_count'] = 1
                after['prefetch_diagnostics']['records'] = [{'epoch': 0, 'request': 'r', 'identifier': 'a', 'get_success': True,
                    'formal_arrived_ns': 1, 'h2d_confirmed_ns': 1000001, 'output_shape': [2,4]}]
            (result / (phase+'.evidence.json')).write_text(json.dumps({'before': [before], 'after': [after]}))
            (result / (phase+'.queues.json')).write_text(json.dumps({'timing_deltas': {}, 'samples': [], 'errors': []}))
            (result / (phase+'.E0.before.prom')).write_text('vllm:request_queue_time_seconds_count 0\n')
    report = analyze(root)
    assert report['configuration_mismatches'] == []
    assert report['groups']['A']['combined_replays']['requests'] == 1024
    assert report['groups']['A']['combined_replays']['requests_per_s'] == 51.2
    assert report['C_vs_A_percent']['mean_ttft_s'] == pytest.approx(-20)
    out = extract(root.parent, root)
    assert out.stat().st_size < 49000000
    with tarfile.open(fileobj=io.BytesIO(base64.b85decode(out.read_bytes())), mode='r:gz') as tar:
        names = tar.getnames()
        assert any(name.startswith('A/gpu-results') for name in names)
        assert any(name.startswith('C/gpu-results') for name in names)
        assert not any(name.startswith('B/') for name in names)
        assert any(name.endswith('.prom.gz') for name in names)
        data = json.loads(gzip.decompress(tar.extractfile('ac-performance.json.gz').read()))
        assert data['groups']['C']['recovery']['phases']['replay-1']['formal_to_gpu_ready_by_output_shape'][0]['latency_ms']['mean_ms'] == 1
        assert json.loads(gzip.decompress(tar.extractfile('SOURCE.json.gz').read()))['skipped'] == []


def test_real_entry_accepts_b_before_preparing_runtime(monkeypatch):
    import run
    class Prepared(Exception):pass
    def prepare():raise Prepared
    monkeypatch.setattr(sys,"argv",["run.py","--group","B"])
    monkeypatch.setattr(run,"prepare",prepare)
    with pytest.raises(Prepared):run.main()
