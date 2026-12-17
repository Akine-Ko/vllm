"""Exercise receive/admission boundaries using the real Engine entry method."""
from types import SimpleNamespace as NS


def test_engine_receive_submits_before_scheduler_admission(monkeypatch):
    import vllm.v1.engine.core as core
    received = []
    converted = NS(use_structured_output=False, request_id="R")
    connector = NS(on_request_received=lambda req: received.append(req))
    engine = NS(mm_receiver_cache=None,
                vllm_config=NS(lora_config=None, watermark_config=None,
                              aux_output_config=NS(object_key_prefix=None)),
                scheduler=NS(get_ec_connector=lambda: connector),
                prefix_hash_config=None, request_block_hasher=None)
    monkeypatch.setattr(core, "frontend_block_hashes", lambda *args: None)
    monkeypatch.setattr(core, "Request", NS(from_engine_core_request=lambda *args: converted))
    request = NS(mm_features=[], sampling_params=None, current_wave=4)
    result = core.EngineCore.preprocess_add_request(engine, request)
    assert result == (converted, 4)
    assert received == [converted]


def test_engine_reject_cleans_received_prefetch():
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.engine import EngineCoreRequestType
    rejected=[]
    connector=NS(on_request_rejected=lambda req: rejected.append(req.request_id))
    engine=NS(_reject_add_in_shutdown=lambda req: True,
              scheduler=NS(get_ec_connector=lambda: connector))
    EngineCoreProc._handle_client_request(engine, EngineCoreRequestType.ADD,
                                        (NS(request_id="R"), 0))
    assert rejected == ["R"]


def test_receive_returns_while_payload_get_is_blocked():
    import threading
    from tests.v1.ec_connector.unit.test_memfd_prefetch import make_pool, SPEC
    pool, _, _ = make_pool()
    entered, release = threading.Event(), threading.Event()
    original = pool.arena._read
    def blocked(spec):
        entered.set()
        assert release.wait(5)
        return original(spec)
    pool.arena._read = blocked
    receiver = threading.Thread(target=pool.add_from_input,
                                args=("blocked", {"missing": SPEC}))
    try:
        receiver.start()
        assert entered.wait(2)
        receiver.join(1)
        assert not receiver.is_alive()
        assert pool.stats()["active_reads"] == 1
    finally:
        release.set()
        receiver.join(2)
        pool.close()


def test_receive_after_close_is_ignored_and_reset_allows_new_request():
    from tests.v1.ec_connector.unit.test_memfd_prefetch import make_pool, wait, SPEC
    pool, _, _ = make_pool()
    try:
        pool.add_from_input("old", {"missing": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        pool.reset()
        pool.add_from_input("new", {"missing": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        assert pool.arena.consume_completed_misses("new", {"missing": SPEC})
    finally:
        pool.close()
    pool.add_from_input("closed", {"missing": SPEC})
    assert "closed" not in pool._request_sizes


def test_candidate_switch_preserves_scheduler_prefetch(monkeypatch):
    import experiment
    import json
    for enabled in ("0", "1"):
        monkeypatch.setenv("EC_STORE_INPUT_PREFETCH", enabled)
        for group in "ABC":
            for producer in (True, False):
                args = experiment.server_arguments("test", producer, 12000, group)
                ec = json.loads(args[args.index("--ec-transfer-config") + 1])
                extra = ec["ec_connector_extra_config"]
                if producer and group != "A":
                    assert extra["store_input_prefetch"] == (enabled == "1")
                    assert extra["store_prefetch"] is True
                else:
                    assert "store_input_prefetch" not in extra
    monkeypatch.setenv("EC_STORE_INPUT_PREFETCH", "bad")
    import pytest
    with pytest.raises(ValueError, match="EC_STORE_INPUT_PREFETCH"):
        experiment.server_arguments("test", True, 12000, "C")
