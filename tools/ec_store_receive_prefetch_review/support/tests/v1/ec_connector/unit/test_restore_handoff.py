"""CPU regressions for Store result ownership before real request admission."""
import pytest

from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import TensorSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import EncoderCacheAllocator, StoreLoadScheduler
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from tests.v1.ec_connector.unit.test_cross_encoder_cache import _store_request

SPEC = TensorSpec((2, 2), "torch.float32", 16)


def start(allocator, scheduler, request, expected, computed=0):
    indices = allocator.select_inputs(request, computed)
    selected = {request.mm_features[i].identifier: expected[request.mm_features[i].identifier] for i in indices}
    assert not scheduler.ensure(request.request_id, selected,
        lambda keys: allocator(request, [i for i in indices if request.mm_features[i].identifier in keys], computed, input_end=indices[-1]))
    return scheduler.metadata()


def test_restored_outputs_cannot_be_evicted_before_original_request_uses_them():
    manager = EncoderCacheManager(4)
    allocator = EncoderCacheAllocator(manager, 4)
    scheduler = StoreLoadScheduler(160)
    request = _store_request("A", {"a": SPEC, "b": SPEC})
    loads = start(allocator, scheduler, request, {"a": SPEC, "b": SPEC})
    assert scheduler.complete({}, set(loads)) == {"a", "b"}
    other = _store_request("B", {"c": SPEC})
    assert not manager.can_allocate(other, 0, 4, 0)
    assert manager.get_cached_input_ids(request) == {0, 1}
    assert manager.cached["a"] == manager.cached["b"] == {"A"}
    manager.free(request)
    assert manager.can_allocate(other, 0, 4, 0)


@pytest.mark.parametrize("partial", [False, True])
def test_cancelled_original_request_is_not_reintroduced_by_late_completion(partial):
    manager = EncoderCacheManager(4)
    allocator = EncoderCacheAllocator(manager, 4)
    scheduler = StoreLoadScheduler(160)
    request = _store_request("A", {"a": SPEC, "b": SPEC})
    loads = start(allocator, scheduler, request, {"a": SPEC, "b": SPEC})
    if partial:
        scheduler.complete({}, {next(iter(loads))})
    allocator.request_finished("A")
    scheduler.request_finished("A")
    manager.free(request)
    scheduler.complete({}, set(loads))
    assert manager.num_freeable_slots == 4
    assert not manager.get_cached_input_ids(request)
    assert all(not refs for refs in manager.cached.values())
    assert not allocator._active_requests


def test_shared_restore_hands_each_live_waiter_its_own_reference():
    manager = EncoderCacheManager(4)
    allocator = EncoderCacheAllocator(manager, 4)
    scheduler = StoreLoadScheduler(160)
    first = _store_request("A", {"a": SPEC})
    second = _store_request("B", {"a": SPEC})
    loads = start(allocator, scheduler, first, {"a": SPEC})
    assert not scheduler.ensure("B", {"a": SPEC}, lambda _: allocator(second, [0], 0))
    scheduler.complete({}, set(loads))
    assert manager.cached["a"] == {"A", "B"}
    manager.free(first)
    assert manager.cached["a"] == {"B"}
    manager.free(second)
    assert manager.num_freeable_slots == 4


def test_large_request_releases_consumed_prefix_then_loads_next_prefix():
    manager = EncoderCacheManager(4)
    allocator = EncoderCacheAllocator(manager, 4)
    scheduler = StoreLoadScheduler(160)
    expected = dict.fromkeys(("a", "b", "c"), SPEC)
    request = _store_request("A", expected)
    first = start(allocator, scheduler, request, expected)
    assert {s.identifier for s in first.values()} == {"a", "b"}
    scheduler.complete({}, set(first))
    manager.free_encoder_input(request, 0)
    manager.free_encoder_input(request, 1)
    second = start(allocator, scheduler, request, expected, computed=4)
    assert {s.identifier for s in second.values()} == {"c"}
    scheduler.complete({}, set(second))
    assert manager.cached["c"] == {"A"}
    manager.free(request)
    assert manager.num_freeable_slots == 4


def test_mixed_miss_keeps_only_successful_original_references():
    manager = EncoderCacheManager(4)
    allocator = EncoderCacheAllocator(manager, 4)
    scheduler = StoreLoadScheduler(160)
    request = _store_request("A", {"a": SPEC, "b": SPEC})
    loads = start(allocator, scheduler, request, {"a": SPEC, "b": SPEC})
    ids = {s.identifier: key for key, s in loads.items()}
    scheduler.complete({ids["b"]: False}, {ids["a"]})
    assert manager.cached["a"] == {"A"}
    assert "b" not in manager.cached
    assert manager.num_free_slots == 2
    manager.free(request)
    assert manager.num_freeable_slots == 4
