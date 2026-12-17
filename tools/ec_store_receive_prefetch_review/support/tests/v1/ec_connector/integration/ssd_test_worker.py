# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only observation of real encoder execution and Store transfers."""

import os
import threading
import time
import uuid

import requests


def _replicas(store, keys):
    descriptors = store.batch_get_replica_desc(keys)
    result = {}
    for key in keys:
        result[key] = [
            "memory"
            if replica.is_memory_replica()
            else "local_disk"
            if replica.is_local_disk_replica()
            else "unknown"
            for replica in descriptors[key]
        ]
    return result


def _admin_replicas(keys, *, allow_missing=False):
    """Observe replicas without granting the target a new Store read lease."""
    if not keys:
        return {}
    assert not any("," in key for key in keys), (
        "Admin batch API uses comma-separated keys"
    )
    if len(keys) > 16:
        return {
            key: kinds
            for start in range(0, len(keys), 16)
            for key, kinds in _admin_replicas(
                keys[start : start + 16], allow_missing=allow_missing
            ).items()
        }
    url = os.environ.get("SSD_E2E_MASTER_ADMIN_URL", "http://127.0.0.1:9003")
    response = requests.get(
        url + "/batch_query_keys", params={"keys": ",".join(keys)}, timeout=5
    )
    assert response.ok, (
        f"Admin observation failed: {response.status_code} {response.text}"
    )
    payload = response.json()
    assert payload["success"], payload
    result = {}
    for key in keys:
        item = payload["data"][key]
        if not item["ok"] and allow_missing:
            result[key] = []
            continue
        if not item["ok"]:
            raise RuntimeError(f"Store object disappeared: {key}: {item.get('error')}")
        kinds = []
        for field, kind in (
            ("values", "memory"),
            ("local_disk_values", "local_disk"),
            ("disk_values", "disk"),
            ("nof_values", "unknown"),
        ):
            kinds.extend([kind] * len(item.get(field) or []))
        result[key] = kinds
    return result


class SSDTestWorkerExtension:
    def ssd_test_arm(self):
        from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import (
            EmbeddingStoreOperationError,
        )
        from vllm.distributed.ec_transfer.ec_transfer_state import get_ec_transfer

        if hasattr(self, "_ssd_test_state"):
            raise RuntimeError("Arm once on a fresh Encoder")
        worker = get_ec_transfer()._worker
        backend = worker._output_store
        state = {
            "encoded_items": 0,
            "published": {},
            "published_sizes": {},
            "loaded": {},
            "get_replicas": {},
            "put_errors": {},
            "put_rejections": {},
            "load_count": 0,
            "disk_loads": 0,
            "memory_loads": 0,
            "mixed_loads": 0,
        }
        self._ssd_test_state = state
        self._ssd_test_lock = threading.Lock()
        self._ssd_test_worker = worker
        self._ssd_test_backend = backend
        runner = self.model_runner.model_state.encoder_runner
        self._ec_gpu_observation = None
        if os.environ.get("EC_SSD_OBSERVATION") != "summary":
            from ec_observation import EncoderGPUObservation
            self._ec_gpu_observation = observer = EncoderGPUObservation(runner.device)
            runner._ec_gpu_observation = observer
            if runner.cudagraph_manager is not None:
                runner.cudagraph_manager._ec_gpu_observation = observer
            original_prepare = runner.prepare_mm_inputs

            def prepare(scheduled):
                observer.input_call_id += 1
                started_ns = time.monotonic_ns()
                hashes, kwargs = original_prepare(scheduled)
                observer.input_prepare_host_ms = (time.monotonic_ns() - started_ns) / 1e6
                features = {
                    runner.encoder_cache.mm_features[req_id][index].identifier: (
                        req_id, runner.encoder_cache.mm_features[req_id][index]
                    )
                    for req_id, indices in scheduled.items() for index in indices
                }
                observer.items = [
                    {"identifier": identifier, "request_id": features[identifier][0],
                     "output_tokens": features[identifier][1].mm_position.get_num_embeds()}
                    for identifier in hashes
                ]
                return hashes, kwargs

            runner.prepare_mm_inputs = prepare
        original_encode = runner.execute_mm_encoder

        def encode(inputs):
            outputs = original_encode(inputs)
            with self._ssd_test_lock:
                state["encoded_items"] += len(inputs)
            return outputs

        runner.execute_mm_encoder = encode
        if backend is None:
            return True
        client = backend.store_client
        original_put = client.put_tensor
        original_read = client.read_tensor_into_buffer
        original_bind = worker._bind_push_source
        self._ssd_test_put = original_put

        def put(key, tensor):
            try:
                original_put(key, tensor)
            except (EmbeddingStoreOperationError, OSError) as error:
                with self._ssd_test_lock:
                    state["put_rejections"][key] = repr(error)
                raise
            except BaseException as error:
                with self._ssd_test_lock:
                    state["put_errors"][key] = repr(error)
                raise
            with self._ssd_test_lock:
                state["published"][key] = None
                state["published_sizes"][key] = {
                    "payload_bytes": tensor.nbytes,
                    "object_bytes": tensor.nbytes + 24,
                }

        def read(key, spec, offset):
            ok = original_read(key, spec, offset)
            return ok

        def bind(tensor, identifier):
            from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
                make_embedding_key,
            )

            original_bind(tensor, identifier)
            key = make_embedding_key(backend.namespace, identifier)
            loader = worker._store_loader
            from_store = (
                loader is not None and loader._publishing_store_identifier == identifier
            )
            if from_store:
                with self._ssd_test_lock:
                    state["loaded"][key] = None
                    state["load_count"] += 1
                    state["mixed_loads"] += 1

        client.put_tensor = put
        client.read_tensor_into_buffer = read
        worker._bind_push_source = bind
        return True

    def ssd_test_state(self):
        import copy

        backend = self._ssd_test_backend
        if backend is not None:
            backend.reap()
        with self._ssd_test_lock:
            result = copy.deepcopy(self._ssd_test_state)
        result["encoder_gpu"] = (self._ec_gpu_observation.snapshot() if self._ec_gpu_observation else
            dict(enabled=False, records=[], batches=[], dropped=0, batch_dropped=0, pending=0))
        result["pending_puts"] = 0
        if backend is not None:
            with backend._pending_lock:
                result["pending_puts"] = len(backend._pending)
        loader = self._ssd_test_worker._store_loader
        result["active_reads"] = len(loader._reads) if loader else 0
        result["active_copies"] = len(loader._copying) if loader else 0
        prefetch = loader._prefetch_buffer if loader else None
        result["store_prefetch"] = (loader.stats() if loader and hasattr(loader, "stats")
            else prefetch.stats() if prefetch else {})
        result["active_reads"] += result["store_prefetch"].get("active_reads", 0)
        result["active_reads"] += result["store_prefetch"].get("waiting_demands", 0)
        runner = self.model_runner.model_state.encoder_runner
        result["cache_items"] = len(runner.encoder_cache.encoder_outputs)
        result["save_admission"] = backend.save_admission_stats() if backend else {}
        result["prefetch_diagnostics"] = loader._diagnostics.snapshot() if loader and hasattr(loader, "_diagnostics") else {}
        result["put_diagnostics"] = backend._diagnostics.snapshot() if backend and hasattr(backend, "_diagnostics") else {}
        result["read_buffer_bytes"] = (
            backend.store_client._read_buffer_bytes if backend and not self._ssd_test_worker._shared_read_buffer_bytes else 0
        )
        result["shared_read_buffer_bytes"] = getattr(
            self._ssd_test_worker, "_shared_read_buffer_bytes", 0
        )
        result["total_read_buffer_bytes"] = (
            result["read_buffer_bytes"] + result["shared_read_buffer_bytes"]
        )
        result["replicas"] = (
            _admin_replicas(list(result["published"]), allow_missing=True)
            if backend
            else {}
        )
        return result

    def ssd_test_begin_replay(self):
        current = self.ssd_test_state()
        assert (
            current["pending_puts"]
            == current["active_reads"]
            == current["active_copies"]
            == 0
        )
        assert current["cache_items"] == 0, "Local encoder cache was not reset"
        with self._ssd_test_lock:
            for field in ("loaded", "get_replicas"):
                self._ssd_test_state[field].clear()
            for field in ("load_count", "disk_loads", "memory_loads", "mixed_loads"):
                self._ssd_test_state[field] = 0
        return True

    def ssd_test_pressure(self):
        import torch
        from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import (
            EmbeddingStoreOperationError,
        )

        backend = self._ssd_test_backend
        tensor = torch.zeros((1024, 8192), dtype=torch.float16)
        try:
            self._ssd_test_put(
                f"{backend.namespace}@e2e-pressure:{uuid.uuid4().hex}", tensor
            )
        except EmbeddingStoreOperationError as error:
            return {"written_bytes": 0, "rejection": str(error)}
        return {"written_bytes": tensor.nbytes}
