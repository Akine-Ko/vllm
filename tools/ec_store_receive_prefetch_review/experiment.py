"""Shared three-group, two-replay protocol; no hardware work at import."""

import json
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

GROUPS = ("A", "B", "C")
REPLAYS = ("replay-1", "replay-2", "replay-3")


BASELINE = json.loads((Path(__file__).parent / "BASELINE-2E4PD.json").read_text())
TOPOLOGIES = {"2e3pd-tp2": (2, 3), "2e2pd-tp2": (2, 2)}
_BUFFER_DEFAULTS = (
    BASELINE["store_cpu_buffer_bytes"],
    BASELINE["store_prefetch_buffer_bytes"],
)


def _buffer_gib(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = Decimal(raw) * 1024**3
        if not value.is_finite() or value <= 0 or value != value.to_integral_value():
            raise ValueError
        return int(value)
    except (ValueError, InvalidOperation) as error:
        raise ValueError(f"{name} must be positive GiB yielding whole bytes") from error


def select_topology(name):
    encoders, pds = TOPOLOGIES[name]
    BASELINE.update(topology=name.upper(), encoder_count=encoders, pd_count=pds,
                    default_gpus=",".join(map(str, range(encoders + pds * BASELINE["pd_tp"]))))
    BASELINE["routing"] = f"population owner-swapping with{encoders}E; replay uses opposite E; PD=ordinal%{pds}"
    BASELINE["differences_from_large_1216"] = list(BASELINE["differences_from_large_1216"])
    BASELINE["differences_from_large_1216"][-1] = (
        f"Same dataset/context, two E engines, {pds} PD engines TP2, unchanged Store/memfd overlays."
    )
    prefetch = os.environ.get("EC_EMBEDDING_PREFETCH", "1")
    if prefetch not in ("0", "1"):
        raise ValueError("EC_EMBEDDING_PREFETCH must be 0 or 1")
    BASELINE["store_cpu_buffer_bytes"] = _buffer_gib(
        "EC_STORE_CPU_BUFFER_GIB", _BUFFER_DEFAULTS[0]
    )
    BASELINE["store_prefetch_buffer_bytes"] = _buffer_gib(
        "EC_STORE_PREFETCH_GIB", _BUFFER_DEFAULTS[1]
    )
    if (
        prefetch == "1"
        and BASELINE["store_prefetch_buffer_bytes"]
        >= BASELINE["store_cpu_buffer_bytes"]
    ):
        raise ValueError(
            "Prefetch quota must be smaller than the total shared CPU pool"
        )
    workers = os.environ.get("EC_STORE_PREFETCH_WORKERS", "4")
    if workers not in ("2", "4"):
        raise ValueError("EC_STORE_PREFETCH_WORKERS must be 2 or 4")
    BASELINE["store_prefetch_workers"] = int(workers)
    BASELINE["native_ssd_prefetch"] = False
    BASELINE["store_prefetch"] = prefetch == "1"


select_topology(os.environ.get("EC_SSD_TOPOLOGY", "2e3pd-tp2"))


def route_pair(row, ordinal, phase):
    count = BASELINE["encoder_count"]
    encoder = row.get(phase + "_encoder", int(row["source_idx"]) % count) % count
    return encoder, ordinal % BASELINE["pd_count"]


def server_arguments(namespace, producer, port, group):
    assert group in GROUPS
    input_prefetch = os.environ.get("EC_STORE_INPUT_PREFETCH", "1")
    if input_prefetch not in ("0", "1"):
        raise ValueError("EC_STORE_INPUT_PREFETCH must be 0 or 1")
    extra = {"mooncake_protocol": "rdma"}
    if producer and group != "A":
        extra.update(
            cross_encoder_cache=True,
            embedding_cache_prefix=namespace,
            store_cpu_buffer_bytes=BASELINE["store_cpu_buffer_bytes"],
            store_prefetch=BASELINE["store_prefetch"],
            store_input_prefetch=input_prefetch == "1",
            store_prefetch_backend=BASELINE["store_prefetch_backend"],
            store_prefetch_workers=BASELINE["store_prefetch_workers"],
            store_prefetch_buffer_bytes=(
                BASELINE["store_prefetch_buffer_bytes"]
                if BASELINE["store_prefetch"]
                else 0
            ),
            store_max_pending_bytes=BASELINE["store_max_pending_bytes"],
        )
    ec = {
        "ec_connector": "ECMooncakeConnector",
        "ec_role": "ec_producer" if producer else "ec_consumer",
        "ec_ip": "127.0.0.1",
        "ec_port": port,
        "ec_buffer_device": "cuda",
        "ec_buffer_size": BASELINE[
            "producer_staging_bytes" if producer else "consumer_buffer_bytes"
        ],
        "ec_connector_extra_config": extra,
    }
    args = [
        "--disable-uvicorn-access-log",
        "--api-server-count",
        str(BASELINE["encoder_api_server_count"] if producer else BASELINE["pd_api_server_count"]),
        "--trust-remote-code",
        "--served-model-name",
        BASELINE["served_model_name"],
        "--mm-processor-cache-gb",
        "0.3",
        "--dtype",
        BASELINE["dtype"],
        "--tensor-parallel-size",
        str(BASELINE["encoder_tp"] if producer else BASELINE["pd_tp"]),
        "--max-model-len",
        str(BASELINE["max_model_len"]),
        "--max-num-batched-tokens",
        str(BASELINE["max_num_batched_tokens"]),
        "--max-num-seqs",
        str(BASELINE["max_num_seqs"]),
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--limit-mm-per-prompt",
        json.dumps(BASELINE["limit_mm_per_prompt"]),
        "--mm-tensor-ipc",
        os.environ.get("EC_MM_TENSOR_IPC", "torch_shm") if producer else "direct_rpc",
        "--enable-request-id-headers",
        "--ec-transfer-config",
        json.dumps(ec),
        "--gpu-memory-utilization",
        str(
            BASELINE[
                "encoder_gpu_memory_utilization"
                if producer
                else "pd_gpu_memory_utilization"
            ]
        ),
    ]
    if producer:
        processor_device = os.environ.get("EC_MM_PROCESSOR_DEVICE", "auto")
        if processor_device not in ("auto", "cpu"):
            raise ValueError("EC_MM_PROCESSOR_DEVICE must be auto or cpu")
        ipc = os.environ.get("EC_MM_TENSOR_IPC", "torch_shm")
        if ipc not in ("torch_shm", "direct_rpc"):
            raise ValueError("EC_MM_TENSOR_IPC must be torch_shm or direct_rpc")
        if processor_device == "auto" and ipc != "torch_shm":
            raise ValueError("GPU processor test requires torch_shm transport")
        args += ["--mm-processor-device", processor_device]
        args += [
            "--worker-extension-cls",
            "tests.v1.ec_connector.integration.ssd_test_worker.SSDTestWorkerExtension",
        ]
    else:
        args += ["--enable-mm-embeds"]
    args += ["--compilation-config", json.dumps({"cudagraph_mm_encoder": producer})]
    if producer:
        args += ["--middleware", "frontend_observation.FrontendTimingMiddleware"]
    return args


def store_config(base, group):
    assert group in GROUPS
    return {**base, "enable_offload": group == "C"}


def store_commands(group):
    assert group in GROUPS
    if group == "A":
        return []
    offload = "true" if group == "C" else "false"
    return [
        [
            "mooncake_master",
            "--rpc_port=50051",
            f"--enable_offload={offload}",
            "--offload_on_evict=false",
            "--promotion_on_hit=false",
        ],
        [sys.executable, str(Path(__file__).parent / "store_owner.py")],
    ]


def compare_outputs(reference, replay):
    assert reference.keys() == replay.keys(), "Request set differs"
    text_differences = []
    token_differences = []
    for request_id, before in reference.items():
        after = replay[request_id]
        if before["text"] != after["text"]:
            text_differences.append(request_id)
        if before["usage"]["completion_tokens"] != after["usage"]["completion_tokens"]:
            token_differences.append(request_id)
    return {
        "output_exact_equal": not text_differences and not token_differences,
        "output_text_difference_count": len(text_differences),
        "output_text_difference_requests": text_differences,
        "output_token_count_difference_count": len(token_differences),
        "output_token_count_difference_requests": token_differences,
        "output_comparison_is_diagnostic": True,
    }


def reset_local_caches(servers):
    import requests

    # Called only after every HTTP response and worker I/O/PUT has drained.
    # Use the public EngineCore reset: it clears Scheduler and Worker together.
    for server in servers:
        response = requests.post(server.url_for("reset_encoder_cache"), timeout=180)
        assert response.status_code == 200, (
            f"Encoder cache reset failed: {response.status_code}: {response.text}"
        )


def service_rdma_device(producer):
    return "mlx5_6"


def service_layout(gpus):
    encoders, pds, tp = BASELINE["encoder_count"], BASELINE["pd_count"], BASELINE["pd_tp"]
    assert len(gpus) == len(set(gpus)) == encoders + pds * tp, (
        f"Expected {encoders + pds * tp} distinct GPU IDs for {BASELINE['topology']}"
    )
    assert encoders + pds * tp == len(gpus)
    return [(False, p, ",".join(gpus[encoders + p * tp:encoders + (p + 1) * tp]))
            for p in range(pds)] + [(True, e, gpus[e]) for e in range(encoders)]
