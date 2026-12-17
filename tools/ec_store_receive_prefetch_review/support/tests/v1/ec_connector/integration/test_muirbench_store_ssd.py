"""One clean experiment group: warmup, population and two controlled replays."""

import json
import os
import uuid
from contextlib import ExitStack
from pathlib import Path

from experiment import (
    BASELINE,
    REPLAYS,
    compare_outputs,
    reset_local_caches,
    server_arguments,
    service_layout,
    service_rdma_device,
)
from muirbench_client import load_rows, run_phase as raw_run_phase, validate_dataset
from phase_observation import observe_phase
from services import start_service_group, start_vllm_server, reserve_control_ports

from tests.v1.ec_connector.integration.test_cross_encoder_store_ssd import (
    _proxy,
    _rpc,
    _wait,
    _wait_summary,
)


def _record_store_residency(states, path):
    replicas = {
        key: kinds for state in states for key, kinds in state["replicas"].items()
    }
    summary = _wait_summary({"states": states})
    evidence = {
        "phase": "C: Store residency after population",
        "state": {"replicas": replicas},
        "summary": summary,
        "all_objects_on_disk": bool(replicas)
        and all("local_disk" in kinds for kinds in replicas.values()),
        "all_objects_on_disk_required": False,
    }
    Path(path).write_text(json.dumps(evidence, indent=2))
    print(f"[SSD E2E] Store residency after population: {summary}", flush=True)
    return evidence


def test_muirbench_large_two_replays(tmp_path):
    group = os.environ["EC_SSD_GROUP"]
    root = Path(os.environ["EC_SSD_DATASET"])
    counts = validate_dataset(root)
    rows = load_rows(root, "measurement")
    warmup = load_rows(root, "warmup")
    for index, row in enumerate(warmup):
        row["warmup_encoder"] = index % BASELINE["encoder_count"]
    model = os.environ["MODEL"]
    served_model = BASELINE["served_model_name"]
    gpus = os.environ["SSD_E2E_GPUS"].split(",")
    namespace = f"muir-{group}-" + uuid.uuid4().hex
    encoders, pds, controls = [], [], []
    with ExitStack() as stack:
        layout = service_layout(gpus)
        used_ports = set()
        control_ports = []
        contexts = []
        for producer, index, gpu in layout:
            control = reserve_control_ports(used_ports, 1 if producer else BASELINE["pd_tp"])
            control_ports.append(control)
            contexts.append(
                start_vllm_server(
                    model,
                    server_arguments(namespace, producer, control, group),
                    env_dict={
                        "CUDA_VISIBLE_DEVICES": gpu,
                        "EC_GPU_PROCESSOR_TRACE_DIR": str(tmp_path),
                        "VLLM_USE_V2_MODEL_RUNNER": "1",
                        "VLLM_SERVER_DEV_MODE": "1",
                        "VLLM_BATCH_INVARIANT": "0",
                        "MC_TE_FILTERS": service_rdma_device(producer),
                        "MOONCAKE_CONFIG_PATH": os.environ[
                            "EC_SSD_PRODUCER_STORE_CONFIG_PATH"
                            if producer
                            else "MOONCAKE_CONFIG_PATH"
                        ],
                    },
                    label=f"{group} {'E' if producer else 'PD'}{index} PodGPU={gpu}",
                    log_path=tmp_path
                    / "services"
                    / f"{'E' if producer else 'PD'}{index}-gpu{gpu}.log",
                    timeout=BASELINE["start_timeout_seconds"],
                    wait_ready=False,
                    reserved_ports=used_ports,
                )
            )
        servers = stack.enter_context(
            start_service_group(contexts, timeout=BASELINE["start_timeout_seconds"])
        )
        for (producer, index, gpu), server, control in zip(
            layout, servers, control_ports
        ):
            if producer:
                encoders.append(server)
                assert _rpc(server, "ssd_test_arm")
            else:
                pds.append(server)
                controls.append(f"tcp://127.0.0.1:{control}")
        routes = [
            [
                stack.enter_context(
                    _proxy(
                        encoders[e],
                        pds[p],
                        controls[p],
                        tmp_path,
                        e * BASELINE["pd_count"] + p,
                    )
                )
                for p in range(BASELINE["pd_count"])
            ]
            for e in range(BASELINE["encoder_count"])
        ]

        def settled():
            def fetch():
                states = [_rpc(e, "ssd_test_state") for e in encoders]
                return {"states": states}

            return _wait(
                fetch,
                lambda v: all(
                    s["pending_puts"] == s["active_reads"] == s["active_copies"] == s["encoder_gpu"]["pending"] == 0
                    for s in v["states"]
                ),
                timeout=BASELINE["store_drain_timeout_seconds"],
                phase=f"{group}: requests/GET/H2D/PUT drained",
            )["states"]

        metric_servers = [(f"E{i}", e) for i, e in enumerate(encoders)] + [
            (f"PD{i}", pd) for i, pd in enumerate(pds)
        ]

        def run_phase(rows, routes, root, model, phase, output, **kwargs):
            before_phase = settled()
            with observe_phase(metric_servers, phase, tmp_path):
                records, metrics = raw_run_phase(rows, routes, root, model, phase, output, **kwargs)
                after_phase = settled()
            (tmp_path / f"{phase}.evidence.json").write_text(json.dumps(
                {"before": before_phase, "after": after_phase, "summary": metrics}, indent=2
            ))
            return records, metrics

        run_phase(
            warmup, routes, root, served_model, "warmup", tmp_path / "warmup.jsonl"
        )
        settled()
        from gpu_processor_observation import verify_warmup
        proof = verify_warmup(tmp_path, len(warmup),
                              os.environ.get("EC_MM_PROCESSOR_DEVICE", "auto"))
        (tmp_path / "gpu-processor-warmup.json").write_text(json.dumps(proof, indent=2))
        assert proof["passed"], f"Requested processor device was not observed: {proof}"
        population, population_summary = run_phase(
            rows,
            routes,
            root,
            served_model,
            "population",
            tmp_path / "population.jsonl",
        )
        populated = settled()
        if group in ("B", "C"):
            _record_store_residency(populated, tmp_path / "persistence.json")
        replays = []
        for phase in REPLAYS:
            settled()
            reset_local_caches([*encoders, *pds])
            for encoder in encoders:
                assert _rpc(encoder, "ssd_test_begin_replay")
            before = settled()
            assert all(s["cache_items"] == 0 for s in before)
            replay, summary = run_phase(
                rows,
                routes,
                root,
                served_model,
                phase,
                tmp_path / f"{phase}.jsonl",
                route_phase="measurement",
            )
            after = settled()
            output_comparison = compare_outputs(population, replay)
            for row in rows:
                key = row["request_id"]
                if BASELINE["encoder_count"] > 1:
                    assert population[key]["encoder"] != replay[key]["encoder"]
                else:
                    assert population[key]["encoder"] == replay[key]["encoder"] == 0
                assert population[key]["pd"] == replay[key]["pd"]
            encoded = sum(s["encoded_items"] for s in after) - sum(
                s["encoded_items"] for s in before
            )
            load_count = sum(s["load_count"] for s in after)
            mixed_loads = sum(s["mixed_loads"] for s in after)
            if group == "A":
                assert encoded == counts["measurement"]["images"] and load_count == 0
            elif group == "C":
                pass  # Report missing Store coverage; do not abort the replay.
            summary.update(
                {
                    "encoded_images": encoded,
                    "store_loads": load_count,
                    "store_prefetch_before": [s["store_prefetch"] for s in before],
                    "store_prefetch_after": [s["store_prefetch"] for s in after],
                    "store_save_admission_before": [s["save_admission"] for s in before],
                    "store_save_admission_after": [s["save_admission"] for s in after],
                    "disk_only_loads": None,
                    "memory_only_loads": None,
                    "mixed_or_unclassified_loads": mixed_loads,
                    **output_comparison,
                    "loaded_embedding_exact_equal": None,
                    "embedding_digest_validation_performed": False,
                    "per_load_replica_query_enabled": False,
                    "ssd_restore_coverage_verified": False,
                    "store_load_replica_classification": "disabled",
                    "observation_mode": "summary-only",
                    "local_cache_reset_before_replay": True,
                    "cross_encoder_replay": BASELINE["encoder_count"] > 1,
                }
            )
            (tmp_path / f"{phase}.evidence.json").write_text(
                json.dumps(
                    {"before": before, "after": after, "summary": summary}, indent=2
                )
            )
            replays.append(summary)
        from final_acceptance import acceptance
        final_check = acceptance(group, populated, settled(), replays,
                                 counts["measurement"]["images"], counts["warmup"]["images"])
        result = {
            "group": group,
            "final_acceptance": final_check,
            "dataset": counts,
            "population": population_summary,
            "replays": replays,
            "requests_total": len(warmup) + len(rows) * (1 + len(REPLAYS)),
            "synthetic_pressure": False,
            "owner_dram_mib": 8192,
            "baseline": BASELINE,
            "gpus": gpus,
            "model": model,
            "timings_include_observation_hooks": True,
            "gpu_event_timing_enabled": False,
            "detailed_restore_timing_enabled": False,
            "periodic_metrics_scrape_enabled": False,
        }
        (tmp_path / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        # Coverage is reported, never a reason to stop this full ABC run.
