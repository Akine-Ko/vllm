# Validation evidence

The production Python files match the tested independent artifact byte for
byte; TESTED-OVERLAYS.json records SHA256 values. This branch packages the
change for review; tests were run against the pinned-image artifact, not an
editable install of this worktree.

Image: 05721c25041d, CPU only, network none, user 1002:1002.

- Main suite: `240 passed in 33.32s`.
- Additional suite: `5 passed in 4.56s` (includes 2 existing tests).
- Six/eight-card ABC service CLI parsing succeeded without device execution.
- Extra tests check return during blocked GET, reset/close, and the timing switch.
- Installer: 14561 checksums, overwrite and corruption refusal passed.

Reproduction with the local delivery tree mounted as /delivery:

```bash
docker run --rm --network none --user 1002:1002 --entrypoint /bin/bash \
  -e UV_CACHE_DIR=/tmp/uv-cache \
  -e LD_LIBRARY_PATH=/usr/local/cuda/compat -e VLLM_TARGET_DEVICE=cpu \
  -v /home/akine/workspace/artifacts/cross-encoder-store-ssd-internvl-4gpu-20261214:/delivery \
  -w /delivery 05721c25041d \
  -c 'python3 /delivery/check_qwen_receive_prefetch_cpu_1217.py'
```

For the additional suite, use check_qwen_receive_prefetch_extra_cpu_1217.py.
The main suite ran before the three additional tests were added; running the
current main harness includes those tests as well. No real GPU/RDMA tests or
performance claims. The offline fixtures retain artifact-specific setup and
are not an upstream-ready CI suite. No PR opened or modified.
