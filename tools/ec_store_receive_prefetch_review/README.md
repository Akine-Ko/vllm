# Pinned-image review baseline

This branch records the CPU-tested runtime artifact targeting image
05721c25041d / build 899943466f, based on ec-ssd-qwen36-gpuprocess-1217.
It is a review branch, not an update to the existing Store PR.

The first commit captures the previously uncommitted memfd/prefetch baseline.
The next commit isolates receive-thread submission. Offline test fixtures
are preserved here from the artifact; they are not presented as upstream CI.
Do not run bare repository pytest and infer that it reproduces the pinned
image validation. See VALIDATION.md in the next commit for exact evidence.
