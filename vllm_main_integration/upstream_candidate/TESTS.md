# Replaying the proposed upstream tests

The local production branch `phasemoe/small-batch-349acd6` is based on `349acd674cd14ca3e41774ebf9e6b134bb35bd07`. Its production-only commit `d9dbed6fdcf3b0cfdb7dfc72d6d9a27eae4d2447` contains 62 added lines across two files. The tests add 53 lines in a separate file. The local branch tip including the tests and their regular-source file mode is `e0c78cda02298786b3b3b1542573d7d0ded9e834`.

Apply the two patches from the PhaseMoE root to a fresh checkout of the pinned upstream revision. Verify that pytest imports the candidate from the isolated overlay as in the [environment instructions](../environment/README.md). The test skips devices outside the guarded SM89 architecture.

```bash
PHASEMOE_ROOT="$PWD"
git -C "$RUN/vllm" apply "$PHASEMOE_ROOT/vllm_main_integration/patches/small-align.patch"
git -C "$RUN/vllm" apply "$PHASEMOE_ROOT/vllm_main_integration/patches/small_align_tests.patch"
"$RT" vllm_main_integration/environment/overlay.py "$RUN/vllm" "$RUN/candidate"
PYTHONPATH="$RUN/candidate:." "$RT" -m pytest -q vllm_main_integration/upstream_candidate/test_small_align.py
```

The copy run from PhaseMoE is identical to the proposed `tests/kernels/moe/test_small_align.py` in the local vLLM branch. Six cases replay a graph with changed expert IDs and poisoned outputs. Two cases intercept any accidental fast-path call on the fallback paths. The more extensive [schedule stress harness](../correctness/SCHEDULE.md) tests maps, dtypes, scatter outputs, larger shapes and independent metadata reconstruction.

The isolated candidate overlay passed all eight tests on the RTX 4060 Laptop GPU in 27.63 seconds with pytest 9.2.0 and plugin autoload disabled. The vLLM production commit is `d9dbed6fdcf3b0cfdb7dfc72d6d9a27eae4d2447`; the local candidate branch, including tests, ends at `e0c78cda02298786b3b3b1542573d7d0ded9e834`. The tests-only patch adds 53 lines separately from the 62 production lines.
