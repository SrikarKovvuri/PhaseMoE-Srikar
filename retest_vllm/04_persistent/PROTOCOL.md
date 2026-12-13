# Persistent workers on the grouped down projection

FC1, SwiGLU and combination run unchanged. Four FC2 controls share the original pinned vLLM BF16 tensor-core tile routine, sorted assignment addresses, routing-weight application, BF16 output and ownership lookup. The static row-major arm launches one CTA per live row/column tile on route-injected cases with known padded sizes. The persistent row-major arm assigns tile p+jW to worker p for a fixed worker count W. Both read the live padded count and fetch the owner from the same native per-tile table. No queue allocation, initialization, atomics or counters are required for this deterministic stride. A second pair of static and persistent kernels visits row tiles before advancing the output column, exposing tile-order effects separately.

On real inputs, the static comparison and stock caller may overlaunch against their safe capacity and check the actual count on the GPU. The worker pool determines the live iteration limit from the device-resident padded count. The synthetic tight static controls take a precomputed tile count only in diagnostic cases, disclosed in each row. Projection and selection precede all genuine routed calls. Full-call allocation and schedule construction retain the original vLLM handoff. The packed reader is a distinct competitor.

Worker counts 12, 24, 48 and 96 race under row-major order on the 40-row-tile cliff using development seeds 0 through 4. The best mean of five median graph-event latencies freezes the worker count. Row and column order then race on those same development inputs. Four BF16 expert configurations per complete arm are selected separately on two held-out-from-confirmation real routing groups. The resulting gates and workload mix follow [experiment 03](../03_within_launch/PROTOCOL.md).

The separate T64 genuine-prefill test flattens the eight captured prompt positions for each of eight requests into a 64-row batch. T64 uses four unchanged controls: functional and model-factory paths with shipped and separately fitted configurations. Each T64 method has the same four-tile budget on development prompt groups. The original T8 five-control set, fitted at T8, is inapplicable here. T64 results report N0/NX and the strongest eligible native comparison. The existing fused and compact routers have no T64 implementation. The raw records retain the factory’s configured CUDA Graph sizes. Exact T64 graph replay is an isolated-block diagnostic whenever that size is absent from the serving capture set. Eager comparisons retain the native dispatch at T64.

```bash
python -m retest_vllm.04_persistent.run --snapshot "$SNAP" --out "$OUT/persistent"
python -m retest_vllm.03_within_launch.report --kind persistent --raw "$OUT/persistent" --out "$OUT/persistent/results"
```
