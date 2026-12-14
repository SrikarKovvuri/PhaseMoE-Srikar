# Production schedule correctness and isolated latency

The candidate's native-layout outputs matched the stock wheel on 96 changed-input, poisoned CUDA Graph replays. Each of the 1–8 token shapes was crossed with tile heights 16 and 32 and six route families. The independent CPU oracle reconstructed every sorted assignment, owner, count and padding sentinel. Cases included random distinct routes, shared and disjoint expert choices, repeated expert IDs within a token, negative and out-of-range IDs, and all-invalid routes. Repeated expert IDs are outside the OLMoE top-k contract; the sort specialization still handles them. The raw outputs of this experiment are comparisons of metadata only. Custom top-k probabilities are tested separately, and the historical T1 custom router remains disqualified.

Eighteen additional cases exercised empty owners, ordinary fallback at larger shapes (through T128), dtype/top-k/tiling guards, expert maps, ignored invalid IDs, masked scatter-row output and padded output. Non-contiguous input produced the same native exception from both entry points. The initial test harness assumed that every fallback returned tensors. Its failed archive records the native contiguous-input error; the completed run checks error parity. [Completed checks and randomized measurements](../results/raw/production_metadata.json.gz) · [Initial validation attempt](../results/raw/schedule_probe_initial.json.gz).

| Tokens | Stock GPU µs | Sort candidate GPU µs | Historical builder GPU µs | Stock / sort GPU range | Wall range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 43.01 | 14.34 | 13.31 | 1.735–3.192× | 1.234–1.607× |
| 2 | 41.94 | 15.36 | 13.31 | 2.615–3.264× | 1.463–1.653× |
| 8 | 44.03 | 15.36 | 13.82 | 2.494–3.225× | 1.339–1.556× |

Each row uses medians over five held-out synthetic route seeds. Within each seed 50 randomized paired observations capture graph and eager modes with both clocks. Each operator allocates the three native buffers; inputs and policy are held constant. These isolated synchronized operator samples include launch and replay overhead. The default stock model chooses direct assignment at T1/T2, so the isolated grouped-prep improvement cannot be added directly to those full-block latencies. At T128 the branch calls the stock CUDA implementation: its five per-trial paired graph-event ratios ranged 0.955–1.057× (median 0.992×), with wall ratios 0.973–1.018×. [All 16 shapes and both clocks](schedule_trials.csv).

Run from PhaseMoE with the pinned stock wheel installed and the candidate overlay prepared as described in the [environment instructions](../environment/README.md). Use fresh output paths.

```bash
PYTHONPATH="$RUN/candidate:." "$RT" -m vllm_main_integration.correctness.schedule_probe --out "$OUT/production_metadata.json.gz"
"$RT" -m vllm_main_integration.correctness.report_schedule "$OUT/production_metadata.json.gz" "$OUT/schedule_trials.csv"
```

CUDA 13.5 Compute Sanitizer 2026.4.0.0 was unpacked locally and invoked with memcheck and an error exit code on the same GPU stress runner. The WSL driver refused to initialize the WDDM debugger interface, so the tool collected no memory-access verdict. Host administration settings were left intact. [Sanitizer diagnostic](memcheck.log) · [Attempt archive](../results/raw/sanitized_schedule.json.gz).
