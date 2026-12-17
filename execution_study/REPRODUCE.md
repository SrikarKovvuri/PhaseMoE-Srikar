# Evidence and reproduction

## What ran

The new CUDA study measures BF16 expert execution in isolation. [bench.py](bench.py) uses the same materialized gate/up projection, common Triton SwiGLU, weighted down projection and Torch sum throughout. [ops.py](ops.py) extracts the pinned vLLM projection and alignment kernels by source hash. It substitutes a narrow int32 launch wrapper for PyTorch stable ABI registration, with the upstream CUDA kernels, block sizes, shared memory and streams. [SGLang provenance](prior_art/PRIOR_ART.md) describes its NVRTC and Triton adapters. The SM90 diagnostic enables the upstream pairwise launch flag. The primary T8 SGLang path uses the CUDA histogram. This comparison excludes server overhead, the router, shared expert, attention, network and request scheduling. The separate [archive study](archived/README.md) includes complete MoE blocks.

- Every row has eight distinct live experts. The two custom algorithms use their validated live-row contracts. The new ballot reader is experimental, T8-only, and excludes invalid IDs, padding, quantization, expert mapping and model parallelism. The added larger hidden dimension is an isolated kernel experiment. Existing production guards were left intact.
- At T ≤ 8 and E256, route IDs come from held-out request groups 0–4 at layers 0, 19, 39, 9 and 29 respectively at decode steps 1, 64 and 128. Smaller T uses the leading rows of these groups. This is a deliberate truncation. It does not reproduce re-generation at that concurrency. The late summary averages steps 64 and 128 within each group, then takes the median paired ratio across five groups. The two steps are also published separately. Only route identities are pretrained. Scores, activations and weights are deterministic synthetic data. Each expert bank is initialized once per shape. Different GPU software stacks can give different seeded tensors. All arms within each trial share the very same buffers.
- The share0, share2 and share8 controls give each token 0, 2 or 8 common experts with otherwise disjoint slots. The matching seeds retain the activations and scores while changing routes within a trial. Uniform uses independent without-replacement top-8 samples. Custom paths are never extrapolated to larger T. A separate stock descriptor call checks the vLLM rule. Direct and native names mean forced path at the stated tile, not measured automatic framework defaults.
- Six candidate configurations per path and shape, selected on separate development timings and frozen across evaluation routes. The shared tile is 16×64×128 with group size 1, four warps and three stages. [Selected configurations](results/choices.csv) use zero-based indices into each raw manifest. The cached arms inherit their parent tile. Free reuses an explicit descriptor rebuilt outside timing whenever the routes change. The second SGLang path and free oracle are diagnostics excluded from production rankings. The forced SGLang arm is chosen as the opposite of the M16 path. Its implementation can coincide with the selected path at M32.
- Evaluation uses seven shuffled rounds per trial, one stream, CUDA Graph replay, GPU events and a host clock ending after synchronization. Both clocks include every operation, including the count fill or alignment unless explicitly marked cached or free. Alignment timing uses 64 consecutive operations captured inside one graph divided by 64. Five paired trials share one allocation per device. The minimum and maximum across trials are descriptive, not independent-hardware confidence bounds. A win of practical interest must reach 1.05× on both clocks in all five pairs. The CSV wins field counts ratios ≥1, including exact ties. Do not infer deployment-level certainty from sub-percent differences.
- Development and evaluation use different timing passes. In the original three local sweeps, trial 0 shares a seed with development and three cells reuse the same route matrix (T1 share0, T32 and T64 uniform). The T8 evaluation routes differ from development. [Headline sensitivity](results/headline.csv) omits trial 0 in the last column. Follow-up probe runs separate the seeds. The 4060 main result uses the initial completed sweep, with its separate probe retained as a repeat. Cloud arms were measured together with the probe. The 4060 probe uses the narrower bank only.
- Before each comparison we poison projection and reduction destinations and replay with the current IDs. The independent FP32 reference uses per-request indexed weights, disables TF32, and emulates BF16 storage at intermediate boundaries. FC1, weighted FC2 at every original assignment and summed output must have relative L2 below 0.02 and maximum absolute difference below 0.03. Schedule checks cover slot identity, expert assignment, row count, padding and the multi-tile case. The largest recorded evaluation relative L2 was 0.002132 across 10,565 graph checks. This establishes numerical agreement at this boundary only.
- [qwen.jsonl](results/qwen.jsonl) is the **interrupted local pilot**. The original verifier expected one tile per expert on T32 development routes. It aborted before a T32 result. We generalized the verifier to sum rounded expert counts and replaced this pilot with a fresh complete timing pass. Only its separate CUPTI records are used. [Activities](results/activities.csv) sorts events and uses complete sequences ending in a reduction. Some traces omit boundary activities. Large serial-order drift in the common activation flags T2 share8, T3 trace64, T4 share0 and T8 share0. Disregard cross-method durations on those rows. All 4060 clocks were unlocked. Trial-level telemetry is a snapshot, not a guarantee of frequency throughout a trial.
- The archived [hardware counters](HARDWARE.md) and [reader accounting](READER.md) are distinct evidence on other inputs. No privileged hardware settings were changed.

## Offline checks

From the repository root, use Python 3.12 with assertions enabled. Matplotlib is required for figures. No cloud calls are made here.

~~~sh
python execution_study/reduce.py
python -m unittest execution_study.test_results
python execution_study/reader_tiles.py
python execution_study/reanalyze_hardware.py
python execution_study/archived/crossover.py
python execution_study/archived/check_reduction.py
python execution_study/archived/plot.py
python execution_study/chart.py
python execution_study/local_figure.py
~~~

[Raw directory](results/) contains primary, dimensions, experts and probe JSONL from the 4060 plus compressed h100 and l40s records. Each file starts with software versions, pins, GPU, tile list and arguments. Each measurement row includes IDs, seed, per-graph correctness, telemetry and raw timings in randomized insertion order. Timing arrays are [GPU µs, synchronized wall µs]. The reducer checks completion, exact coverage and repetitions, recorded route identity, selected tiles, dispatch, timing permutations, finite positive metrics and saved correctness gates. Map and pairwise include both primitive and aggregate cases. The reference/candidate convention always divides reference latency by candidate latency. A ratio of 1.10 means 10% speedup, or 9.09% less time.

## Local CUDA reproduction

Use a fresh Linux CUDA environment. The 4060 measurements used Ubuntu on WSL2, driver 621.14, Python 3.12, Torch 2.9.0+cu128, Triton 3.5.0 and nvcc 12.6.85 with matching runtime and CCCL headers. Set CUDA_HOME to the toolkit root. Use an unused output directory. The vLLM checkout needs only two files. Source hashes are enforced by ops.py.

~~~bash
export PYTHONPATH=. OMP_NUM_THREADS=1
export PHASE_VLLM="$(mktemp -d)"
pin=349acd674cd14ca3e41774ebf9e6b134bb35bd07
for src in vllm/model_executor/layers/fused_moe/fused_moe.py csrc/moe/moe_align_sum_kernels.cu
do
  mkdir -p "$PHASE_VLLM/$(dirname "$src")"
  curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$pin/$src" -o "$PHASE_VLLM/$src"
done
out="$(mktemp -d)"
python execution_study/bench.py --out "$out/primary.jsonl" --prime 0.08 --tokens 32 64 8 7 6 4 3 2 1 9 12 16
python execution_study/bench.py --out "$out/dimensions.jsonl" --prime 0.08 --tokens 8 4 2 --geometry 256,3072,1024 256,2048,1024 256,3072,512
python execution_study/bench.py --out "$out/experts.jsonl" --prime 0.08 --tokens 8 4 2 --geometry 64,2048,1024 128,2048,1024
python execution_study/bench.py --out "$out/probe.jsonl" --probe --prime 0.08 --tokens 8
python execution_study/bench.py --out "$out/qwen.jsonl" --profile --tokens 1 2 3 4 6 7 8
~~~

For fresh timings put the files in a **separate copy** of this study's results directory. Run the reducer with the stage names to analyze, for example `python execution_study/reduce.py primary dimensions experts probe`. The qwen file supplies only profiling data. The published evidence need not be overwritten.

## Bounded Modal runs

The [launcher](cloud.py) reuses the existing [pinned image](../cross_hardware_validation/modal/launch.py) and sends only the listed sources and the bank of routing records. It requests one GPU once per invocation with retries disabled. GPU stack was Torch 2.14.0+cu132, Triton 3.8.0, CUDA 13.2.78 and driver 620.70.10. The remote command is equivalent to the following on either GPU with the same sources and environment.

~~~sh
python execution_study/bench.py --out raw.jsonl --probe --prime 0.025 --tokens 8 --geometry 256,2048,512 256,3072,1024
~~~

Only for an authorized paid reproduction with a fresh results folder, configured Modal CLI and PHASE_VLLM, the two entry points are `python execution_study/cloud.py h100` and `python execution_study/cloud.py l40s`. Existing result names are protected. The project-specific spending guard uses the larger of observed workspace usage and the historical starting amount plus new estimates. It holds an extra $0.50 against a $15 cumulative ceiling. Do not treat the historical ledger as a current account balance.

Both [jobs](results/checks.json) stopped with zero active workers. H100 took 39.21 client seconds and L40S 49.24. Workspace metered cost was $13.0916 before and $13.18 at the first post-run check, with $0 billed. The conservative estimate including a minute per job is $0.201 before credits. Metering can lag. No further GPUs were rented.

