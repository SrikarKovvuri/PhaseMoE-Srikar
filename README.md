# PhaseMoE: small-batch MoE inference

## Paper

[**PhaseMoE: Exploiting Expert Reuse in Small-Batch Mixture-of-Experts Inference**](output/pdf/PhaseMoE.pdf)
([IEEE LaTeX source](paper/PhaseMoE.tex) · [vector figures](paper/figures/)).

For Overleaf, upload `PhaseMoE.tex` and its sibling `figures/` directory together.
The references are in the source. To compile locally from the repository root,
run `tectonic --outdir output/pdf paper/PhaseMoE.tex` with Tectonic 0.17.
The included figures are ready to use.

To check the archived results or redraw the figures, run these commands from
the repository root with Python 3.12. The checks use the standard library.
The figure script uses NumPy 2.1.3 and Matplotlib 3.10.1. Neither step launches
a benchmark or loads model weights.

```sh
python paper/check_results.py
python paper/figures.py
```

The measurements come from [commit a8c9537](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/a8c95376f30d9c045d46ca72c422230d463f2347).
The linked studies document their hardware, dependencies and original commands.

| Paper result | Archived data and protocol |
| --- | --- |
| Profile and early experiments | [Stage durations](vllm_main_integration/profiling/kernel_stages.csv), [profile setup](vllm_main_integration/REPRODUCE.md), [early controls](investigation/raw_results/controlled-ablations.json), [retests](retest_vllm/REPRODUCE.md) |
| Routing and scheduling | [Overlap sweep](implicit_grouping/REPRODUCE.md), [standalone comparison](retest_vllm/05_metadata/fixed_mix.csv), [pretrained routes](qwen35_validation/REPRODUCE.md), [matched readers](execution_study/REPRODUCE.md) |
| Block timing and correctness | [Eight-wide tiles](t8_dispatch/REPRODUCE.md), [180 cases](t8_parity/results/blocks.csv), [grouping ablation](t8_nsight/results/latency.csv), [laptop memory counters](t8_nsight/COMPUTE.md) |
| Full-model serving | [Runtime and quality checks](t8_parity/REPRODUCE.md), [stock first](t8_parity/results/serve_pairs.csv), [PhaseMoE first](t8_parity/results/repeat_pairs.csv) |

## H100 decode experiments

The [Qwen3.5 serving study](t8_parity/README.md) measured **7.91% and 5.17%
higher throughput** than automatic vLLM at concurrency eight on two H100
allocations. First-token latency varied and some generated responses differed.
The [GPU timeline and controls](t8_nsight/README.md) show where the time went
on three captured inputs. With 62 distinct experts, most of the 15.0 µs block
saving remained after giving FlashInfer a free route map and the same reduction.
With 19 distinct experts, turning off grouping inside PhaseMoE cost 52.0 µs.

[Offline replay viewer](t8_nsight/results/explore.html) ·
[Competitive baselines](execution_study/README.md) ·
[Eight-row dispatch](t8_dispatch/README.md) ·
[Initial serving results](t8_serving/README.md) ·
[Opt-in patch draft](t8_parity/upstream/README.md)

## Original midpoint and experiment history

The root project preserves the conservative midpoint checkpoint, which establishes
and characterizes an OLMoE-shaped MoE baseline.
The team's second-half research is to independently design, implement and evaluate
GPU execution strategies for uneven expert workloads. No proposed optimization or
optimization speedup is part of that baseline checkpoint.

The original brute-force fusion experiment is separately available in
[approach_1_individual_kernel_fusion](approach_1_individual_kernel_fusion/README.md),
with its original source, tests, raw measurements, and an isolated runner. It is a
historical attempt with negative results, not a finished research contribution.
The commands below run the root baseline; approach-specific commands are in that
folder's README. Neither package imports the other.

The separate [implementation and performance investigation](investigation/README.md)
audits that attempt with independent correctness checks, controlled experiments,
and profiling. It preserves the original kernels and labels diagnostic code separately.

The [occupancy-specialized down-projection experiment](occupancy_specialized_down/README.md)
tests M=1..64 tokens per expert against tuned grouped baselines on the local RTX 4060.
No tested specialization passed the three-trial repeatability threshold; its
[report](occupancy_specialized_down/reports/report.md) includes the complete table,
plot, raw measurements and reproduction commands. It is isolated from the midpoint.

The [mixed-batch bucketing report](mixed_batch_bucketing/results/report.md) compares
one grouped down GEMM with precomputed exact-count buckets on two synthetic mixes
and six first-layer prefill routes. One launch finished sooner in every mixed
trial, including when each bucket used its own tuned tile.

The [complete expert-block study](block_study/REPORT.md) measures routing preparation,
direct assignment indexing, and token-count dispatch on the local RTX 4060 Laptop.
Each approach has its own implementation, frozen configurations and measurements:

- [Fused metadata preparation](metadata_fusion/README.md)
- [Direct-indexed expert execution](direct_indexed/README.md)
- [Token-count dispatch](adaptive_execution/README.md)

The study also includes [controlled grouped-GEMM scaling](block_study/SCALING.md),
a [matched and tuned vLLM comparison](production_baseline/README.md), and
[commands for reproducing the measurements](block_study/REPRODUCE.md).

The [16-to-17 assignment cliff study](occupancy_cliff/README.md) tests how much
of a row-tile boundary survives production tuning. On the RTX 4060 Laptop,
the best full-block configuration selected for each shape from 57 candidates
took 41–43% longer across five trials for 6.25% more useful work. A separate
control holds the batch at 512 assignments and varies the number of experts
that cross the boundary.

The [router-generated schedule experiment](router_generated_schedule/README.md)
compares the complete routed layer against vLLM. On remixed decode requests
its tuned packed candidate measured 1.052× by graph events and 1.043× by
synchronized graph wall time. The [matched vLLM retests](retest_vllm/README.md)
add the missing standalone schedule builder and evaluate six expert-execution
ideas. On the original high-overlap T8 decode batches, specializing the
builder saved 47.1 µs and placing that same builder inside the router saved
a further 6.7 µs per layer. On the remixed batches the respective savings
were 38.0 and 0.2 µs. [Builder measurements](retest_vllm/baseline/README.md).

The [Phase 1 vLLM integration study](vllm_main_integration/README.md) replays trained
OLMoE layers 0, 8 and 15 on a pinned vLLM main build. It separates the effect of
grouping two tokens from faster metadata construction and router fusion, tests a
guarded 62-line production patch, and measures a competing upstream CUDA change.
The [reproduction guide](vllm_main_integration/REPRODUCE.md) includes the local
benchmarks and the planned Columbia GPU and full-model serving runs.

The [Phase 1.5 implicit grouping study](implicit_grouping/README.md) tests whether
expert kernels can find shared rows directly from top-8 IDs. On 60 trained
two-token OLMoE cases the owner averaged 1.079× over tuned vLLM and 1.078× on
repeat. The existing standalone builder performed similarly. The study also
tests synthetic 128- and 256-expert shapes and a small native dispatch change
that regressed on disjoint routes.

[Phase 2](cross_hardware_validation/) compares the same workloads on L40S
and H100, including complete OLMoE serving. The strongest grouping gains were
on synthetic 256-expert batches. The verified L40S serving gain was 0.29%
at concurrency two.

[Phase 3](qwen35_validation/) tests the original BF16 Qwen3.5-35B-A3B
checkpoint on H100. At eight decode rows, implicit grouping sped up the
complete MoE block by 8.84% and 9.63% over unchanged Triton on two GPUs.
Its advantage over a separate schedule builder was 0.43% and 0.60%.
Automatic vLLM already grouped experts with FlashInfer. Full-model
generation differed across backends, limiting the production claim.

## What is implemented

- OLMoE-1B-7B dimensions: 64 experts, top-8 routing, hidden width 2048,
  intermediate width 1024; selected top-k probabilities are not renormalized.
- Independent FP32 token-wise oracle and an expert-loop PyTorch reference.
- A fixed Triton grouped-GEMM baseline with a separate output reduction.
- Deterministic uniform, balanced and skewed synthetic routing; occupancy counts/histograms.
- Baseline correctness tests, eager latency measurement, basic stage profiling and plots.

All active experts use the same grouped projection path. The retained baseline
is extracted from the existing grouped implementation, not a new optimization.
Its gate/up stage computes both projections and SiLU multiplication in one launch;
its down projection materializes every routed row before output reduction.
The root baseline has no selectable strategy, threshold policy, alternative
dispatcher or tuning tool.
See [baseline design](docs/baseline-design.md) for the exact scope and limitations.

The PyTorch reference loops over experts; it is **not** a grouped-GEMM implementation.
The custom Triton baseline is a reproducible starting point, not an established
production-performance standard or the team's final kernel design.

## Setup and correctness

Python 3.10+ is required. Install the appropriate PyTorch build in an isolated environment.
For CPU development:

```sh
python -m venv .venv
# Activate the environment for your shell.
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,plots]"
python -m pytest -q
python -m phasemoe.benchmark --preset tiny --device cpu --tokens 1 8 \
  --warmup 1 --repetitions 3 --output runs/cpu-smoke.json
```

CPU tests skip GPU cases and do not require Triton. No checkpoint is downloaded.
For the validated Linux/WSL CUDA stack, install CUDA PyTorch first, then the GPU extra:

```sh
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev,plots,gpu]"
python -m pytest -q
bash scripts/run_midpoint.sh runs/midpoint
```

Exact development versions are in [requirements/validation-linux.txt](requirements/validation-linux.txt).
The runner executes tests, 18 BF16 cases (T=1/8/128, three routing distributions,
two baselines), basic stage profiling and figures. It does not install packages or submit jobs.
The [cluster guide](docs/cluster-runbook.md) explains the Slurm template.

## Individual experiments

```sh
python -m phasemoe.benchmark --preset olmoe --device cuda --dtype bfloat16 \
  --tokens 1 8 128 --distributions uniform balanced skewed \
  --backends torch triton_grouped --warmup 20 --repetitions 100 \
  --output runs/baseline.json
python -m phasemoe.profiling --tokens 8 --warmup 20 --repetitions 100 \
  --output runs/profile.json --trace runs/trace.json
python -m phasemoe.plots runs/baseline.json --output runs/figures
```

Full-block timing includes route packing, grouped projections, activation,
allocation and weighted output reduction. It excludes router logits/top-k,
attention, normalization and model loading. Inputs, weights and routes are synthetic;
small token counts are not actual decode and large counts are not model prefill.
Both synchronized wall time and CUDA-event samples are retained. Isolated stage
medians must not be summed into an end-to-end latency claim.

## Midpoint evidence and remaining work

Read the [midpoint report](reports/midpoint-report.md), [PDF](reports/midpoint-report.pdf),
[Word draft](reports/midpoint-report.docx), and [evidence index](reports/README.md).
Preliminary measurements use a power-constrained RTX 4060 Laptop under WSL2.
They characterize this baseline; they do not establish target-GPU performance or
validate any future optimization. Raw samples, correctness tolerances, hardware,
source hashes and dirty-tree status are recorded. Measurements collected during
the restructure retain their original metadata; use the recorded source hashes
and the checkpoint files, not the parent Git revision alone, to identify that code.

The [research plan](docs/experiment-plan.md) covers target-GPU replication,
stronger external baselines, real routing data, and independent kernel exploration.
Fusion scope, execution strategies and scheduling policy remain open decisions.

## Important Links
- [Repository](https://github.com/SrikarKovvuri/moe-kernel-inference)
- [OLMoE paper](https://arxiv.org/abs/2409.02060)
- [OLMoE configuration](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/6d84c48581ece794365f2b8e9cfb043c68ade9c5/config.json)
- [Triton grouped-GEMM tutorial](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)
