# How much of the 16-to-17 cliff survives production tuning?

On the RTX 4060 Laptop, the shape-tuned **public vLLM 0.11.2 expert block took 2.251 ms at 16 assignments per expert and 3.201 ms at 17**. The paired increase was **938 µs, or 41.5%** across five held-out trials (41.2–42.6%). Four extra input tokens increased useful projection work by only 6.25%. Of the excess latency above proportional work in the original fixed-tile PhaseMoE block, **45.5% survived** in the public block after searching 57 production configurations independently on each side. [Raw confirmation](raw/focused_confirm.json.gz) · [Frozen configurations](focused.json) · [Trial estimates](results/focused_trials.csv).

| Implementation, same five trials | 16 rows/expert | 17 rows/expert | Paired increase | 17/16 ratio, trial range | Excess over proportional work |
|---|---:|---:|---:|---:|---:|
| PhaseMoE full block, original fixed tile | 2,354 µs | 4,190 µs | +1,882 µs | 1.798× [1.790, 1.804] | +1,733 µs |
| Public vLLM full block, prior 4060 tuning table | 2,262 µs | 4,031 µs | +1,800 µs | 1.793× [1.790, 1.817] | +1,661 µs |
| Public vLLM full block, 13-candidate search | 2,241 µs | 3,270 µs | +1,028 µs | 1.454× [1.445, 1.464] | +886 µs |
| **Public vLLM full block, 57-candidate search** | **2,251 µs** | **3,201 µs** | **+938 µs** | **1.415× [1.412, 1.426]** | **+796 µs** |
| Production down projection alone, 13-candidate search | 766 µs | 1,041 µs | +288 µs | 1.382× [1.373, 1.421] | +242 µs |
| Production down projection alone, 57-candidate search | 698 µs | 1,050 µs | +372 µs | 1.522× [1.484, 1.544] | +327 µs |

Timings are CUDA Graph event microseconds per supplied-routing call. Each level is the median of five trial medians. Changes and ratios pair observations **within each randomized round** and then take the median within and across trials, so subtracting the two displayed levels can give a different result. For a round with measured latencies `L` at 16 and `H` at 17, excess is `H − (17/16) × L`. Retention divides each trial's excess by that of its simultaneous fixed-tile PhaseMoE control before taking the median. The 796 µs measures the departure from proportional scaling. An alternative kernel would have to demonstrate how much of that time it can recover. [Methods and both clocks](FOCUSED.md).

The absolute down-projection times explain the larger ratio after the wider search. The new tile made the 16-row case faster on every fresh seed, while the two 17-row choices performed similarly. Selecting for low latency at each shape can make a boundary look steeper. For the public full block, synchronized eager wall time also showed the jump, **+948 µs, or 33.6%** (29.3–36.3%). [Round timings](raw/focused_confirm.json.gz).

## Move assignments without increasing work

Start with 64 tokens routed top-8 to 32 experts, exactly 16 assignments to each. Moving one slot between experts leaves the donor with 15 and the recipient with 17. The batch still has 512 assignments, the same activations, route weights, active experts and projection FLOPs. With a fixed 16-row tile, each such pair adds one productive row tile. The vLLM GPU alignment output confirmed these counts.

| Experts crossing from 16 to 17 | 0 | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Productive 16-row tiles | 32 | 33 | 36 | 40 | 48 |
| Public block, extra µs at fixed config | 0 | +66 | +229 | +462 | +921 |
| Isolated vLLM down, extra µs at fixed config | 0 | +19 | +78 | +151 | +300 |

With just one crossing, the public-block increase was positive in all five trials (+34 to +72 µs). The final column holds the all-16 configuration fixed. Independently tuning the half-15/half-17 mixture in the 13-candidate study still left a **614 µs** increase in the public block and **172 µs** in isolated down versus the independently tuned, balanced batch, at identical token and assignment counts. The size of the penalty therefore depends on how many experts cross and which tile the runtime uses. [Fixed-config checks and trial ranges](dose/analysis.md) · [Shape-tuned controls](results/analysis.md).

## Where the time goes

At 32 active experts the down weights occupy 128 MiB, and gate/up plus down occupy 384 MiB, at both occupancies. The BF16 matrices use input width 2,048 and intermediate width 1,024. With 16-row tiles, the balanced cases require 32 and 64 productive row tiles, respectively. At 17 rows, the 32-row alternative needs only 32 productive tiles, although it still pads the 544 assignments to 1,024 rows. vLLM launches a grid with spare capacity, so the number of launched CTAs and the number doing useful matrix work differ. With the other tile parameters held fixed, switching to a 32-row tile on **both** sides almost flattened the measured down-projection ratio (1.000×), at a cost of increasing 16-row latency from about 760 to 1,080 µs. Both wider-search production winners chose 16-row tiles at 16 and 32-row tiles at 17. [Controlled tile comparisons](results/cliff_summary.csv) · [Selected M/N/K, grouping, warps and stages](focused.json).

A separate CUPTI trace of the **13-candidate** public configuration located most of the increase in the two grouped GEMMs. Gate/up took 1,298 → 1,614 µs, down took 690 → 818 µs, and expert alignment took 43 → 46 µs. All 16 instrumented replays launched six kernels. This single-seed diagnostic used a separate profiling pass. Memory traffic, cache-hit rates and warp utilization remain unmeasured. [Per-kernel timeline](PROFILE.md) · [GPU counter access record](../production_baseline/raw/nsight_compute.json).

## How local is the cliff?

In the initial search, at 32 active experts the paired public block changes were **+42 µs at 15→16, +1,055 µs at 16→17, and −74 µs at 17→18**. The public 17/16 ratio was 1.37×, 1.46×, 1.46× and 1.42× at 8, 16, 32 and 64 active experts respectively. A second jump appeared at 32→33 in the initial search. The 57-candidate follow-up targeted the 16→17 boundary at 32 active experts only. [All neighboring slopes, per-trial ranges and shapes](results/analysis.md).

The six archived first-layer prefill traces each contain at least one expert at 16 or 17. Across 372 active expert/prompt observations, seven experts had 16 assignments, six had 17, and 40 fell between 15 and 18 inclusive. Only three traces contain both 16 and 17. These counts put the balanced stress test in context. Measuring savings on real prompts requires timing their actual mixed routes. [First-layer routes](../investigation/inputs/first-layer-routes) · [WikiText routes](../investigation/inputs/wikitext-routes).

![Held-out full-block and down-projection latency at 15, 16, 17 and 18 assignments per expert, from the initial search](results/cliff.svg)

## What was measured

- All backends receive the same synthetic BF16 activations, expert weights, eight distinct expert IDs per token and FP32 routing probabilities. The larger balanced route retains every earlier token's inputs and assignments and adds four tokens at 32 active experts. A new held-out seed changes the active set and ordering. The weight bank stays resident. These workloads isolate an OLMoE-shaped expert block. The incremental cost on a real request depends on its layer-by-layer histogram.
- The full block begins with supplied routes and includes routing metadata construction, gate/up, SwiGLU, down and weighted reduction. The public arm calls the installed stock vLLM API with its native weighting and rounding. Each down-only run starts from the same prepared intermediate, times the actual grouped projection and verifies outputs in original assignment order under the project's staged BF16 contract. Router, attention and model loading fall outside both timings. [Public adapter and parity check](production.py) · [Primary harness](run.py).
- We trained each scope independently. The initial screen used 13 vLLM and 12 PhaseMoE configurations at 14 shapes with training seeds 101 and 202. Confirmation used five separate seeds and 24 randomized paired rounds each. The 57-candidate search used two new training seeds, followed by 32 rounds on five further held-out seeds. Every timed arm was warmed up. The same stream ran all variants, and the harness recorded CUDA events and synchronized wall latency. Exact configurations, schedules, checks, source hashes and telemetry accompany the samples. [Primary protocol](PROTOCOL.md) · [Wider search](FOCUSED.md) · [Original fixed-tile evidence](historical.md).
- Numerical checks compared the full block and isolated down against independent references. The public API and unmodified stock kernel harness also agreed bit-for-bit under the same configuration. The focused confirmation passed 70 eager checks, 70 graph checks and 30 public parity entries including repeated configurations. [Raw focused checks](raw/focused_confirm.json.gz).
- The local runs used an RTX 4060 Laptop, WSL2, Python 3.12.3, driver 621.14, PyTorch 2.9.0+cu128, Triton 3.5.0, vLLM 0.11.2. During the wider confirmation, P0 samples spanned 720–1,890 MHz, 25.6–35.0 W and 48.6–51.3 °C. Clocks were dynamic. A separate 91-sample power-reason log covered part of the initial confirmation. It recorded a software power cap in 77 samples and software thermal slowdown in two. Pairing compares methods under the same run conditions. [Wider-run telemetry](raw/focused_confirm.json.telemetry.csv) · [Primary telemetry](raw/confirm.json.telemetry.csv) · [Power-reason samples](raw/confirm-power.csv).

## Reproduce

Run from the repository root on Linux/WSL with an NVIDIA GPU. For a fresh environment, install the complete pinned public API. Resolve the wheel location from the actual import, which also works in a layered environment.

```bash
python3.12 -m venv /tmp/phasemoe-cliff
RT=/tmp/phasemoe-cliff/bin/python
"$RT" -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
"$RT" -m pip install vllm==0.11.2 transformers==4.57.1 numpy==2.2.6 matplotlib==3.11.2 pytest
WHEEL=$("$RT" -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).resolve().parents[1])')
OUT=$(mktemp -d)
"$RT" -m pytest -q occupancy_cliff/test_routes.py
```

The following commands select on the original training seeds, freeze the choices and then run the held-out comparisons. To evaluate the archived choices directly, pass `occupancy_cliff/frozen.json` or `occupancy_cliff/focused.json` as the corresponding frozen file.

```bash
"$RT" -m occupancy_cliff.run train --wheel "$WHEEL" --output "$OUT/train.json.gz" --frozen "$OUT/frozen.json"
"$RT" -m occupancy_cliff.run confirm --wheel "$WHEEL" --output "$OUT/confirm.json.gz" --frozen "$OUT/frozen.json"
"$RT" -m occupancy_cliff.run dose --rounds 32 --wheel "$WHEEL" --output "$OUT/dose.json.gz" --frozen "$OUT/frozen.json"
"$RT" -m occupancy_cliff.focused train --wheel "$WHEEL" --primary "$OUT/frozen.json" --output "$OUT/focused_train.json.gz" --frozen "$OUT/focused.json"
"$RT" -m occupancy_cliff.focused confirm --wheel "$WHEEL" --primary "$OUT/frozen.json" --frozen "$OUT/focused.json" --output "$OUT/focused_confirm.json.gz"
"$RT" -m occupancy_cliff.profile_public --wheel "$WHEEL" --frozen "$OUT/frozen.json" --output "$OUT/profile.json.gz" --report "$OUT/profile.md"
"$RT" -m occupancy_cliff.analyze confirm "$OUT/confirm.json.gz" "$OUT/primary"
"$RT" -m occupancy_cliff.analyze dose "$OUT/dose.json.gz" "$OUT/dose"
"$RT" -m occupancy_cliff.focused_report --raw "$OUT/focused_confirm.json.gz" --out "$OUT/focused_trials.csv"
"$RT" -m occupancy_cliff.plot --raw "$OUT/confirm.json.gz" --output "$OUT/primary/cliff.svg"
```

The GPU archives and clock logs are in [raw](raw). The named wheel-discovery failure there contains zero measurement rows and is excluded from every result. The [initial study](results/analysis.md), [fixed-work series](dose/analysis.md), and [wider-search confirmation](FOCUSED.md) link to their per-trial data.
