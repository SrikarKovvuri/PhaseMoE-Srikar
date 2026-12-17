# Nsight Compute on the RTX 4060 Laptop GPU

**Nsight Compute worked after Windows counter access was enabled.** We recorded 54 kernel launches over three captures using the same three Qwen routing ID arrays as the [H100 study](README.md). The 4060 replay uses generated BF16 weights and activations and synthetic router scales. It compares grouped PhaseMoE (Y) against PhaseMoE with grouping disabled (D). Both use the same 64 × 8 tile and arithmetic. These ratios describe this specific control, without FlashInfer or full-model serving.

![Launch counters and CUDA Graph speedups](results/compute/ada.png)

| Distinct experts | DRAM read reduction | Instruction change | GPU speedup range | Median synchronized wall speedup |
|---:|---:|---:|---:|---:|
| 19 | 53.38% | −65.13% | 2.819–2.875× | 2.591× |
| 54 | 13.21% | −10.98% | 1.150–1.151× | 1.142× |
| 62 | 2.11% | +1.39% | 1.012–1.018× | 1.014× |

At 19 distinct experts, 45 of the 64 assignments repeat an expert. The direct control computes a tile for each assignment. The grouped path identifies a single owner and serves all matching rows from the same weights. One expert holds (1024 × 2048 + 2048 × 512) × 2 bytes = 6 MiB of BF16 weights. Grouped projection reads were within 0.1% of that footprint times the distinct expert count on all nine observations. This is consistent with reading weights once per expert. The counters also include other traffic and cannot identify individual tensors.

The direct path gets some cache reuse too. With 19 experts, the direct down projection's L2 hit rate was about 65%, versus about 12% grouped. It still executed more instructions. With only two repeated assignments at 62 experts, ownership checks cost more instructions than duplicate suppression saved. Only 19 and 54 cleared 1.05× in every timing trial. This small set cannot establish an exact crossover.

**Measurement boundaries.** We sum DRAM bytes and executed instructions for FC1 and FC2 only. Each kernel required nine profiler passes. Trial 2 reversed both arm and input order. Clocks and caches were uncontrolled. Some short reduction kernels reported L2 ratios over 100%, so we exclude those ratios. The separate timing job measures both projections and the weighted sum inside a CUDA Graph with profiling off. It uses three 71-round trials per case with random order within each pair. Speedups are direct median latency divided by grouped median latency per trial, then summarized across trials. Every captured pair matched bit for bit.

[Counter summary](results/compute/summary.csv) · [All kernel metrics](results/compute/kernels.csv) · [Timing trials](results/compute/trials.csv) · [Raw timings](results/compute/timing.jsonl) · [Capture 1](results/compute/trial1/raw.csv) · [Reversed capture](results/compute/trial2/raw.csv) · [Capture 3](results/compute/trial3/raw.csv)

## Access history

The H100 counter probes still failed. The [H100 GPU timelines](README.md) use CUPTI activity records, a separate NVIDIA interface.

| Host | Check | Result |
|---|---|---|
| RTX 4060 Laptop, Windows 621.14, WSL2 | Nsight Compute 2026.4.1, single PyTorch fill | [Initial denial](results/compute/ada_probe.log) → [successful probe](results/compute/trial1/probe.log) |
| H100, driver 620.70.10 | Original CUDA 13.2 image, bundled Nsight Compute 2026.1.1 | [LibraryNotLoaded](results/compute/native.zip) |
| H100, same driver | Nsight Compute 2025.2.1, the version pinned by [GPU MODE](https://github.com/gpu-mode/kernelbot/blob/main/src/runners/modal_runner.py) | [LibraryNotLoaded](results/compute/pin2025.zip) |
| H100, same driver | Explicit profiling request in the image spec, bundled profiler | [LibraryNotLoaded](results/compute/capability.zip) |

## Reproduction

To verify the saved data and regenerate the plot offline from the repository root, run the following commands. Only the plot needs Matplotlib.

```bash
python -m unittest t8_nsight.test_compute
python -m t8_nsight.local_results
python -m t8_nsight.local_plot
```

### RTX 4060

The [NVIDIA WSL requirements](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html) specify that counter access must be enabled by the Windows host. In NVIDIA Control Panel, the setting appears under **Developer → Manage GPU Performance Counters** after selecting **Desktop → Enable Developer Settings**. [NVIDIA's permissions guide](https://developer.nvidia.com/ERR_NVGPUCTRPERM) describes the tradeoff. Allowing all users gives other local processes access too. On a personal machine, only enable this if acceptable and restore the previous setting after profiling. No host policy is changed by these scripts.

Run from the repository root in Ubuntu. The profiler was extracted under the user's WSL cache from NVIDIA's Ubuntu 24.04 package `nsight-compute-2026.4.1_2026.4.1.3-1_amd64.deb` after verifying its SHA-256 against the NVIDIA package index.

```bash
source ~/phasemoe-venv/bin/activate
NCU="$HOME/.cache/phasemoe-ncu/extracted/opt/nvidia/nsight-compute/2026.4.1/ncu"
python -m t8_nsight.local --check
DEST="t8_nsight/.private/ada-$(date +%s)"
python -m t8_nsight.local --ncu "$NCU" --out "$DEST/trial1"
python -m t8_nsight.local --ncu "$NCU" --out "$DEST/trial2" --reverse
python -m t8_nsight.local --ncu "$NCU" --out "$DEST/trial3"
python -m t8_nsight.local_timing "$DEST/timing.jsonl"
```

The [local check](results/compute/ada_check.log) passed for all six arm/input pairs. Grouped and direct outputs matched bit for bit, with relative L2 error below 0.0018 against the independent FP32 calculation. It replays the recorded IDs with generated BF16 weights and activations and synthetic scales. It compares PhaseMoE Y against D, the same tile without grouping. This does not test FlashInfer SM90 or measure the pretrained H100 workload.

Each profiler invocation probes a single fill first. It emits a private `local.ncu-rep`, raw CSV and `local_counters.csv` in a new directory. The parser checks all 18 launches, their stages, the grouping control and byte units. The tracked target logs omit machine-specific paths. Profiling can serialize operations and change cache behavior.

## H100

All three retries reproduced the error on a tiny PyTorch fill. The driver loader selected the native libcuda and the Nsight target library. Explicit driver search paths did not resolve the failure. In the latter two runs, a separate C++ diagnostic returned `cuInit=0` and `cuptiProfilerInitialize=999 CUPTI_ERROR_UNKNOWN` before the MoE benchmark. The capability trial requested profiling in the image, and the worker reported `NVIDIA_DRIVER_CAPABILITIES=all`. These observations locate the failure in profiler initialization. They do not distinguish a host policy, virtualization issue or driver regression. The [older successful H100 profile](../cross_hardware_validation/results/h100/replicate/counters/) concerns a different experiment.

The [probe ledger](results/compute/probes.json) contains archive hashes. Reservations and estimates are conservative budget checks, not invoices. [Settled charges](results/settled.json) cover the four earlier timeline jobs. The three additional probes ended before the full target and left no remote service running. The [launcher](cloud.py) supports `--modes compute` with the original image. The additional switches `--legacy` and `--request-profiling` reproduce the failed alternatives. The default invocation without `--run` only packages source.

On a counter-enabled H100, use the [original setup](README.md#reproduction) and a **new empty** output directory. Keep reports and logs private. The following commands run locally on that GPU host with the original states and weights mounted.

```bash
mkdir out
ncu --clock-control none --cache-control none --csv --metrics dram__bytes_read.sum --launch-count 1 \
  python -c "import torch; torch.ones(1024,device='cuda');torch.cuda.synchronize()"
```

Proceed only if the last command returned a numeric byte count.

```bash
metrics=$(python -c "from t8_nsight.analyze import METRICS;print(','.join(METRICS.values()))")
ncu --profile-from-start off --nvtx --clock-control none --cache-control none \
  --metrics "$metrics" -o out/hardware python -m t8_nsight.target compute
ncu --import out/hardware.ncu-rep --page raw --csv --print-units base > out/hardware.csv
python -m zipfile -c out/compute.zip out/compute.jsonl out/hardware.csv
python t8_nsight/analyze.py out/compute.zip
```

The target verifies the captured inputs and BF16 results around each profiled call. It measures stock FlashInfer, PhaseMoE and the direct control for each of three inputs. A successful capture should contain 30 kernels. Compare the resulting counters with the separate unprofiled event measurements.
