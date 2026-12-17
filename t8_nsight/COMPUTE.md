# Nsight Compute counter access

No hardware counter samples were recovered for the PhaseMoE T8 comparison. The [GPU timelines](README.md) use CUPTI activity records. Hardware-counter profiling uses a separate NVIDIA interface.

| Host | Check | Result |
|---|---|---|
| RTX 4060 Laptop, Windows 621.14, WSL2 | Nsight Compute 2026.4.1, single PyTorch fill | [ERR_NVGPUCTRPERM](results/compute/ada_probe.log) |
| H100, driver 620.70.10 | Original CUDA 13.2 image, bundled Nsight Compute 2026.1.1 | [LibraryNotLoaded](results/compute/native.zip) |
| H100, same driver | Nsight Compute 2025.2.1, the version pinned by [GPU MODE](https://github.com/gpu-mode/kernelbot/blob/main/src/runners/modal_runner.py) | [LibraryNotLoaded](results/compute/pin2025.zip) |
| H100, same driver | Explicit profiling request in the image spec, bundled profiler | [LibraryNotLoaded](results/compute/capability.zip) |

## RTX 4060

The [NVIDIA WSL requirements](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html) specify that counter access must be enabled by the Windows host. In NVIDIA Control Panel, the setting appears under **Developer → Manage GPU Performance Counters** after selecting **Desktop → Enable Developer Settings**. [NVIDIA's permissions guide](https://developer.nvidia.com/ERR_NVGPUCTRPERM) describes the tradeoff. Allowing all users gives other local processes access too. On a personal machine, only enable this if acceptable and restore the previous setting after profiling. No host policy is changed by these scripts.

Run from the repository root in Ubuntu. The profiler was extracted under the user's WSL cache from NVIDIA's Ubuntu 24.04 package `nsight-compute-2026.4.1_2026.4.1.3-1_amd64.deb` after verifying its SHA-256 against the NVIDIA package index.

```bash
source ~/phasemoe-venv/bin/activate
NCU="$HOME/.cache/phasemoe-ncu/extracted/opt/nvidia/nsight-compute/2026.4.1/ncu"
python -m t8_nsight.local --check
python -m t8_nsight.local --ncu "$NCU" --out "t8_nsight/.private/ada-$(date +%s)"
```

The [local check](results/compute/ada_check.log) passed for all six arm/input pairs. Grouped and direct outputs matched bit for bit, with relative L2 error below 0.0018 against the independent FP32 calculation. It replays the recorded IDs with generated BF16 weights and activations and synthetic scales. It compares PhaseMoE Y against D, the same tile without grouping. This does not test FlashInfer SM90 or measure the pretrained H100 workload.

The second command probes a single fill first. If access is available it emits a private `local.ncu-rep`, raw CSV and `local_counters.csv` in a new directory. The parser checks all 18 launches, their stages, the grouping control and byte units. Use these counters to compare mechanisms. Profiling can serialize operations and change cache behavior.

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
