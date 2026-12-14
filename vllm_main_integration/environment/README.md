# Pinned vLLM runtime on WSL

The upstream revision was `349acd674cd14ca3e41774ebf9e6b134bb35bd07` at the start of the experiment. The clean upstream checkout had one local branch, `phasemoe/small-batch-349acd6`, initially pointing at this SHA. The branch then gained the Python candidate. The stock process uses the official Linux x86-64, cp311-abi3 CUDA wheel from vLLM's per-commit package index. Its reported version is `0.35.0rc1.dev914+g349acd674` and its SHA-256 is `bd2e6ab7883510a555e07feaaae86c6d2fb2d7587ed47b84208e655f11776610`. [Pinned upstream](https://github.com/vllm-project/vllm/tree/349acd674cd14ca3e41774ebf9e6b134bb35bd07) · [Official wheel index](https://wheels.vllm.ai/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/).

The probe executed real int32 CUDA alignment and checked the row, owner and count values. It compared 373 imported tracked Python files against the pinned Git blob IDs and both mapped native CUDA extension libraries against the exact contents of the hashed wheel. The working tree status in the probe includes the developing candidate. The source checks read immutable Git objects from the pin. [Probe and hashes](stock.json) · [Verification implementation](verify.py).

The 24-SM Ada RTX 4060 Laptop reported compute capability 8.9, 8,585,216,000 addressable device bytes and 7,423,918,080 free bytes following the alignment probe. WSL reported a 55 W cap and idle P8. See the per-run telemetry for actual operating points. The host KMD was 621.14, NVIDIA-SMI 620.70.03. The driver supported CUDA 13.5, local nvcc was 13.5.37, and the wheel ran on PyTorch 2.14.0+cu132 with Triton 3.8.0. Source pin and official wheel bytes fix the CUDA binaries. A full compiler command for the wheel builder was unavailable. Torch build settings are recorded in stock.json. Local PR comparator flags are recorded separately.

## Reproduce on Linux with the official wheel

Run from the PhaseMoE checkout. Set `RUN` to a new local directory on a filesystem with room for CUDA dependencies. Use Python 3.12 and the appropriate driver. Compiled extension verification currently targets the verified x86-64 wheel. A different wheel must be separately validated.

```bash
PIN=349acd674cd14ca3e41774ebf9e6b134bb35bd07
RUN=/tmp/phasemoe-main-reproduction
mkdir "$RUN"
git clone https://github.com/vllm-project/vllm.git "$RUN/vllm"
git -C "$RUN/vllm" switch -c phasemoe/small-batch-349acd6 "$PIN"
python3.12 -m venv "$RUN/env"
RT="$RUN/env/bin/python"
WHL="$RUN/vllm-0.35.0rc1.dev914+g349acd674-cp311-abi3-manylinux_2_28_x86_64.whl"
curl -fL "https://wheels.vllm.ai/$PIN/$(basename "$WHL")" -o "$WHL"
echo "bd2e6ab7883510a555e07feaaae86c6d2fb2d7587ed47b84208e655f11776610  $WHL" | sha256sum -c -
"$RT" -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 "$WHL"
"$RT" -m pip check
"$RT" vllm_main_integration/environment/verify.py --checkout "$RUN/vllm" --wheel "$WHL" --out "$RUN/provenance.json"
```

The local experiment used a new venv for the wheel, a read-only dependency path from the older CUDA stack and links to FlashInfer 0.7.6.post1 from the historical environment. This kept the earlier releases intact and avoided duplicating PyTorch. Its resident-layer run used Transformers 5.22.0 and Safetensors 0.8.0. The shared setup initially lacked meteorjson and openai-harmony, and contained older Hugging Face Hub, cuDNN frontend, Humming and PyNvVideoCodec packages. A separately installed auxiliary overlay with meteorjson 3.13.0, openai-harmony 0.0.8, huggingface_hub 2.6.0, nvidia-cudnn-frontend 1.33.0, humming-kernels 0.1.20, and PyNvVideoCodec 2.2.4 passed `pip check`. Only the separately labeled PR comparison uses that overlay. The relevant BF16 router, Triton expert kernel and CUDA extension provenance is recorded per study.

The measured shell used `CUDA_HOME=/tmp/phasemoe-audit-toolkit` and prepended `/usr/lib/wsl/lib:/tmp/phasemoe-audit-toolkit/bin:/tmp/phasemoe-prod-runtime/bin` to PATH. Set CUDA_HOME and PATH to your local toolkit, ninja, nvcc and nvidia-smi; LD_LIBRARY_PATH may be needed on your system. Run benchmarks from the PhaseMoE root. Launching from the upstream repository root would shadow the installed package.

Apply the saved Python production patch to the upstream branch, then use `"$RT" vllm_main_integration/environment/overlay.py "$RUN/vllm" "$RUN/candidate"` to expose just the changed branch files over the stock wheel package. Running with `PYTHONPATH="$RUN/candidate:."` selects that candidate. An ordinary stock process should omit the overlay. The paired schedule probe loads the stock entry point by absolute installed-wheel filename and the candidate through the production import path. The historical writer has its own allocation-matched device call.

The later sensitivity runs also sampled Windows AC status and battery percentage every 15 seconds. In a PowerShell window on the benchmark host, run the following before the final clock and matrix probes; the monitor exits when the chosen result file appears.

```powershell
.\vllm_main_integration\environment\host_power.ps1 -OutputCsv "$raw\windows_power.csv" -StopAfterFile "$raw\matrices.json.gz"
```

Use a fresh result directory for `$raw`. Align these timestamped host observations with the GPU clock, power and utilization telemetry in each raw archive. [First observed charging status](windows_power_observation.json) · [Windows sampler](host_power.ps1).
