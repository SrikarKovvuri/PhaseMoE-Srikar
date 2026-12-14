# Native two-token grouping as an opt-in vLLM control

A second isolated branch makes the measured E policy callable through the model's normal Triton expert backend. The local commit is `499f0ecb0a08d47d6467800265db67e59046783c`, based directly on upstream `349acd674cd14ca3e41774ebf9e6b134bb35bd07`. Its three source files add 38 lines and delete two. The [patch](../patches/group_t2_control.patch) applies independently of the [standalone metadata proposal](../patches/small-align.patch).

With `VLLM_PHASEMOE_GROUP_T2=1` set before model creation, the native Triton expert's configuration requests the ordinary grouped schedule at T2 for this measured local OLMoE case. The existing CUDA metadata producer, model gate, top-k, expert GEMMs and final sum all execute through their regular interfaces. The switch defaults to zero. Eligibility requires CUDA SM89, resident BF16 activations and weights, 64 experts, top-8 int32 IDs, 2048/1024 dimensions, single-rank execution, SwiGLU, no expert map, LoRA or deferred finalization and weights applied after the experts. The guard reads host-visible configuration and tensor metadata. It does not inspect the device's chosen experts or synchronize the stream.

Two genuine model factories shared the resident pretrained weights, one constructed with the default and one with the environment switch enabled. The verifier observed the selector's actual `force_grouped` argument and the descriptor it returned before timing. Default T2 returned direct IDs, and enabled T2 returned native sorted IDs. At T1, T3 and T8 both models followed stock dispatch and produced bitwise-identical outputs. Across 10 T2 cases, two changed graph inputs per case and three arms, all 60 outputs passed native and FP32 checks. The branch preserved native ordered selections and probabilities and matched the earlier E adapter's output bitwise on every replay. [Raw correctness and timing archive](../results/raw/group_t2_control.json.gz) · [Verifier](branch_control.py).

| Shared experts between two tokens | Default / branch GPU [five seeds] | Default / branch graph wall [five seeds] | E adapter / branch GPU |
| ---: | ---: | ---: | ---: |
| 0 | 0.996× [0.987, 0.997] | 0.995× [0.988, 0.999] | 1.000× |
| 8 | 1.545× [1.462, 1.621] | 1.533× [1.454, 1.619] | 1.000× |

The real gate processed activations constructed to produce the specified overlap. Each seed permuted expert labels and slots. The five paired medians per overlap measure the same routing geometry. During the check the laptop reported 210 MHz SM and 405 MHz memory under load. At that operating point, the median graph-event difference was a 75.3 µs penalty for disjoint selections and a 5,963.8 µs saving for fully shared selections. These absolute differences apply to this low-clock diagnostic. The earlier [full overlap study](README.md) covers levels 0–8 on a separate run. The disjoint result rules out universal benefit for forcing T2 grouping. [Per-seed results](branch_trials.csv) · [GPU telemetry](../results/raw/group_t2_control.json.telemetry.csv).

## Reproduce

Use the stock wheel interpreter and bank of pretrained model tensors from the [phase runbook](../REPRODUCE.md). Start the diagnostic with the switch unset so it can construct and verify both variants. Use fresh output and staging directories.

```bash
git clone --branch main https://github.com/vllm-project/vllm.git "$RUN/group-src"
git -C "$RUN/group-src" switch -c phasemoe/diagnostic-group-t2 "$PIN"
git -C "$RUN/group-src" apply "$PWD/vllm_main_integration/patches/group_t2_control.patch"
"$RT" vllm_main_integration/environment/overlay.py "$RUN/group-src" "$RUN/group-env"
env -u VLLM_PHASEMOE_GROUP_T2 PYTHONPATH="$RUN/group-env:." "$RT" \
    -m vllm_main_integration.03_two_token_grouping.branch_control \
    --snapshot "$BANK" --checkout "$RUN/group-src" --out "$RAW/group_t2_control.json.gz"
python -m vllm_main_integration.03_two_token_grouping.branch_report \
    "$RAW/group_t2_control.json.gz" "$RUN/group-t2-trials.csv"
```

For a separately constructed model on an eligible GPU, set `VLLM_PHASEMOE_GROUP_T2=1` before initialization. The source patch keeps other SM versions on their stock path. Teams validating another architecture can first replay the source-independent E arm in the [cross-hardware protocol](../REPRODUCE.md), then retest an architecture-specific branch guard against native dispatch and the disjoint control.
