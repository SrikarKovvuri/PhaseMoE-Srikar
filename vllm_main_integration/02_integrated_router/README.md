# Router and native-schedule integration

The current-main experiments call the pretrained OLMoE block built by vLLM's Transformers fuser. Native runs use its gate and router. For C and D, a benchmark-only switch at the gate passes a placeholder through the model runner, and the expert-selection callback performs projection, softmax, selection and the chosen schedule writes. Both variants then call the same native expert module and final reduction. C emits FP32 probabilities and int32 IDs, followed by the standalone writer. D emits the same sorted assignment rows, tile owners and count directly from the selection program. The latter can use the slot positions that are still live before the kernel returns. The controls `custom_native` and `custom_direct` keep this router and call the original native grouped and direct layouts, respectively.

The fused projection loops over the BF16 2,048-component input, accumulates its 64 dot products in FP32 and rounds the logits to BF16 before softmax. A single program repeatedly extracts the maximum probability with a smaller-expert-index tie break. It preserves the unrenormalized probabilities of the original 64-way softmax. The parallel projection variant uses four projection CTAs and one selection CTA. Both mechanisms reuse the [integration adapter](producer.py), [historical kernels](../../router_generated_schedule/producers.py) and [current-main factory adapter](../benchmarks/variants.py). They support at most eight execution rows. Numeric gates compare ordered IDs, selected probabilities, logits, eager output and changed-input graph output. The historical T1 disqualification remains in force. The selection and metadata interventions are experimental switches; the measured deployable metadata-only patch is separate.

Preparation of the host-side switches is outside measured intervals. New intermediate tensors and device launches inside the model call are charged. The GPU graphs capture the actual device operations with the switch installed. Model-factory workspace allocation and expert GEMMs remain native. The trained workspaces and frozen geometry are held constant in fixed comparisons; the separate tuned comparisons use one development-selected configuration per whole method.

## Measured incremental effect

The table isolates source of savings at the stock expert tile geometry on the first fresh cohort. Each entry is the median across five held-out request groups of their paired graph-event differences in microseconds per routed block. A positive value means the second variant ran faster.

| Eight-token decode layer | Native grouped E minus standalone B | Serial custom router C minus integrated D | Parallel custom router C minus integrated D |
| ---: | ---: | ---: | ---: |
| 0 | +33.3 | +6.1 | −0.5 |
| 8 | +5.1 | 0.0 | −5.1 |
| 15 | +3.6 | +1.0 | −1.5 |

The independently registered heterogeneous decode cohort gave standalone savings of 7.2, 5.6 and 7.7 µs at layers 0, 8 and 15. The corresponding savings from serial writer fusion were 0.0, 1.0 and −2.6 µs. For parallel projection they were −0.5, 0.0 and −3.1 µs. These are complete routed-block differences on the same expert geometry. [Heterogeneous trials](../results/raw/external.json.gz).

Both routing designs can eliminate the separate writer launch. Only the serial version saved time in the median group at two of these three depths. The parallel implementation gave back up to 5.1 µs in the median group. A launch-count reduction alone therefore did not justify replacing the native routing contract. Conditioning the conclusion on measured input overlap, clocks and complete-block results matters, particularly where the net effect is a few microseconds. See the main report for the separately registered heterogeneous cohort and the equal-budget tile comparison. [Complete primary trials](../results/raw/confirm.json.gz) · [Profiler attribution](../profiling/README.md).

Compare B/C for router replacement, C/D for incremental writer fusion, E/B for the standalone algorithm, and the strongest unchanged A against the development-selected complete variant. Dividing A by D also includes any direct-to-grouped change on two-token inputs. The original T1 failure reproduced to the same probability delta of 0.0000067800283 on current main. [Raw timings and frozen choices](../results/raw) · [Exact T1 reproduction and adversarial checks](../correctness/router.md).
