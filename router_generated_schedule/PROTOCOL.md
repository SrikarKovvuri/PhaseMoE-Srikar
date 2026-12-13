# Can the router generate the expert schedule profitably?

Measure from the BF16 activations immediately before the OLMoE router projection to the combined BF16 expert output. Use a single RTX 4060 Laptop and resident, pretrained layer-zero parameters. Report schedule fusion with the same expert kernels separately from the complete strategy versus the fastest eligible unchanged production path.

Use T=1, 2, 3, 4 and 8. Probe direct/grouped selection on the installed vLLM pin. Keep exact-shape isolated CUDA Graph replay separate from server capture-size policy. The compact comparison starts at T=8. Freeze identical downstream settings in the mechanism comparison. Screen each complete eligible method under equal tuning budgets on two disjoint training groups before evaluating on five new held-out groups. Randomize methods and modes in each paired round, warm up each graph, save at least 50 rounds per trial, and collect GPU-event and synchronized wall time. Classify a practical win only at 1.05Ã— in every held-out trial for the reported workload and mode.

Capture independent requests' genuine first decode states and contiguous first-layer prefill positions with pinned checkpoint weights. Keep synthetic diagnostics and prior captured single-token states identifiable. Check changeable graph inputs, poison schedule buffers, verify assignment and slot ownership, and compare logits, exact selected IDs, their order, probabilities, intermediates and combined outputs. Preserve routing mismatches and exclude failing candidates from a win. Keep producer-only times and actual complete-call times distinct. The free-schedule diagnostic uses each reader's own downstream path.

The main contrasts are A/D, C/D, P0/P1 and the strongest correct complete candidate versus unchanged native execution. A/B starts from native logits. A/C isolates projection plus selection. Profile pass-through and untouched native launches before attributing small differences to schedule generation. All patches live in this experiment directory.

## Follow-up after the primary functional comparison

Four of five original held-out decode groups generated the same next token in all eight requests. To test sensitivity to that overlap, reuse the same 40 held-out requests in five disjoint eight-token batches. For batch index b=0..4 and topic j=0..7, use request 8×(2+(b+j) mod 5)+j. Keep all tile choices and complete candidate selections frozen. Repeat the functional and model-factory head-to-head comparisons at T=8. Treat these as remixed batches of previously evaluated requests.
