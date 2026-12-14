# Serving integration

The benchmark starts a fresh vLLM engine for each deployment. Its [worker extension](bridge.py) installs [the selected variant](runtime.py) after device initialization and before weight loading. Stock timing installs no operator or model hooks. The other variants redirect call sites inside the pinned Python implementation of the existing opaque MoE operator. The three targeted source files have pinned hashes. This requires the exact wheel and leaves its installation untouched.

Only a two-row, top-8 OLMoE call on one discrete SM89 or SM90 GPU is eligible. The guard checks the native Triton backend, resident BF16 weights, dimensions, unmodified softmax routing, no renormalization, no expert mapping, no adapters or quantization and compatible layouts. The backend selection itself remains under vLLM's control. If the kernel study records a distinct native backend, the serving driver labels the forced Triton comparisons separately. Every other supported shape uses ordinary upstream execution.

| Variant | Behavior on eligible calls |
|---|---|
| Stock | Shipped vLLM |
| Tuned A | Change the tile using the frozen native choice |
| B | Follow the native grouped leg at the direct-dispatch boundary |
| C | Use the existing standalone native-format builder |
| D | Use direct IDs and the T2 owner in both projections |
| E | Run parallel projection and the integrated grouped writer |
| Minimal | Use B with A's frozen tile to isolate the dispatch decision, reverting to shipped geometry if tuned stock fails preflight |

B is the serving equivalent of the [dispatch diff](../../implicit_grouping/patches/native-boundary.patch) restricted to OLMoE. The experimental integration makes SM90 an explicit target. D additionally stops negative padding IDs from owning other padding slots. E retains the native GPU padding mask in its [selection writer](padded.py). Padding never contributes to a live tile. The diagnostics compare live rows only. A context-local frame holds E's route tensors until the same layer consumes them. It is reset on success or exception. Graph replay consumes the live hidden states and padding mask. There are no future routes, dynamic host-side overlap decisions or device synchronizations in these candidate operators.

## How we observe replay

Only diagnostic deployments include [the recorder](diagnostic.py). Two small device timestamp writes bracket each opaque MoE operation on the same stream. These markers and the ID snapshots participate in graph capture. The worker clears the markers before each real scheduler step and reads them back after a synchronized forward. It rejects missing layers, stale markers, mismatched physical sizes and out-of-range live IDs. Per-step records include live rows, padded rows and the scheduler's prefill flags. Each layer records its actual execution choice, activation and the histogram of expert loads over live rows. A backend without visible IDs is marked as unobserved. Layers 0, 8 and 15 also retain ordered IDs for small calls.

The estimated eligible fraction divides summed eligible MoE timestamp intervals by the diagnostic forward event time. Both include probe effects. This fraction excludes the client and scheduler and cannot establish absolute serving latency. The residual includes attention, other model work and instrumentation overhead. It cannot identify those components individually. The deployment status separately records which layers selected the implementation during graph capture in uninstrumented processes. All performance trials run in fresh processes without these markers, snapshots or synchronization.
