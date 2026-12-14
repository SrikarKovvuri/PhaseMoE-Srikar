# Phase 1 milestones

The upstream baseline is vllm-project/vllm at 349acd674cd14ca3e41774ebf9e6b134bb35bd07. The comparison starts from PhaseMoE 01984fa. Publish milestones to PhaseMoE main. Keep the upstream candidate local.

1. Match the pinned Python and native extension build, fingerprint the active kernels, replay the previous runtime, and capture independent trained model inputs.
2. Trace OLMoE and compare the upstream alignment, routing and alternate expert implementations. Measure stock stage costs and free-preparation bounds before selecting a deployment guard.
3. Compare stock, forced grouping, standalone metadata, standalone and integrated custom routing, and reusable upstream alternatives. Retain failed routes, allocation and graph behavior.
4. Freeze tile/configuration and eligibility choices on development groups. Measure held-out cases and fallback shapes, check numerical contracts and query the profiler.
5. Publish the measurements, candidate patch size, execution diagram, figures and decision. Prepare unexecuted cross-device and serving protocols.
