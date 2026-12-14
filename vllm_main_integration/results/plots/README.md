# Phase 1 figures

![Native model routing and the two primary alternatives. Arrow segments show logical dependencies; the upstream audit and profiler identify kernel launch boundaries.](01_architecture.png)

Native model routing and the two primary alternatives. Arrow segments show logical dependencies; the upstream audit and profiler identify kernel launch boundaries. [Vector PDF](01_architecture.pdf).

![Median of group medians and observed range. Shapes above eight use replayed prefill rows.](02_latency.png)

Median of group medians and observed range. Shapes above eight use replayed prefill rows. [Vector PDF](02_latency.pdf).

![Ratios are formed within randomized rounds. Band spans group medians.](03_speedup.png)

Ratios are formed within randomized rounds. Band spans group medians. [Vector PDF](03_speedup.pdf).

![CUPTI kernel durations. Laptop clocks varied during the trace. Compare stages within each bar. Unprofiled paired runs measure end-to-end latency.](04_stages.png)

CUPTI kernel durations. Laptop clocks varied during the trace. Compare stages within each bar. Unprofiled paired runs measure end-to-end latency. [Vector PDF](04_stages.pdf).

![The caller supplies selected IDs. Branch falls back outside its supported shapes; native production can bypass alignment at T1 and T2.](05_metadata.png)

The caller supplies selected IDs. Branch falls back outside its supported shapes; native production can bypass alignment at T1 and T2. [Vector PDF](05_metadata.pdf).

![Fresh decode and prefill have equal weight within depth. Numerical eligibility for deployable routes is reported separately.](06_fusion.png)

Fresh decode and prefill have equal weight within depth. Numerical eligibility for deployable routes is reported separately. [Vector PDF](06_fusion.pdf).

![Synthetic inputs realize the specified overlap under the trained projection. Bands span routing-label permutations.](07_overlap.png)

Synthetic inputs realize the specified overlap under the trained projection. Bands span routing-label permutations. [Vector PDF](07_overlap.pdf).

![Each marker represents a request group and layer. An association across cases does not isolate a cause.](08_active.png)

Each marker represents a request group and layer. An association across cases does not isolate a cause. [Vector PDF](08_active.pdf).

![Stock shape controls. Both measurements synchronize the same CUDA stream.](09_clocks.png)

Stock shape controls. Both measurements synchronize the same CUDA stream. [Vector PDF](09_clocks.pdf).

![Bands span independent confirmation groups. Winning paths require both clocks and the numerical gates.](10_depth.png)

Bands span independent confirmation groups. Winning paths require both clocks and the numerical gates. [Vector PDF](10_depth.pdf).

![Negative values indicate slower fallback. Bands show the five-group spread.](11_fallback.png)

Negative values indicate slower fallback. Bands show the five-group spread. [Vector PDF](11_fallback.pdf).

![T3–T8 use grouped expert math in both arms. A negative difference is retained.](12_budget.png)

T3–T8 use grouped expert math in both arms. A negative difference is retained. [Vector PDF](12_budget.pdf).
