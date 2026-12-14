# Modal accounting · Phases 2 and 3

At 22:29 UTC on 14 December 2026, Modal reported **$9.89524767 metered** across both phases, $9.88 in applied credits, $0.01524767 of covered egress, no volume charge and $0.00 billed. The last app check showed no active workers. Metering can lag or be revised. We made no credit purchases.

- The [Phase 2 close](../cross_hardware_validation/cost_report.md) showed $4.64297829 at that time and estimated $5.670670 including failed jobs. The difference between the two snapshots is approximately **$5.25**. It is a workspace delta, so it need not match the final line-item charges for Phase 3.
- The [combined estimate](results/cost.json) is **$12.897508** before credits. After holding $1.50 once for startup, shutdown, builds, storage, egress and delayed accounting, **$0.602492** remains under the original $15 cap. There are no outstanding reservations. Estimates and metered costs cover the same work. We use the larger figure, without adding them.
- The Phase 3 service-window estimate is **$6.683723**. The first five jobs consumed an estimated $5.443329 of the original $6 incremental target. After the incomplete last deployment, we allowed a single recovery reservation against a $7.20 incremental ceiling within the original cumulative limit. This repeats all methods on one device and avoids comparing a lone recovery arm on different hardware. The original $15 ceiling and shutdown buffer were enforced throughout.

| Stage | Client seconds | Available before, after buffer | Maximum reserved | Settled estimate for cap | Status |
|---|---:|---:|---:|---:|---|
| prepare | 358.81 | $7.8293 | $0.2330 | $0.0887 | complete |
| capture | 276.44 | $7.7406 | $1.1789 | $0.4722 | complete |
| block | 704.14 | $7.2685 | $1.3192 | $1.0724 | complete |
| all | 1747.88 | $6.1960 | $3.6349 | $2.5373 | complete |
| validation | 1233.88 | $3.6588 | $2.1332 | $1.8159 | failed |
| recheck | 823.82 | $1.8429 | $1.5999 | $1.2404 | complete |

The CPU-only preparation job cached the model and workloads before any H100 allocation. The next jobs captured activations and measured blocks. The serving screen and confirmation ran together under `all`. The validation worker completed unseen block replay, diagnostics and 45 streaming trials before the implicit engine reached its startup deadline. The recheck kept those results separate. Only one H100 ran at any time. We protected $3 for initial serving until it ran.

The [stopped-app receipt](results/receipt_block.json) records that the first block worker stopped within 317.15 seconds even though the client window reached 704.14 seconds. For the incremental target that worker counts at $0.529307 including one extra minute. The hard cumulative check keeps the full $1.072422 client estimate. No work was charged twice and the client disconnect triggered no extra GPU allocation.

The [budget guard](modal/budget.py) uses $4.29 per H100-hour, $0.0473 per physical CPU core-hour and $0.008 per GiB-hour. It budgets eight cores and 48 GiB for the entire window, adds 240 seconds on reservation, then settles using elapsed client time plus 60 seconds. Model, tensor and compiler caches remain in the workspace. A zero storage line at this snapshot says nothing about future charges. Check [pricing](https://modal.com/pricing) and [billing](https://modal.com/docs/guide/billing) before reproducing.
