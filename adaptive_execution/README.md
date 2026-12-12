# Token-count dispatch

The host reads the known batch shape before eager submission or graph replay. Direct indexing covers the smallest selected sizes, fused metadata can cover a second interval, and tuned grouped execution covers the remainder. Each interval can be empty. Each graph covers one implementation of a complete expert block. Switching graphs uses the same input and output contract as switching an eager call.

Fit the thresholds once on separate training routes and seeds. The objective gives every size, route family and training seed equal weight after normalization to its paired tuned grouped latency. Eager and graph rules are fit independently. The learner requires at least one workload family with a 1.05× improvement over tuned grouped in each of three training trials before enabling a rule for that mode. An empirical choice of a single method across all sizes is allowed. The timed policy includes Python selection and submission.

```bash
python adaptive_execution/policy.py block_study/raw/strategy-train.json.gz adaptive_execution/frozen.json
python block_study/comparison.py confirm --policy adaptive_execution/frozen.json --output block_study/raw/confirm.json.gz
```

The [complete-block study](../block_study/REPORT.md) reports held-out wall and event measurements, overlap-dependent crossovers, and regret against the cheapest eligible fixed strategy on each workload. A runtime that can inspect the route for free is an optimistic control.
