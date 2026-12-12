# Complete expert block on RTX 4060 Laptop

Start with the [held-out decision and production comparison](REPORT.md). The
[grouped-kernel scaling study](SCALING.md) relates useful row tiles and weight
footprint to latency. The [reproduction guide](REPRODUCE.md) covers the three
optimization folders, training and raw replay.

The experiment starts from revision 8885e5c. B0 calls the preserved grouped implementation. B1 uses its gate/up, down and weighted-combine kernels with preallocated destinations and stable PyTorch sort/scatter/scan metadata. Preallocated arange, ones and offset zero remove constant work. A separately timed old_tuned arm distinguishes this workspace change from tile selection. B2 captures all of B1 on a CUDA graph. B3/B4 omit metadata construction in eager/graph mode. Their changing-route control supplies the correct precalculated metadata for each input outside timing.

Nine tile choices include the historical default. At six token-count anchors we select by normalized median complete-block graph event latency on two training seeds. Intermediate token counts use the nearest anchor in log space. All timed methods consume ready device inputs. Host submission is unsynchronized call duration, device events span all submitted operations, and wall time includes synchronization. First-call figures can include disk-cache reuse. Raw samples are microseconds, with per-round order and telemetry saved. Seeds 0, 11 and 22 are reserved for evaluation.

Run from the repository root in the validated WSL environment using a fresh output directory.

```sh
python block_study/baselines.py tune --root runs/baseline-replication
python block_study/baselines.py evaluate --root runs/baseline-replication
```
