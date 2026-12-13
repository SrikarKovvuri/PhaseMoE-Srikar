# Decode rebatching and archived single-token replay

The frozen P1_parallel reached 1.052× against the strongest of five unchanged native controls on remixed T8 decode (range 1.051–1.055×, +75.5 µs saved per complete block). The 1.05× threshold in all five graph-event trials was met. With expert kernels fixed, native-layout schedule fusion (C/D) gave 1.031× [1.027, 1.034]. Compact writer fusion (P0/P1) gave 1.003× [0.996, 1.010]. Against the same five native arms, synchronized graph wall time gave 1.043× [1.040, 1.046].

## Which requests were batched

Five disjoint T8 batches each mix eight requests drawn across the five original held-out prompt templates. The same 40 activations, layer weights and frozen choices were reused. Each request kept its original ordered top-eight expert IDs after rebatching. These measurements test sensitivity to grouping the existing requests.

| Group | Original active experts | Remix active experts | Distinct next-token IDs |
| ---: | ---: | ---: | ---: |
| 2 | 9 | 25 | 4 |
| 3 | 10 | 25 | 5 |
| 4 | 8 | 25 | 4 |
| 5 | 9 | 24 | 4 |
| 6 | 8 | 25 | 4 |

## Remixed T8 complete blocks

Positive deltas give microseconds saved. A tick requires at least 1.05× in every eligible trial.

| Contrast | Graph event, median [range] | Saved µs | Graph event | Graph wall | Eager event | Eager wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A/B | 1.022× [1.020, 1.029] | +37.4 | — | — | — | — |
| A/C | 1.014× [1.011, 1.017] | +23.8 | — | — | — | — |
| A/D | 1.046× [1.043, 1.049] | +69.2 | — | — | ✓ | ✓ |
| C/D | 1.031× [1.027, 1.034] | +43.7 | — | — | — | — |
| A/D_parallel | 1.046× [1.045, 1.047] | +69.4 | — | — | ✓ | ✓ |
| C_parallel/D_parallel | 1.024× [1.022, 1.028] | +36.3 | — | — | — | — |
| P0/P1 | 1.003× [0.996, 1.010] | +4.7 | — | — | — | — |
| P0_parallel/P1_parallel | 1.001× [0.997, 1.004] | +1.1 | — | — | — | — |
| production/selected | 1.053× [1.050, 1.060] | +79.1 | ✓ | — | — | — |
| strongest-of-five | 1.052× [1.051, 1.055] | +75.5 | ✓ | — | — | — |

Making routing and metadata free reduced A's graph-event latency by 7.7% with the native reader. The A/1.05 minus free-consumer budget was 46.2 µs for the native reader and 44.4 µs for the packed reader.

## Archived T1 replay

Five timing groups replayed steps 3, 4, 1, 2, 3 from one earlier greedy decode sequence. 4 unique initial layer-zero tensors produced eight active experts each. The training-selected public comparison measured 0.978× [0.970, 0.983] (-16.8 µs). The primary T1 changed-prefill input failed the selected-weight tolerance for C and C_parallel. That gate continues to disqualify the T1 alternatives from a win. Repeated steps in one sequence do not supply five independent decode requests.

## Numerical checks

- mixed_decode: 140/140 exact ordered routes, 140/140 selected-weight checks passed, 140/140 complete checks passed.
- prior_decode: 75/75 exact ordered routes, 75/75 selected-weight checks passed, 75/75 complete checks passed.
- Model-stack remix: 140/140 full-block checks passed across original/changed inputs. The five native controls are the public and model-factory defaults, both tuned versions, and equal-budget model-factory.

Each ratio and delta is computed within a randomized round and summarized by its trial median. The strongest-native sensitivity chooses the smallest median ratio across whole native arms in each trial. CSVs include all five native comparisons, the measured baseline in each group, both clocks and both modes.

[Remix raw](raw/remix.json.gz) · [Model-factory remix raw](raw/model_remix.json.gz) · [Archived decode raw](raw/prior_decode.json.gz) · [Route histograms](results/supplement_routes.csv)

```sh
python -m router_generated_schedule.analyze_supplement
```
