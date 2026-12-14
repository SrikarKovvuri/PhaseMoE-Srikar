# Proposed full-model serving experiment

Measure the complete pretrained BF16 OLMoE-1B-7B-0924 server on one GPU per allocation. Compare stock automatic dispatch and the same server with the minimal eligible patch. Verify the loaded extension, active backend and changed kernel in a short profiler capture on each device. Retain an explicitly forced Triton arm separately if automatic dispatch differs. Full-model throughput and latency are unmeasured in Phase 1.

Use one model snapshot, tokenizer revision, engine seed, single-device TP, scheduler limits, graph mode, context length, prefix-caching policy and memory fraction across arms. Record the resolved settings from startup logs. Run the client on the same reserved host, with the server on loopback and disjoint CPU cores for the client where available. Let one server run at a time. Start with the pinned wheel's CLI help and verify the chosen flags.

```bash
"$ENV_DIR/bin/vllm" serve "$SNAPSHOT" --served-model-name olmoe \
  --dtype bfloat16 --tensor-parallel-size 1 --seed 73 \
  --max-model-len 2048 --max-num-seqs 32 --gpu-memory-utilization 0.80 \
  --host 127.0.0.1 --port 8000
# In a second shell in that allocation, wait until /health succeeds.
"$ENV_DIR/bin/vllm" bench serve --backend vllm --base-url http://127.0.0.1:8000 \
  --model olmoe --tokenizer "$SNAPSHOT" --dataset-name random \
  --random-input-len 128 --random-output-len 64 --num-prompts 256 \
  --max-concurrency 2 --request-rate inf --seed 73 --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --save-result --result-dir "$RESULTS" --result-filename stock-c2-seed73.json
```

1. Warm each server on a disjoint prompt set through graph capture. Record startup and compilation time separately. Verify greedy response tokens on a deterministic correctness set, including similar and unrelated requests. Save exact request IDs, order, texts and arrival times for paired runs.
2. Use fixed independent prompt sets with 32/128/1024 prompt tokens and 16/128 output tokens. Separate prefill-heavy and decode-heavy mixes. Include a distinct natural-language/technical/structured prompt trace alongside the random-token CLI smoke. Measure concurrency 1, 2, 4, 8, 16 and 32; capture actual decode batch size and routing overlap at representative layers in separate instrumented runs.
3. Run closed-loop load and open-loop arrival traces below, near and above saturation. First use stock to estimate sustainable rate, freeze offered rates at 50%, 85%, 100% and 110% of that value for both servers. Report errors and queue delays as well as completed throughput. Apply the same deterministic warm-up, prompt lengths and offered arrival process to both arms.
4. Interleave process-level A/B and B/A pair order across at least five independent workload seeds. Record TTFT, inter-token latency, TPOT, end-to-end p50/p95/p99, output tokens/s, requests/s, peak VRAM, power, batching and error counts. Bootstrap paired seed-level differences and show all trials. Investigate p99 regressions and verify the profile actually reaches any newly enabled path.
5. Publish raw client/server logs, requests, versions, hashes and summaries for every hardware cell. Judge serving improvements directly from those measurements. Layer microseconds alone cannot establish a user-visible gain. [vLLM serving benchmark guide](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/docs/benchmarking/cli.md).
