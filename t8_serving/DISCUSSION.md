# Draft for a vLLM maintainer discussion

## Is an eight-row BF16 decode path worth testing in the SM90 CuTeDSL backend?

I tested Qwen3.5-35B-A3B on an H100 with automatic backend selection. The current prototype keeps FlashInfer’s interleaved BF16 weights and redirects eligible eight-row expert calls. Each warp uses two ballots over the 64 routed assignments. A single owner processes each active expert using an eight-wide transposed projection. The usual CuTeDSL path handles all other shapes. The current code is an experimental worker hook.

At concurrency eight, the median paired improvement in generated tokens per second was 4.8% across five rounds. P95 inter-token latency fell from 8.73 to 8.28 ms. Both arms used the full pretrained language model with 32 requests per round and 128 output tokens per request. The candidate was captured in all 40 layers. The study ran on vLLM `349acd674`, one H100 and one warm deployment per arm, with the candidate first.

There are material limitations. P95 time to first token increased, throughput at concurrency six and seven did not improve, and two of eight prequeued greedy completions changed. Only 28/160 continuously batched completions were identical. Stock also varied under repeat scheduling. We still need fixed-continuation tests, held-out quality evaluation, current-main reproduction and counterbalanced restarts.

Would the preferred integration point be a tactic in FlashInfer’s SM90 backend, or a narrow vLLM expert dispatch path? What numerical and serving evidence would you want before reviewing a prototype?

[Measurements and controls](README.md) · [Reproduction](REPRODUCE.md)

