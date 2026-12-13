"""Capture layer-zero prefill and independent one-step greedy decode on a pinned CPU model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "production_baseline"))
from decode_capture import REV  # noqa: E402
from streaming import load_streamed  # noqa: E402

TOPICS = (
    "a GPU scheduler",
    "ocean tides",
    "a binary search",
    "a jazz trio",
    "quantum numbers",
    "a maple tree",
    "urban planning",
    "a steam engine",
)
PROMPTS = (
    "One observation that helps beginners understand {} is",
    "The difference between theory and practice when studying {} is",
    "A professor explaining {} to the class gave this example:",
    "In a short essay about {}, the author argued that",
    "The most surprising fact I learned about {} yesterday was",
    "A museum exhibit about {} included a caption explaining why",
    "An engineer describing {} on the radio began by saying",
)


@torch.inference_mode()
def capture(snapshot, output, manifest):
    if output.exists() or manifest.exists():
        raise FileExistsError("Supply fresh tensor and manifest paths")
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
    prompts = [p.format(topic) for p in PROMPTS for topic in TOPICS]
    enc = tok(prompts, return_tensors="pt", padding=True)
    mask = enc.attention_mask
    lengths = mask.sum(1).tolist()
    assert min(lengths) >= 8
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    model = load_streamed(snapshot)
    saved = {}

    def prefill(_module, args):
        saved["prefill"] = args[0][:, -8:].contiguous().clone()

    handle = model.model.layers[0].mlp.register_forward_pre_hook(prefill)
    result = model.model(
        enc.input_ids, attention_mask=mask, position_ids=positions, use_cache=True, return_dict=True
    )
    handle.remove()
    next_ids = model.lm_head(result.last_hidden_state[:, -1]).float().argmax(-1, keepdim=True)

    class Captured(Exception):
        pass

    def decode(_module, args):
        saved["decode"] = args[0][:, 0].contiguous().clone()
        raise Captured

    handle = model.model.layers[0].mlp.register_forward_pre_hook(decode)
    try:
        model.model(
            next_ids,
            attention_mask=torch.cat([mask, mask.new_ones(len(mask), 1)], 1),
            position_ids=mask.sum(1, keepdim=True),
            past_key_values=result.past_key_values,
            use_cache=True,
            return_dict=True,
        )
    except Captured:
        pass
    finally:
        handle.remove()
    assert saved["decode"].shape == (56, 2048) and saved["prefill"].shape == (56, 8, 2048)
    assert all(v.dtype == torch.bfloat16 and torch.isfinite(v).all() for v in saved.values())
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(saved, str(output))
    manifest.write_text(
        json.dumps(
            dict(
                model="allenai/OLMoE-1B-7B-0924",
                revision=REV,
                layer=0,
                dtype="bfloat16",
                prompts=prompts,
                input_ids=[i[m.bool()].tolist() for i, m in zip(enc.input_ids, mask)],
                greedy_next_ids=next_ids.flatten().tolist(),
                training_groups=[0, 1],
                held_out_groups=[2, 3, 4, 5, 6],
                requests_per_group=8,
                prefill="Last eight adjacent positions of each independent request",
                decode=(
                    "One genuinely generated next token per request, native CPU KV-cache forward"
                ),
                sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output, saved["decode"].shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    a = p.parse_args()
    capture(a.snapshot, a.output, a.manifest)
