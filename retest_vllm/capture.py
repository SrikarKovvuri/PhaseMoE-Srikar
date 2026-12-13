"""Capture real greedy steps with a streamed checkpoint, including middle/late-layer inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from router_generated_schedule.capture import REV, load_streamed

HERE = Path(__file__).resolve().parent
LAYERS = (0, 8, 15)
# Deliberately different endings and tasks within every group of independent requests.
PROMPTS = [
    "What is the chemical symbol for elemental gold? Answer:",
    "The puppy chased a ball across the green",
    "In Python a function definition starts with the keyword",
    "Write a short dialogue between a chef and a hungry guest.",
    "An invoice dated July 12 lists three bolts at five dollars each. Total:",
    "In classical music a group of four players is called a",
    "Complete the sentence in French: Bonjour, je suis",
    "Why does an ice cube float in liquid water?",
    "Which planet has the largest rings visible through a telescope?",
    "In a recipe for vegetable soup, first chop the",
    "Translate the phrase good evening from English into Spanish.",
    "A triangle with sides of three, four and five units is",
    "The detective opened the anonymous letter and read aloud:",
    "For a shell command that prints a working directory, type",
    "Describe one reason a maple tree loses its leaves in autumn.",
    "Finish this line of dialogue: Have you seen my",
    "Name the capital city of Japan in one word.",
    "If a train travels ninety kilometers in an hour, in two hours it covers",
    "Explain to a young child how paper is recycled.",
    "Fill in the missing verb: Yesterday the ducks",
    "A biology student observing a cell under a microscope noticed",
    "List three ingredients needed to make a loaf of bread.",
    "The opposite of the English adjective narrow is",
    "In JSON the literal value representing an absence of data is",
    "Which metal is liquid at ordinary room temperature? Answer:",
    "Write the next line in a poem about an empty harbor.",
    "A bookstore gave me a receipt with this message:",
    "Convert twenty degrees Celsius into degrees Fahrenheit. Show the calculation.",
    "In a letter to your friend explain why you enjoy cycling.",
    "The mathematical term for a shape with eight sides is",
    "Translate the word mountain into the German language.",
    "The first line of a simple HTML document often begins with",
    "A traveler carrying a broken umbrella walked into the",
    "List the colors of the visible spectrum in order.",
    "In the periodic table the element with atomic number eight is",
    "A farmer has six baskets and packs seven apples into each. Total:",
    "Write one sentence describing the smell of freshly ground coffee.",
    "When the computer cannot resolve a domain name it may report",
    "Complete the Spanish greeting: Buenos días, ¿cómo",
    "Give a short reason why the moon has phases.",
    "Which ocean lies between South America and the African continent?",
    "The referee blew a whistle and the players immediately",
    "Describe how you would explain a binary tree to a programmer.",
    "When water vapor cools into droplets the process is called",
    "Write the opening sentence of a news report about a local library.",
    "What is the next number in the sequence two four eight sixteen?",
    "The last entry in the museum visitor book reads:",
    "A student needs a synonym for the word rapid. Suggest",
    "What is the smallest prime number greater than ten?",
    "A chef tasted the sauce and decided it needed more",
    "In a SQL query the clause that filters rows is",
    "Give one difference between a violin and a cello.",
    "Explain why shadows change length during the day.",
    "Write a postcard from a mountain village after a snowstorm.",
    "If north is straight ahead then east is to your",
    "A conductor raises her baton and the orchestra begins to",
]


@torch.inference_mode()
def capture(snapshot, output):
    output.mkdir(exist_ok=True, parents=True)
    tensors, manifest = output / "states.safetensors", output / "manifest.json"
    if tensors.exists() or manifest.exists():
        raise FileExistsError("Choose a fresh capture directory")
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tok.padding_side, tok.pad_token = "left", tok.eos_token
    enc = tok(PROMPTS, return_tensors="pt", padding=True)
    mask, ids = enc.attention_mask, enc.input_ids
    assert len(PROMPTS) == 56 and min(mask.sum(1)) >= 8
    model = load_streamed(snapshot)
    save, greedy, handles = {}, [], []
    for layer in LAYERS:

        def hook(_module, args, layer_index=layer):
            save[f"l{layer_index}_s{step}"] = (
                args[0][:, -8 if step == 0 else -1 :].contiguous().clone()
            )

        handles.append(model.model.layers[layer].mlp.register_forward_pre_hook(hook))
    kv = None
    try:
        for step in range(5):
            positions = (mask.cumsum(1) - 1).clamp_min(0)[:, -ids.shape[1] :]
            result = model.model(
                ids,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            kv = result.past_key_values
            ids = model.lm_head(result.last_hidden_state[:, -1]).float().argmax(-1, keepdim=True)
            greedy.append(ids.flatten().tolist())
            mask = torch.cat([mask, mask.new_ones(len(mask), 1)], 1)
            print(f"Captured trained layers {LAYERS}, step {step}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    assert all(x.dtype == torch.bfloat16 and torch.isfinite(x).all() for x in save.values())
    save_file(save, str(tensors))
    manifest.write_text(
        json.dumps(
            dict(
                revision=REV,
                layers=LAYERS,
                prompts=PROMPTS,
                input_ids=[a[b.bool()].tolist() for a, b in zip(enc.input_ids, enc.attention_mask)],
                next_ids=greedy,
                development_groups=[0, 1],
                heldout_groups=list(range(2, 7)),
                input_sha256=hashlib.sha256(tensors.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "inputs")
    a = p.parse_args()
    capture(a.snapshot, a.output)
