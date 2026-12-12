"""Verify resident and streamed KV-cache capture on the same small offline BF16 OLMoE."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from decode_capture import PROMPT
from real_inputs import load_layer_weights
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import OlmoeConfig, OlmoeForCausalLM, PreTrainedTokenizerFast


def main():
    torch.manual_seed(937)
    torch.set_num_threads(1)
    cfg = OlmoeConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=64,
        num_experts_per_tok=8,
        max_position_embeddings=128,
        norm_topk_prob=False,
        tie_word_embeddings=False,
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        words = list(dict.fromkeys(["[UNK]", *PROMPT.split()]))
        tokens = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
        tokens.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tokens, unk_token="[UNK]").save_pretrained(root)
        model = OlmoeForCausalLM(cfg).to(torch.bfloat16).eval()
        model.save_pretrained(root)
        for name, flags in (("resident", []), ("streamed", ["--stream-layers"])):
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("decode_capture.py")),
                    "--snapshot",
                    str(root),
                    "--steps",
                    "3",
                    "--output",
                    str(root / f"{name}.json"),
                    "--tensor-output",
                    str(root / f"{name}.safetensors"),
                    *flags,
                ],
                check=True,
            )
        one, two = [
            json.loads((root / f"{name}.json").read_text()) for name in ("resident", "streamed")
        ]
        assert one["rows"] == two["rows"]
        a, b = [load_file(root / f"{name}.safetensors") for name in ("resident", "streamed")]
        assert len(a) == 3 * 2 * 2 and set(a) == set(b)
        for key in a:
            assert a[key].dtype == torch.bfloat16 and a[key].shape == (1, 32)
            assert torch.equal(a[key], b[key]), key
        for layer in range(cfg.num_hidden_layers):
            bank = load_layer_weights(root, layer, device="cpu")
            for expert, original in enumerate(model.model.layers[layer].mlp.experts):
                for name, matrix in bank.items():
                    assert torch.equal(matrix[expert], getattr(original, f"{name}_proj").weight.T)
    print("Three cached steps, 12 BF16 block tensors and both full expert banks matched exactly.")


if __name__ == "__main__":
    main()
