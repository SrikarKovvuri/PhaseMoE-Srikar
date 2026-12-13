"""T=8 compact row reader for the pinned vLLM 0.35.0 BF16 Triton kernels."""

import ast
import difflib
import hashlib
import importlib
import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

PIN = "4cc0dd4cb95e7cbe783e2532778520cfda95b914"
SOURCE_SHA256 = "42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b"
SOURCE_PATH = "vllm/model_executor/layers/fused_moe/fused_moe.py"


def packed_assignment(words):
    """Prebind the grouping tuple to one 256-byte buffer outside the timed call."""
    if (
        words.dtype != torch.int32
        or words.shape != (64,)
        or not words.is_cuda
        or not words.is_contiguous()
    ):
        raise ValueError("Expected a contiguous CUDA int32 word for each of 64 experts")
    return words, words, words[:1]


def patch_sources(path):
    """Extract the actual two published functions, changing only schedule addressing."""
    buf = Path(path).read_bytes()
    if hashlib.sha256(buf).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Expected {SOURCE_PATH} from pinned vLLM commit {PIN}")
    text = buf.decode("utf-8")
    lines = text.splitlines(keepends=True)
    nodes = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    modifications = (
        (
            "fused_moe_kernel",
            "    num_tokens_post_padded = tl.load",
            "    if off_experts == -1:",
            """    tl.static_assert(BLOCK_SIZE_M >= 8)
    word = tl.load(sorted_token_ids_ptr + pid_m).to(tl.uint32)
    if word == 0:
        return
    # The row in this expert's tile is the original token, including holes.
    # Modulo controls shift width for masked lanes above the eight live tokens.
    field = (word >> ((offs.to(tl.uint32) % 8) * 4)) & 15
    token_mask = (offs < 8) & (field != 0)
    offs_token = tl.where(token_mask, offs * 8 + field.to(tl.int64) - 1, num_valid_tokens)
    offs_token_id = pid_m * BLOCK_SIZE_M + offs
    off_experts = pid_m.to(tl.int64)
""",
        ),
        (
            "invoke_fused_moe_triton_kernel",
            "    if sorted_token_ids is not None:\n        EM = ",
            "    grid = lambda META:",
            """    if (num_tokens != 64 or top_k not in (1, 8) or A_is_sorted or C_is_sorted
            or compute_type != tl.bfloat16 or B.size(0) != 64):
        raise ValueError("Packed reader requires T=8, top-8, BF16 and unsorted activation buffers")
    EM = 64 * config["BLOCK_SIZE_M"]
""",
        ),
    )
    bodies = []
    patched = text
    for name, begin, end, replacement in modifications:
        node = nodes[name]
        first = min([node.lineno] + [dec.lineno for dec in node.decorator_list])
        body = "".join(lines[first - 1 : node.end_lineno])
        if body.count(begin) != 1 or body.count(end) != 1:
            raise ValueError(f"Unexpected schedule addressing in {name}")
        start = body.index(begin)
        new = body[:start] + replacement + body[body.index(end, start) :]
        patched = patched.replace(body, new, 1)
        bodies.append(new)
    header = "".join(line for line in lines[:5] if line.startswith("# SPDX-"))
    diff = "".join(
        difflib.unified_diff(
            lines,
            patched.splitlines(keepends=True),
            fromfile="a/" + SOURCE_PATH,
            tofile="b/" + SOURCE_PATH,
        )
    )
    return header + "\n\n".join(bodies), diff.replace("\n \n", "\n\n")


def build_packed_invoke(native=None, source=None):
    """Return the native invoke signature with a private, source-pinned kernel namespace.

    Standalone source replays can supply their usual native module and the
    path to the unmodified upstream file. Production passes the installed module.
    """
    if native is None:
        native = importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    code, _ = patch_sources(source or native.__file__)
    cache = tempfile.TemporaryDirectory(prefix="phasemoe-packed-")
    path = Path(cache.name) / "packed_reader.py"
    path.write_text(code, encoding="utf-8")
    # A separate namespace also isolates the compiled function during native
    # pass-throughs. Modules in other threads keep their own original globals.
    name = "_phasemoe_packed_reader_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    private = importlib.util.module_from_spec(spec)
    private.__dict__.update({k: v for k, v in vars(native).items() if not k.startswith("__")})
    sys.modules[name] = private
    try:
        spec.loader.exec_module(private)
    except BaseException:
        sys.modules.pop(name, None)
        cache.cleanup()
        raise
    fn = private.invoke_fused_moe_triton_kernel
    fn.packed_source_sha256 = hashlib.sha256(code.encode()).hexdigest()
    fn.source_directory = cache
    return fn
