"""Run the two patched methods in an otherwise untouched pinned module."""
import ast
import hashlib
import inspect
import json
import textwrap
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def digest(text):
    return hashlib.sha256(ast.dump(ast.parse(textwrap.dedent(text))).encode()).hexdigest()


def pack(z, root):
    from t8_dispatch.patch.test_native_t8 import EXPERTS, patched_copy, verified_source, PIN

    old = verified_source(root)
    new = patched_copy(old)
    payload = {"source": PIN}
    for name, filename, cls in (("apply", EXPERTS, "TritonExperts"),
                                ("_prepare_expert_assignment", "fused_moe.py", None)):
        def method(files):
            text = files[filename]
            tree = ast.parse(text)
            if cls:
                tree = next(k for k in tree.body if isinstance(k, ast.ClassDef) and k.name == cls)
            node = next(k for k in tree.body if isinstance(k, ast.FunctionDef) and k.name == name)
            return textwrap.dedent("".join(text.splitlines(True)[node.lineno-1:node.end_lineno]))
        payload[name] = {"original": method(old), "replacement": method(new)}
    z.writestr("t8_dispatch/methods.json", json.dumps(payload))


@contextmanager
def patched(record):
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as ops
    from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask

    payload = json.loads(Path(__file__).with_name("methods.json").read_text())

    def replace(fn, **updates):
        source = payload[fn.__name__]
        if digest(inspect.getsource(fn)) != digest(source["original"]):
            raise ValueError(f"Source mismatch on {fn.__name__}")
        namespace = dict(fn.__globals__, **updates)
        exec(compile(source["replacement"], "<patched "+fn.__name__+">", "exec"), namespace)
        return namespace[fn.__name__]

    original = replace(ops._prepare_expert_assignment)

    def observe(ids, cfg, *args, **kwargs):
        desc = original(ids, cfg, *args, **kwargs)
        if record is not None:
            active = kwargs["prefer_grouped"]
            record.update(active=True, guard_active=active, tile=dict(cfg),
                          path="grouped" if desc[0] is not None else "direct",
                          reason="native_t8" if active else "guard_fallback",
                          source=payload["source"])
        return desc

    def invoke(*args, **kwargs):
        if record is not None and "fc" in record:
            args[2].fill_(float("nan"))
        result = ops.invoke_fused_moe_triton_kernel(*args, **kwargs)
        if record is not None and "fc" in record:
            record["fc"].append(args[2].clone())
        return result

    new = replace(ops.TritonExperts.apply, get_moe_padding_mask=get_moe_padding_mask,
                  _prepare_expert_assignment=observe, invoke_fused_moe_triton_kernel=invoke)
    with patch.object(ops.TritonExperts, "apply", new):
        yield

