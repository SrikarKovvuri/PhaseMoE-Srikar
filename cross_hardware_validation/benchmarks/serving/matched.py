"""Keep the actual automatic engine and the unchanged Triton control separate."""

from .boundary import long_checks
from .common import digest, read, write
from .gates import compare, outputs
from .run import Study, build_manifest


def check_pair(out, arm, reference):
    checks = {}
    if arm != reference:
        for c in (1, 2, 4, 8):
            k = f"check_c{c}"
            checks[k] = compare(outputs(out, reference, k), outputs(out, arm, k))
    long = long_checks(out, arm, reference)
    ok = long["passed"] and all(r["exact_tokens"] for r in checks.values())
    return dict(passed=ok, short=checks, extended=long)


def validation(out, arm):
    refs = ["stock"] if arm == "stock" else ["stock", "tuned"]
    return {ref: check_pair(out, arm, ref) for ref in refs}


class Matched(Study):
    """For a different backend, require accuracy against a named, repeatable control."""

    def check(self, arm):
        self.diagnostic(arm)
        if not self.gates[arm].get("coverage_ok"):
            raise RuntimeError(f"Missing diagnostic execution evidence for {arm}")
        result = validation(self.out, arm)
        write(self.out / f"validation_{arm}.json", result)
        ok = {ref: d["passed"] for ref, d in result.items()}
        self.session.setdefault("accuracy", {})[arm] = ok
        print("agreement", arm, ok, flush=True)
        self.save()
        return ok

    def prepare(self):
        sel = self.selection
        if not self.check("stock")["stock"] or not self.check("tuned")["tuned"]:
            raise RuntimeError("Automatic or Triton control unstable on the fixed pairs")
        arms = ["stock", "tuned"]
        write(self.out / "minimal_selection.json", sel)
        if sel.get("supported") and self.check("phase")["tuned"]:
            arms.append("phase")
        # Native-router owner also tests the alternative to a separate writer.
        if sel["candidate"] != "D" and "D" in sel["configs"] and self.check("D")["tuned"]:
            arms.append("D")
        if "B" in sel["configs"] and (
            sel["candidate"] != "B" or sel["tile"] != sel["stock"]
        ):
            if self.check("minimal")["tuned"]:
                arms.append("minimal")
        if len(arms) < 3:
            raise RuntimeError("No active candidate matched unchanged Triton")
        self.session["primary"] = arms[2]
        path = self.out / "manifest.json"
        if path.exists():
            study = read(path)
            if study["arms"] != arms or study["selection_hash"] != digest(sel):
                raise ValueError("Cannot mix matched-backend arms on resume")
            return study
        # Timed engines reuse populated JIT caches. Protect primary workloads first.
        n, reps, extras = 16, 3, True
        if self.left() < 1550:
            extras = False
        if self.left() < 900:
            n = 8
        study = build_manifest(arms, n, reps, extras, digest(sel))
        study["scope"] = "controlled"
        write(path, study)
        return study
