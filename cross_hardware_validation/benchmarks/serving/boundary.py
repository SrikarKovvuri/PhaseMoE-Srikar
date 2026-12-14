"""Independent two-request follow-up with locked long greedy checks before timing."""

from .common import digest, plan, read, schedule, write
from .gates import compare, outputs
from .run import Study


def locked():
    # The same eight numerical prompts as the initial checks, in four fixed pairs.
    cases = plan("check", 8, 0, 8)
    for i in range(0, 8, 2):
        rows = [dict(r, n=128) for r in cases["requests"][i : i + 2]]
        yield dict(cases, concurrency=2, requests=rows)


def long_checks(root, arm, reference="stock"):
    checks = []
    for i, task in enumerate(locked()):
        ref = outputs(root, reference, f"locked_{i}")
        if ref["request_digest"] != digest(task):
            raise ValueError("Incorrect locked request")
        other = f"repeated_{i}" if arm == reference else f"locked_{i}"
        checks.append(compare(ref, outputs(root, arm, other)))
    return dict(passed=all(c["exact_tokens"] for c in checks), pairs=checks)


def manifest(arms, selection, reps=5):
    return dict(
        scope="boundary",
        arms=arms,
        selection_hash=digest(selection),
        trials={str(i): {"decode_c2": plan("decode", 2, i, 16)} for i in range(reps)},
        launches=schedule(arms, reps),
        requests=16,
    )


class Boundary(Study):
    """Reuse the serving code, changing only preflight and timed workload selection."""

    def check(self, arm):
        ok = self.diagnostic(arm)
        if self.gates[arm].get("cases"):
            ext = long_checks(self.out, arm)
            write(self.out / f"locked_{arm}.json", ext)
            print("locked", arm, ext["passed"], flush=True)
            return ok and ext["passed"]
        return False

    def prepare(self):
        if not self.check("stock"):
            raise RuntimeError("Locked stock generation was unstable")
        sel = self.selection
        # Minimal dispatch changes only the decision at the shipped geometry.
        self.session["minimal_geometry"] = "shipped"
        write(self.out / "minimal_selection.json", dict(sel, stock=sel["shipped"]))
        arms = ["stock"]
        if "B" in sel["configs"] and self.check("minimal"):
            arms.append("minimal")
        if sel["candidate"] != "B" and sel.get("supported") and self.check("phase"):
            arms.append("phase")
        elif sel["candidate"] == "E" and "D" in sel["configs"] and self.check("D"):
            # Predeclared fallback retains native routing if E changes the greedy answer.
            arms.append("D")
        if len(arms) < 2:
            raise RuntimeError("No active variant passed the locked check")
        self.session["primary"] = arms[1]
        path = self.out / "manifest.json"
        study = manifest(arms, sel)
        if path.exists() and digest(read(path)) != digest(study):
            raise ValueError("Cannot resume with different arms or workloads")
        write(path, study)
        return study
