"""Sequential Phase 2B orchestration with an absolute wall deadline and resumable trials."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from .common import OTHER, PRIMARY, digest, plan, read, schedule, write
from .gates import evaluate, outputs
from .reduce import reduce


class Deadline(Exception):
    pass


def build_manifest(arms, n, reps, extras, selection_hash):
    trials = {}
    for rep in range(reps):
        trials[str(rep)] = {
            f"{family}_c{c}": plan(family, c, rep, n if family == "decode" else min(n, 8))
            for family, c in (PRIMARY + (OTHER if extras else []))
        }
    return dict(
        trials=trials,
        launches=schedule(arms, reps),
        arms=arms,
        requests=n,
        selection_hash=selection_hash,
    )


class Study:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.selection = read(a.selection)
        self.start = time.monotonic()
        self.end = self.start + a.seconds - 10
        self.gates = {}
        self.session = dict(
            launched=[],
            primary=None,
            status="diagnostics",
            controlled=self.selection.get("controlled", False),
            minimal_geometry="tuned",
            deadline_s=a.seconds,
            selection=self.selection,
        )
        if (self.out / "session.json").exists():
            old = read(self.out / "session.json")
            if old["selection"] != self.selection:
                raise ValueError("Cannot resume with a different frozen selection")
            self.session["launched"] = old["launched"]
            if (self.out / "manifest.json").exists():
                self.gates = read(self.out / "gates.json")
                self.session["minimal_geometry"] = old["minimal_geometry"]

    def left(self):
        return self.end - time.monotonic()

    def save(self):
        self.session.update(seconds=time.monotonic() - self.start)
        write(self.out / "session.json", self.session)
        write(self.out / "gates.json", self.gates)

    def launch(self, arm, name, reps=None):
        if self.left() < 25:
            raise Deadline
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "cross_hardware_validation.benchmarks.serving.worker",
            "--out",
            str(self.out),
            "--selection",
            str(self.out / "minimal_selection.json" if arm == "minimal" else self.a.selection),
            "--snapshot",
            str(self.a.snapshot),
            "--name",
            name,
            "--variant",
            arm,
        ]
        cmd += ["--diagnostic"] if reps is None else ["--reps", *map(str, reps)]
        if reps is None and (getattr(self.a, "boundary", False) or self.session["controlled"]):
            cmd += ["--extended"]
        entry = dict(arm=arm, name=name, reps=reps, start=time.time(), state="running")
        self.session["launched"].append(entry)
        self.save()
        print("starting", name, "seconds remaining", round(self.left()), flush=True)
        start = time.monotonic()
        try:
            result = subprocess.run(cmd, timeout=self.left())
            entry.update(
                state="complete" if not result.returncode else "failed", exit=result.returncode
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired as exc:
            entry["state"] = "deadline"
            raise Deadline from exc
        finally:
            entry["seconds"] = time.monotonic() - start
            self.save()

    def diagnostic(self, arm):
        if arm in self.gates:
            return self.gates[arm]["passed"]
        name = f"diag_{arm}"
        file = self.out / "deployments" / (name + ".json")
        if not file.exists() or "status" not in read(file):
            if not self.launch(arm, name):
                self.gates[arm] = dict(passed=False, reason="diagnostic child failed")
                self.save()
                return False
        self.gates[arm] = evaluate(self.out, arm)
        self.save()
        print("gate", arm, self.gates[arm]["passed"], flush=True)
        return self.gates[arm]["passed"]

    def estimate(self, arms, n, reps, extras):
        # Conservative estimate from untimed stock diagnostic work only, never from
        # performance comparisons. Reserve extra time for engine setup and teardown.
        starts = [
            read(f)["startup_s"]
            for f in (self.out / "deployments").glob("diag_*.json")
            if "startup_s" in read(f)
        ]
        startup = 15 + 1.2 * median(starts)
        seconds = 0
        for family, c in PRIMARY + (OTHER if extras else []):
            probe = outputs(self.out, "stock", f"{family}_c{c}")
            desired = plan(family, c, 0, n if family == "decode" else min(8, n))
            budget = sum(r["n"] for r in desired["requests"])
            seconds += 0.6 + probe["seconds"] * budget / probe["metrics"]["tokens"]
        return startup * len(schedule(arms, reps)) + seconds * len(arms) * reps * 1.15

    def prepare(self):
        sel = self.selection
        if not self.diagnostic("stock"):
            raise RuntimeError("Stock greedy replay failed")
        arms = ["stock"]
        if sel.get("controlled") or sel["stock"] != sel["shipped"]:
            if self.diagnostic("tuned"):
                arms.append("tuned")
            else:
                # A changed unchanged-kernel tile can change the numerical trajectory.
                # Preserve its failure and isolate B at the original shipped geometry.
                self.session["minimal_geometry"] = "shipped"
        use_shipped = self.session["minimal_geometry"] == "shipped"
        minimal = dict(sel, stock=sel["shipped"] if use_shipped else sel["stock"])
        minimal_path = self.out / "minimal_selection.json"
        if minimal_path.exists() and read(minimal_path) != minimal:
            raise ValueError("Minimal geometry changed on resume")
        write(minimal_path, minimal)
        if sel.get("supported") and self.diagnostic("phase"):
            arms.append("phase")
            self.session["primary"] = "phase"
        b_available = "B" in sel.get("configs", {}) and (
            sel.get("candidate") != "B" or sel.get("tile") != minimal["stock"]
        )
        if not self.session["primary"]:
            if b_available and self.diagnostic("minimal"):
                self.session["primary"] = "minimal"
                arms.append("minimal")
            else:
                raise RuntimeError("No correct active implementation passed preflight")
        path = self.out / "manifest.json"
        if path.exists():
            manifest = read(path)
            if "minimal" in manifest["arms"] and "minimal" not in arms:
                if not self.diagnostic("minimal"):
                    raise RuntimeError("Secondary path failed on resume")
                arms.append("minimal")
            if arms != manifest["arms"] or manifest["selection_hash"] != digest(sel):
                raise ValueError("Cannot mix resumed arms")
            return manifest
        if (
            "minimal" not in arms
            and b_available
            and sel.get("candidate") != "B"
            and self.estimate([*arms, "minimal"], 16, 3, True) + 120 < self.left()
            and self.diagnostic("minimal")
        ):
            arms.append("minimal")
        for n, reps, extras in [
            (16, 3, True),
            (16, 3, False),
            (8, 3, False),
            (8, 2, False),
            (8, 1, False),
        ]:
            estimate = self.estimate(arms, n, reps, extras)
            if estimate < self.left() or reps == 1:
                break
        self.session["estimated_timing_seconds"] = estimate
        manifest = build_manifest(arms, n, reps, extras, digest(sel))
        write(path, manifest)
        return manifest

    def run(self):
        try:
            manifest = self.prepare()
            self.session["status"] = "measuring"
            self.save()
            print(
                "frozen deployments",
                manifest["launches"],
                "requests",
                manifest["requests"],
                "workloads",
                list(manifest["trials"]["0"]),
                flush=True,
            )
            for i, (arm, reps) in enumerate(manifest["launches"]):
                name = f"timed_{i}_{arm}"
                if all(
                    (self.out / "raw" / f"{arm}_{cell}_{rep}.json.gz").is_file()
                    for rep in reps
                    for cell in manifest["trials"][str(rep)]
                ):
                    record = self.out / "deployments" / (name + ".json")
                    if record.exists() and "status" in read(record):
                        continue
                if not self.launch(arm, name, reps):
                    raise RuntimeError(f"Failed timing deployment {name}")
                reduce(self.out)
            self.session["status"] = "complete"
        except Deadline:
            self.session["status"] = "deadline"
        except Exception as exc:
            self.session.update(status="failed", reason=str(exc))
            raise
        finally:
            self.save()
            if (self.out / "manifest.json").exists():
                reduce(self.out)
        if self.session["status"] != "complete":
            raise TimeoutError("Serving time limit reached. Saved completed paired trials.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--boundary", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    if args.boundary:
        from .boundary import Boundary

        Boundary(args).run()
    elif read(args.selection).get("controlled"):
        from .matched import Matched

        Matched(args).run()
    else:
        Study(args).run()
