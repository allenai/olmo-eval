"""Sandbox-side adapter for Lean 4.36's built-in ``lake comparator``.

Contract: https://github.com/leanprover/lean4/blob/v4.36.0/src/lake/Lake/CLI/Help.lean
Exit 1 includes runtime failures, so only recognized proof rejections score zero.
Preparation failures remain evaluation errors; candidate-budget expiry scores zero.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NotRequired, TypedDict


class Verdict(TypedDict):
    status: Literal["accepted", "rejected", "error"]
    reason: str
    output: str
    phase: NotRequired[Literal["preparation", "candidate"]]
    timed_out: NotRequired[bool]
    cache_hit: NotRequired[bool]
    cache_key: NotRequired[str]
    preparation_seconds: NotRequired[float]
    candidate_seconds: NotRequired[float]


class Settings(TypedDict):
    environment_dir: str
    cache_dir: str
    lean_version: str
    manifest_sha256: str
    lakefile_sha256: str
    preparation_timeout: float
    candidate_timeout: float
    max_output_len: int


class ComparatorConfig(TypedDict):
    challenge_module: str
    solution_module: str
    theorem_names: list[str]
    permitted_axioms: tuple[str, ...]


class CacheIdentity(TypedDict):
    format: int
    source_sha256: str
    lean_version: str
    lake_version: str
    manifest_sha256: str
    lakefile_sha256: str
    config: ComparatorConfig
    export_targets: list[str]


class CachedChallenge(TypedDict):
    identity: CacheIdentity
    sha256: str


# Lake 4.36 CLI/Check.lean: primitiveTargets. The reference must export these
# kernel constants as well as the theorem and permitted axioms.
PRIMITIVES = (
    "Nat.add",
    "Nat.sub",
    "Nat.mul",
    "Nat.pow",
    "Nat.gcd",
    "Nat.div",
    "Nat.mod",
    "Nat.beq",
    "Nat.ble",
    "Nat.land",
    "Nat.lor",
    "Nat.xor",
    "Nat.shiftLeft",
    "Nat.shiftRight",
    "String.ofList",
    "Char.ofNat",
    "List",
    "eagerReduce",
    "Nat",
    "String",
    "String.mk",
    "Char",
    "optParam",
    "autoParam",
    "semiOutParam",
    "outParam",
)


@dataclass
class Diagnostics:
    """Keep grading evidence independently of the bounded, user-facing log tail.

    Each pipe has its own line buffer. Only prefixes of very long lines are
    retained; source-error locations occur at the start. Imports are bounded too:
    if we cannot inspect all of them, we cannot claim a proof rejection.
    """

    source_error: bool = False
    build_failed: bool = False
    infrastructure_error: bool = False
    exporting_solution: bool = False
    missing_declaration: bool = False
    incomplete: bool = False
    final_error: str = ""
    imports: set[str] = field(default_factory=set)
    _lines: tuple[bytearray, bytearray] = field(default_factory=lambda: (bytearray(), bytearray()))
    _truncated: list[bool] = field(default_factory=lambda: [False, False])

    def feed(self, chunk: bytes, stderr: bool = False) -> None:
        parts = chunk.split(b"\n")
        for index, part in enumerate(parts):
            line = self._lines[stderr]
            available = 8192 - len(line)
            line.extend(part[:available])
            if len(part) > available:
                self._truncated[stderr] = True
            if index < len(parts) - 1:
                self.finish(stderr)

    def finish(self, stderr: bool = False) -> None:
        line = self._lines[stderr].decode("utf-8", errors="replace").rstrip("\r")
        truncated = self._truncated[stderr]
        self._lines[stderr].clear()
        self._truncated[stderr] = False
        if stderr and line.strip():
            self.final_error = line.strip()
        source = re.match(r"^error: Solution\.lean:\d+:\d+: (.*)", line)
        if source:
            self.source_error = True
            # Missing compiled dependencies are not failed tactics. General
            # words like 'out of memory' inside a tactic message are not evidence.
            if re.match(r"object file .+ does not exist$", source[1]):
                self.infrastructure_error = True
        elif re.match(
            r"^error: (?:out of memory|permission denied|no space left)(?:$| \(|:)",
            line,
            re.IGNORECASE,
        ) or re.match(r"^error: Lean exited with code (?!1$)\d+$", line):
            self.infrastructure_error = True
        if line == "error: build failed":
            self.build_failed = True
        if not stderr and re.match(r"^Exporting .* from Solution$", line):
            self.exporting_solution = True
        if stderr and re.match(
            r"^PANIC at LeanExport\.dumpConstant .*: Constant .+ not found in environment\.$", line
        ):
            self.missing_declaration = True
        if line.startswith("error: Solution.lean: bad import "):
            match = re.fullmatch(r"error: Solution\.lean: bad import '(.*)'", line)
            if truncated or not match or len(self.imports) >= 128:
                self.incomplete = True
            else:
                self.imports.add(match[1])


def run(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    limit: int,
    *,
    export_path: Path | None = None,
    diagnostics: Diagnostics | None = None,
) -> tuple[int, str, str]:
    """Drain both pipes with bounded memory and kill descendants on every exit."""
    if sys.platform != "linux":
        raise RuntimeError("Lean comparator requires Linux")
    tails = [bytearray(), bytearray()]

    def drain(pipe, tail, stderr):
        with pipe:
            while chunk := pipe.read(4096):
                tail.extend(chunk)
                del tail[:-limit]
                if diagnostics is not None:
                    diagnostics.feed(chunk, stderr)
            if diagnostics is not None:
                diagnostics.finish(stderr)

    with ExitStack() as stack:
        export = stack.enter_context(export_path.open("wb")) if export_path else None
        process = stack.enter_context(
            subprocess.Popen(
                command,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=export if export else subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        )
        threads = [
            threading.Thread(target=drain, args=(pipe, tail, bool(index)), daemon=True)
            for index, (pipe, tail) in enumerate(
                zip((process.stdout, process.stderr), tails, strict=True)
            )
            if pipe is not None
        ]
        for thread in threads:
            thread.start()
        timed_out = False
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            code = -1
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            for thread in threads:
                thread.join(timeout=5)
            if any(thread.is_alive() for thread in threads):
                raise RuntimeError("Comparator output pipes did not close")
    stdout, stderr = (tail.decode("utf-8", errors="replace") for tail in tails)
    if timed_out:
        raise subprocess.TimeoutExpired(
            command, timeout, output=stdout.encode(), stderr=stderr.encode()
        )
    return code, stdout, stderr


def classify(
    code: int,
    stdout: str,
    stderr: str,
    *,
    invalid_imports: bool = False,
    diagnostics: Diagnostics | None = None,
) -> Verdict:
    """Interpret the pinned CLI conservatively; success requires its exit code."""
    output = stdout + stderr
    if code == 0:
        return {"status": "accepted", "reason": "comparator accepted", "output": output}
    if diagnostics is None:
        diagnostics = Diagnostics()
        for index, text in enumerate((stdout, stderr)):
            diagnostics.feed(text.encode(), bool(index))
            diagnostics.finish(bool(index))
    final_error = diagnostics.final_error
    rejections = (
        "error: Illegal axiom detected:",
        "error: Challenge and solution theorem statement do not match:",
        "error: Challenge and solution constant kind don't match:",
        "error: Const does not match between challenge and target",
        "error: Const not found in solution",
    )
    if code == 1 and final_error.startswith(rejections):
        return {"status": "rejected", "reason": final_error, "output": output}
    # Lean 4.36's exporter aborts when the requested declaration is absent.
    # Require solution export to have started: a broken challenge is an error.
    if (
        code == 1
        and final_error == "error: Child exited with 134"
        and diagnostics.exporting_solution
        and diagnostics.missing_declaration
    ):
        return {"status": "rejected", "reason": "Missing solution declaration", "output": output}
    # Lake reports elaboration errors with a source location. A child exit,
    # signal, dependency error, or checker crash alone is not a proof verdict.
    if (
        code == 1
        and final_error == "error: Child exited with 1"
        and (invalid_imports or diagnostics.source_error)
        and diagnostics.build_failed
        and not diagnostics.infrastructure_error
        and not diagnostics.incomplete
        and (not diagnostics.imports or invalid_imports)
    ):
        return {"status": "rejected", "reason": "Lean elaboration failed", "output": output}
    return {
        "status": "error",
        "reason": final_error or f"Comparator exited with {code}",
        "output": output,
    }


def imports_are_unknown(
    modules: set[str], base: Path, env: dict[str, str], deadline: float, limit: int
) -> bool:
    """Distinguish hallucinated imports from missing installed dependency files."""
    # Lean identifiers may contain primes and quoted components (including dots).
    # Reject path separators, control characters, and traversal components.
    component = r"(?:\u00ab[^\u00ab\u00bb/\\\x00-\x1f]+\u00bb|[\w']+)"
    if not modules or any(
        not re.fullmatch(rf"{component}(?:\.{component})*", name) for name in modules
    ):
        return False
    paths = []
    for name in sorted(modules):
        parts = [
            part.removeprefix("\u00ab").removesuffix("\u00bb")
            for part in re.findall(component, name)
        ]
        if any(part in (".", "..") for part in parts):
            return False
        paths.append("/".join(parts))
    for path in paths:
        if any(
            file.exists()
            for file in (
                base / f"{path}.lean",
                base / "toolchain/src/lean" / f"{path}.lean",
                base / "toolchain/lib/lean" / f"{path}.olean",
            )
        ):
            return False
    manifest = json.loads((base / "lake-manifest.json").read_text(encoding="utf-8"))
    for package in manifest["packages"]:
        code, stdout, stderr = run(
            [
                "git",
                "-c",
                "safe.directory=*",
                "--literal-pathspecs",
                "-C",
                str(base / ".lake/packages" / package["name"]),
                "ls-tree",
                "--name-only",
                "HEAD",
                "--",
                *(f"{path}.lean" for path in paths),
            ],
            base,
            env,
            max(0.001, deadline - time.monotonic()),
            limit,
        )
        if code:
            raise RuntimeError(f"Could not verify imported modules: {stderr}")
        # HEAD still records a tracked file even if a damaged image lost it.
        if stdout.strip():
            return False
    return True


def remaining(deadline: float) -> float:
    budget = deadline - time.monotonic()
    if budget <= 0:
        raise TimeoutError("Preparation deadline exceeded")
    return budget


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def cache_lock(path: Path, deadline: float):
    if sys.platform != "linux":
        raise RuntimeError("Lean comparator requires Linux")
    import fcntl

    with path.open("a") as handle:
        while True:
            remaining(deadline)
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(min(0.1, remaining(deadline)))
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def private_project(base: Path):
    with tempfile.TemporaryDirectory(prefix="olmo-lean-") as tmp:
        project = Path(tmp)
        for name in ("lakefile.toml", "lake-manifest.json", "lean-toolchain"):
            shutil.copyfile(base / name, project / name)
        (project / ".lake").mkdir()
        (project / ".lake/packages").symlink_to(base / ".lake/packages", target_is_directory=True)
        yield project


def validate_environment(
    base: Path, settings: Settings, env: dict[str, str], deadline: float
) -> str:
    lake = base / "toolchain/bin/lake"
    if (
        base / "lean-toolchain"
    ).read_text().strip() != f"leanprover/lean4:v{settings['lean_version']}":
        raise ValueError("Pinned environment mismatch: lean-toolchain")

    def invoke(args: list[str]):
        return run(args, base, env, remaining(deadline), settings["max_output_len"])

    for name, expected in (
        ("lakefile.toml", settings["lakefile_sha256"]),
        ("lake-manifest.json", settings["manifest_sha256"]),
    ):
        content = (base / name).read_text(encoding="utf-8")
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"Pinned environment mismatch: {name}")
    code, stdout, stderr = invoke([str(lake), "--version"])
    if code or f"(Lean version {settings['lean_version']})" not in stdout:
        raise RuntimeError(f"Wrong Lean toolchain: {stdout}{stderr}")
    version = stdout.strip()
    packages = base / ".lake/packages"
    manifest = json.loads((base / "lake-manifest.json").read_text(encoding="utf-8"))
    for package in manifest["packages"]:
        code, stdout, stderr = invoke(
            [
                "git",
                "-c",
                "safe.directory=*",
                "-C",
                str(packages / package["name"]),
                "rev-parse",
                "HEAD",
            ],
        )
        if code or stdout.strip() != package["rev"]:
            raise RuntimeError(f"Wrong dependency revision: {package['name']}: {stderr}")
    return version


def cache_identity(
    reference: str, settings: Settings, config: ComparatorConfig, version: str
) -> CacheIdentity:
    targets = [*config["theorem_names"], *config["permitted_axioms"], *PRIMITIVES]
    if "Quot.sound" in config["permitted_axioms"]:
        targets = ["Quot", "Quot.mk", "Quot.lift", "Quot.ind", *targets]
    return {
        "format": 1,
        "source_sha256": hashlib.sha256(reference.encode("utf-8")).hexdigest(),
        "lean_version": settings["lean_version"],
        "lake_version": version,
        "manifest_sha256": settings["manifest_sha256"],
        "lakefile_sha256": settings["lakefile_sha256"],
        "config": config,
        "export_targets": targets,
    }


def prepare_challenge(
    base: Path,
    reference: str,
    settings: Settings,
    config: ComparatorConfig,
    version: str,
    env: dict[str, str],
    deadline: float,
) -> tuple[Path, bool, str]:
    identity = cache_identity(reference, settings, config, version)
    # Canonical JSON also normalizes tuples to lists for the on-disk comparison.
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(encoded.encode()).hexdigest()
    root = Path(settings["cache_dir"])
    if not root.is_absolute():
        raise ValueError("Lean cache_dir must be an absolute path")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.is_symlink() or (
        sys.platform == "linux"
        and (root.stat().st_uid != os.geteuid() or root.stat().st_mode & 0o077)
    ):
        raise ValueError("Lean cache directory must be private and owned by the evaluator")
    entry = root / key
    with cache_lock(root / f"{key}.lock", deadline):
        if entry.exists():
            metadata: CachedChallenge = json.loads(
                (entry / "identity.json").read_text(encoding="utf-8")
            )
            export = entry / "challenge.ndjson"
            if (
                metadata["identity"] != json.loads(encoded)
                or file_hash(export) != metadata["sha256"]
            ):
                raise ValueError(f"Corrupt Lean challenge cache: {key}")
            remaining(deadline)
            return export, True, key

        # No candidate code is present in the trusted preparation project.
        # Publish the complete export and checksum together, under a per-key lock.
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as tmp:
            pending = Path(tmp)
            export = pending / "challenge.ndjson"
            with private_project(base) as project:
                (project / "Challenge.lean").write_text(reference, encoding="utf-8")
                lake = str(base / "toolchain/bin/lake")
                for command, destination in (
                    ([lake, "build", "Challenge"], None),
                    (
                        [lake, "env", "leanexport", "Challenge", "--", *identity["export_targets"]],
                        export,
                    ),
                ):
                    code, stdout, stderr = run(
                        command,
                        project,
                        env,
                        remaining(deadline),
                        settings["max_output_len"],
                        export_path=destination,
                    )
                    if code:
                        raise RuntimeError(
                            f"Trusted challenge preparation failed ({code}): {stdout}{stderr}"
                        )
            if not export.stat().st_size:
                raise ValueError("Empty trusted challenge export")
            metadata = {"identity": identity, "sha256": file_hash(export)}
            (pending / "identity.json").write_text(json.dumps(metadata), encoding="utf-8")
            export.chmod(0o444)
            (pending / "identity.json").chmod(0o444)
            remaining(deadline)
            pending.rename(entry)
        return entry / "challenge.ndjson", False, key


def grade(source: Path) -> Verdict:
    start = time.monotonic()
    settings: Settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    config: ComparatorConfig = json.loads((source / "comparator.json").read_text(encoding="utf-8"))
    base = Path(settings["environment_dir"]).resolve(strict=True)
    lake = base / "toolchain/bin/lake"
    env = {"PATH": f"{lake.parent}:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"}
    deadline = start + settings["preparation_timeout"]
    version = validate_environment(base, settings, env, deadline)
    export, hit, key = prepare_challenge(
        base,
        (source / "Challenge.lean").read_text(encoding="utf-8"),
        settings,
        config,
        version,
        env,
        deadline,
    )
    # Cold and warm cache checks use the same fresh candidate build directory.
    with private_project(base) as project:
        for name in ("Challenge.lean", "Solution.lean", "comparator.json"):
            shutil.copyfile(source / name, project / name)
        remaining(deadline)
        candidate_start = time.monotonic()
        verdict: Verdict
        diagnostics = Diagnostics()
        try:
            code, stdout, stderr = run(
                [
                    str(lake),
                    "comparator",
                    "--config",
                    "comparator.json",
                    "--challenge-from-export",
                    str(export.resolve()),
                ],
                project,
                env,
                settings["candidate_timeout"],
                settings["max_output_len"],
                diagnostics=diagnostics,
            )
            try:
                invalid_imports = code == 1 and imports_are_unknown(
                    diagnostics.imports,
                    base,
                    env,
                    candidate_start + settings["candidate_timeout"],
                    settings["max_output_len"],
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Could not verify imported modules before deadline") from exc
            verdict = classify(
                code, stdout, stderr, invalid_imports=invalid_imports, diagnostics=diagnostics
            )
        except subprocess.TimeoutExpired as exc:
            verdict = {
                "status": "rejected",
                "reason": "Candidate checking deadline exceeded",
                "timed_out": True,
                "output": ((exc.stdout or b"") + (exc.stderr or b"")).decode(
                    "utf-8", errors="replace"
                ),
            }
        except (OSError, RuntimeError) as exc:
            verdict = {"status": "error", "reason": str(exc), "output": ""}
        verdict.update(
            phase="candidate",
            cache_hit=hit,
            cache_key=key,
            preparation_seconds=round(candidate_start - start, 3),
            candidate_seconds=round(time.monotonic() - candidate_start, 3),
        )
        verdict["output"] = verdict["output"][-settings["max_output_len"] :]
        return verdict


def main() -> None:
    start = time.monotonic()
    source = Path(__file__).resolve().parent
    try:
        if sys.platform != "linux":
            raise RuntimeError("Lean comparator requires Linux and bubblewrap")
        import resource

        # The pinned exporter aborts on missing declarations. Do not write a
        # potentially multi-gigabyte core dump for an invalid generated file.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        # Piped crash handlers (including WSL's) ignore RLIMIT_CORE. Exclude
        # memory mappings too; this filter survives fork/exec in children.
        core_filter = Path("/proc/self/coredump_filter")
        if core_filter.exists():
            core_filter.write_text("0")
        if os.geteuid() == 0:
            # Images often start as root; comparator checks run as nobody.
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
        verdict = grade(source)
    except subprocess.TimeoutExpired as exc:
        verdict = {
            "status": "error",
            "reason": "Preparation deadline exceeded",
            "phase": "preparation",
            "timed_out": True,
            "output": ((exc.stdout or b"") + (exc.stderr or b"")).decode("utf-8", errors="replace"),
        }
    except TimeoutError as exc:
        verdict = {
            "status": "error",
            "reason": str(exc),
            "output": "",
            "phase": "preparation",
            "timed_out": True,
        }
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        verdict = {"status": "error", "reason": str(exc), "output": "", "phase": "preparation"}
    # Candidate stdout/stderr are JSON data, never standalone verdict lines.
    print(json.dumps({**verdict, "seconds": round(time.monotonic() - start, 3)}), flush=True)


if __name__ == "__main__":
    main()
