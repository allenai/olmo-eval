"""Compiler verdicts must not depend on diagnostic verbosity or tactic prose."""

import os
import sys

import pytest

from olmo_eval.common.scorers.code_execution.scripts import lean_comparator as grader


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
@pytest.mark.parametrize("limit", [32, 8000])
@pytest.mark.parametrize(
    "kind", ["verbose-error", "long-line", "infrastructure", "missing-declaration"]
)
def test_verdict_survives_bounded_subprocess_logs(tmp_path, limit, kind):
    stdout = ""
    if kind == "verbose-error":
        stderr = "error: Solution.lean:1:0: Unknown identifier\n" + "noise\n" * 10000
    elif kind == "long-line":
        stderr = "error: Solution.lean:1:0: " + "x" * 20000 + "\n"
    elif kind == "infrastructure":
        stderr = "error: permission denied (error code: 13)\n" + "noise\n" * 10000
        stderr += "error: Solution.lean:1:0: Unknown identifier\n"
    else:
        stdout = "Exporting #[identity] from Solution\n" + "noise\n" * 10000
        stderr = (
            "PANIC at LeanExport.dumpConstant LeanExport.Basic:254:48: "
            "Constant identity not found in environment.\n" + "noise\n" * 10000
        )
    stderr += (
        "error: Child exited with 134\n"
        if kind == "missing-declaration"
        else "error: build failed\nerror: Child exited with 1\n"
    )
    diagnostics = grader.Diagnostics()
    # The child emits much more than the saved tail, on both output streams.
    command = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); sys.exit(1)",
        stdout,
        stderr,
    ]
    code, out, err = grader.run(
        command, tmp_path, dict(os.environ), 10, limit, diagnostics=diagnostics
    )
    assert len(out.encode()) <= limit and len(err.encode()) <= limit
    verdict = grader.classify(code, out, err, diagnostics=diagnostics)
    assert verdict["status"] == ("error" if kind == "infrastructure" else "rejected")


@pytest.mark.parametrize(
    "message",
    [
        "out of memory",
        "permission denied",
        "no space left",
        "out of memory is not the actual error",
    ],
)
def test_tactic_error_text_is_not_an_infrastructure_verdict(message):
    stderr = (
        f"error: Solution.lean:2:2: {message}\nerror: build failed\nerror: Child exited with 1\n"
    )
    assert grader.classify(1, "", stderr)["status"] == "rejected"


@pytest.mark.parametrize(
    "process_error",
    [
        "error: out of memory",
        "error: permission denied",
        "error: no space left",
        "error: Lean exited with code 137",
    ],
)
def test_process_failures_remain_unscored_even_after_an_elaboration_error(process_error):
    stderr = (
        "error: Solution.lean:2:2: Unknown identifier\n"
        + process_error
        + "\nerror: build failed\nerror: Child exited with 1\n"
    )
    assert grader.classify(1, "", stderr)["status"] == "error"


@pytest.mark.parametrize("module", ["Mathlib.Missing'", "Mathlib.«Missing.part»"])
def test_import_diagnostics_survive_arbitrary_byte_boundaries(module):
    diagnostics = grader.Diagnostics()
    message = f"error: Solution.lean: bad import '{module}'\r\n"
    for byte in message.encode():
        diagnostics.feed(bytes([byte]), stderr=True)
    diagnostics.finish(stderr=True)
    assert diagnostics.imports == {module}


@pytest.mark.parametrize("module", ["Mathlib.«..»", "Mathlib.«a/b»", "Mathlib.«a\\b»"])
def test_import_lookup_rejects_unsafe_paths(tmp_path, monkeypatch, module):
    def unexpected_run(*args, **kwargs):
        pytest.fail("Unsafe imports must not reach a filesystem or Git lookup")

    monkeypatch.setattr(grader, "run", unexpected_run)
    assert not grader.imports_are_unknown({module}, tmp_path, {}, 0, 8000)


def test_excessive_import_diagnostics_fail_closed():
    diagnostics = grader.Diagnostics()
    for index in range(130):
        diagnostics.feed(f"error: Solution.lean: bad import 'Missing{index}'\n".encode())
    diagnostics.feed(b"error: build failed\nerror: Child exited with 1\n", stderr=True)
    assert len(diagnostics.imports) == 128
    assert (
        grader.classify(1, "", "", invalid_imports=True, diagnostics=diagnostics)["status"]
        == "error"
    )
