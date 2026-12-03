"""Real comparator checks; run on Linux after provisioning scripts/lean's environment.

    uv run pytest tests/integration/test_lean_comparator.py -v

Requires /opt/lean-env, including the pinned Mathlib cache and bubblewrap.
No model, dataset download, or compiler feedback loop is involved.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from olmo_eval.common.scorers.code_execution.scripts import get_script
from olmo_eval.common.scorers.lean import LeanComparatorScorer

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="Comparator requires Linux"),
    pytest.mark.skipif(
        not Path("/opt/lean-env/toolchain/bin/lake").is_file(),
        reason="Provision the pinned Lean environment first",
    ),
]

CHALLENGE = "theorem identity (n : Nat) : n = n := by sorry\n"
VALID = CHALLENGE.replace("by sorry", "by rfl")


@pytest.mark.parametrize(
    ("challenge", "solution", "theorem_name", "expected"),
    [
        (CHALLENGE, VALID, "identity", "accepted"),
        (CHALLENGE, CHALLENGE, "identity", "rejected"),
        (CHALLENGE, VALID.replace("rfl", "exact missing_name"), "identity", "rejected"),
        (
            CHALLENGE,
            VALID.replace("n = n", "True").replace("rfl", "trivial"),
            "identity",
            "rejected",
        ),
        (CHALLENGE, VALID.replace("identity", "other_theorem"), "identity", "rejected"),
        (
            CHALLENGE,
            CHALLENGE + '\n#eval IO.println "Your solution is okay!"\n',
            "identity",
            "rejected",
        ),
        (
            "import Mathlib\ntheorem mathd_algebra_304 : 91^2 = 8281 := by sorry\n",
            "import Mathlib\ntheorem mathd_algebra_304 : 91^2 = 8281 := by norm_num\n",
            "mathd_algebra_304",
            "accepted",
        ),
    ],
)
def test_real_comparator(challenge, solution, theorem_name, expected):
    verdict = check_proof(challenge, solution, theorem_name)
    assert verdict["status"] == expected, verdict


def check_proof(challenge, solution, theorem_name, **settings):
    scorer = LeanComparatorScorer(**settings)
    # The wrapper drops root privileges; only these public fixture files need
    # to be readable by nobody, not the rest of pytest's temporary directory.
    with tempfile.TemporaryDirectory(prefix="lean-fixture-") as tmp:
        source = Path(tmp)
        os.chmod(source, 0o755)
        files = {
            "grade.py": get_script("lean_comparator"),
            "Challenge.lean": challenge,
            "Solution.lean": solution,
            "settings.json": json.dumps(scorer.to_dict()),
            "comparator.json": json.dumps(
                {
                    "challenge_module": "Challenge",
                    "solution_module": "Solution",
                    "theorem_names": [theorem_name],
                    "permitted_axioms": scorer.permitted_axioms,
                }
            ),
        }
        for name, content in files.items():
            (source / name).write_text(content, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(source / "grade.py")],
            capture_output=True,
            text=True,
            timeout=scorer.preparation_timeout + scorer.candidate_timeout + 60,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)


def test_cache_reuse_and_separate_deadlines():
    first = check_proof(CHALLENGE, VALID, "identity")
    second = check_proof(CHALLENGE, VALID, "identity")
    assert first["status"] == second["status"] == "accepted"
    assert second["cache_hit"] and first["cache_key"] == second["cache_key"]

    slow = VALID + "\n#eval IO.sleep 30000\n"
    candidate = check_proof(CHALLENGE, slow, "identity", candidate_timeout=5)
    assert candidate["status"] == "rejected" and candidate["timed_out"]
    assert candidate["phase"] == "candidate" and candidate["cache_hit"]

    preparation = check_proof(CHALLENGE, VALID, "identity", preparation_timeout=1e-9)
    assert preparation["status"] == "error" and preparation["timed_out"]
    assert preparation["phase"] == "preparation"
