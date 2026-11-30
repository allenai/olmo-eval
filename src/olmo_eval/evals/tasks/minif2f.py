"""miniF2F whole-proof requests for Lean 4.36.0.

Statements: https://huggingface.co/datasets/Theohhh/minif2f-lean4
Upstream: https://github.com/yangky11/miniF2F-lean4/tree/5746b7d6c47855ce1294bed87329618ff7f1bc31
The zero-shot chat prompt adapts the plan-then-code format of Goedel-Prover-V2
(https://github.com/Goedel-LM/Goedel-Prover-V2/blob/2e9036e118464aa96a8bebaf9f5b9d091aa3585c/src/utils.py),
with concise reasoning, explicit statement preservation, and the pinned Lean environment.
"""

from collections.abc import Iterator
from typing import Any

from olmo_eval.common.formatters import ChatFormatter
from olmo_eval.common.metrics import PassAtKMetric
from olmo_eval.common.scorers.lean import LeanComparatorScorer
from olmo_eval.common.types import Instance, LMRequest, Split
from olmo_eval.data import DataSource
from olmo_eval.evals.extract import extract_lean_code
from olmo_eval.evals.tasks.common import SandboxEnv, Task, register

MINIF2F_USER_TEMPLATE = """\
Complete the Lean 4.36.0 proof below.

Provide concise reasoning about your proof strategy, then return the complete
Lean code in a single ```lean4``` code block.

Preserve the supplied imports, options, theorem name, and theorem statement.
You may add helper lemmas. Replace the sorry with a complete proof; do not
leave any sorry or introduce additional axioms.

```lean4
{question}
```"""


@register("minif2f")
class MiniF2F(Task):
    """Format miniF2F statements as zero-shot Lean proof requests."""

    data_source = DataSource(
        path="Theohhh/minif2f-lean4",
        subset="lean-4.36.0",
        split="test",
        revision="db1960715a790e2340d5764e698a4d870e538930",
    )
    split = Split.TEST
    num_fewshot = 0
    formatter = ChatFormatter(user_template=MINIF2F_USER_TEMPLATE)
    answer_extractor = extract_lean_code
    sandbox_env = SandboxEnv("lean-4.36.0")
    metrics = (PassAtKMetric(k=1, scorer=LeanComparatorScorer()),)
    # Two source statements require a larger elaborator recursion limit.
    task_settings = {"max_rec_depth": 65536}

    @property
    def instances(self) -> Iterator[Instance]:
        yield from self._load_instances_cached()

    def process_doc(self, doc: dict[str, Any], index: int = 0) -> Instance:
        assert self.config.task_settings is not None
        max_rec_depth = self.config.task_settings["max_rec_depth"]
        return Instance(
            question=(
                doc["header"]
                + f"set_option maxRecDepth {max_rec_depth}\n\n"
                + doc["formal_statement"]
            ),
            metadata={
                "id": doc["id"],
                "theorem_name": doc["id"],
                "header": doc["header"],
                "formal_statement": doc["formal_statement"],
                "source_file": doc["source_file"],
                "source_sha256": doc["source_sha256"],
            },
        )

    def format_request(self, instance: Instance) -> LMRequest:
        assert self.config.formatter is not None
        return self.config.formatter.format(instance, self.get_fewshot())
