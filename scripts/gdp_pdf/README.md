# GDP.pdf v1.1 Evaluation Integration (`surge-ai/gdp-pdf`)

`run_gdp_pdf.py` wraps the official [Surge AI GDP.pdf Harbor harness](https://github.com/surge-ai/gdp-pdf)
(`Harbor 0.25.0` + OpenHands SDK + Gemini 3.8 Flash verifier) and aggregates Harbor job outputs
into `olmo-eval`-compatible `metrics.json` (`gdp_pdf_score` plus per-domain `domain_<name>` scores).

## Prerequisites

1. A host with Docker (Linux containers + `nftables`) and `uv` + Python >= 3.12.
2. Cloned `surge-ai/gdp-pdf` checkout (already staged read-only at
   `/weka/oe-training-default/rustin/v7-recipe/v9-data/eval/gdp_pdf_repo`; install dependencies once via `uv sync --locked`).
3. Full 100-task GDP.pdf benchmark placed under `<harness-dir>/tasks/` (public repo includes 2 smoke-test tasks; full 100 tasks from Surge AI / HF `surgeai/GDP.pdf-v1.1`).
4. Model served over an OpenAI-compatible vLLM endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`) and `GEMINI_API_KEY` set for the Gemini 3.8 Flash verifier.

## Usage

```bash
# 1. Dry-run to inspect the exact Harbor command (includes vision override & environment_inventory=false)
python scripts/gdp_pdf/run_gdp_pdf.py \
  --harness-dir /weka/oe-training-default/rustin/v7-recipe/v9-data/eval/gdp_pdf_repo \
  --model openai/molmo-v9 \
  --llm-host my-vllm-host.internal \
  --dry-run

# 2. Execute full benchmark (k=5 attempts per task)
OPENAI_BASE_URL="http://my-vllm-host.internal:8000/v1" \
OPENAI_API_KEY="EMPTY" \
GEMINI_API_KEY="$GEMINI_API_KEY" \
python scripts/gdp_pdf/run_gdp_pdf.py \
  --harness-dir /weka/oe-training-default/rustin/v7-recipe/v9-data/eval/gdp_pdf_repo \
  --model openai/molmo-v9 \
  --llm-host my-vllm-host.internal \
  --attempts 5

# 3. Aggregate Harbor job results into olmo-eval metrics.json (fails closed on incomplete runs)
python scripts/gdp_pdf/run_gdp_pdf.py \
  --aggregate-only /path/to/gdp_pdf_repo/jobs/<job-name> \
  --tasks-path /weka/oe-training-default/rustin/v7-recipe/v9-data/eval/gdp_pdf_repo/tasks \
  --attempts 5 \
  --output-json gdp_pdf_metrics.json

# Optional: score a partial/interrupted run with missing tasks/attempts strictly counted as 0.0
python scripts/gdp_pdf/run_gdp_pdf.py \
  --aggregate-only /path/to/gdp_pdf_repo/jobs/<job-name> \
  --tasks-path /weka/oe-training-default/rustin/v7-recipe/v9-data/eval/gdp_pdf_repo/tasks \
  --attempts 5 \
  --allow-incomplete \
  --output-json gdp_pdf_metrics_partial.json
```

## Expected-Task Manifest & Completeness Enforcement

`aggregate_gdp_pdf_results` **requires** an expected-task manifest (`--tasks-path`,
`--expected-tasks-manifest`, or `--harness-dir`) for official scoring. Omitting the manifest
raises `ValueError` unless BOTH `--sample-mode` and `--allow-incomplete` are explicitly supplied
(in which case `is_complete=False`, `is_official_benchmark=False`, and
`evaluation_scope="unmanifested_sample"`).

Results explicitly separate official full-benchmark runs from incomplete or sample runs:
- **`is_official_benchmark=True`** (`evaluation_scope="full_benchmark"` AND `is_complete=True` AND
  `official_manifest_verified=True`): requires an independently pinned canonical GDP.pdf v1.1
  100-task ID set (`--official-v1-1-manifest`) or pinned SHA-256 digest
  (`--official-v1-1-manifest-sha256`), exact set equality containing the canonical public v1.1
  tasks (`engineering_62d86273`, `finance_investing_14482bbd`), **exact** `5` distinct valid
  attempts per task (`500` total scored trials), zero missing/unexpected/unscored/malformed/
  duplicate-attempt trials, and `--sample-mode` unset. Arbitrary 100-task manifests without
  canonical v1.1 verification remain in `non_official_manifest` mode and NEVER emit `gdp_pdf_score`.
- **Incomplete official-manifest runs** (`--allow-incomplete` on a canonically verified `100`-task
  v1.1 manifest, including zero scored trials): set `is_official_benchmark=False`,
  `is_complete=False`, and emit `metrics["gdp_pdf_incomplete_score"]` and
  `incomplete_domain_<name>` (NEVER `gdp_pdf_score`).
- **Sample / non-official runs** (`evaluation_scope` in `{"sample_subset", "unmanifested_sample",
  "non_official_manifest"}` — fewer than `100` tasks, arbitrary unpinned `100`-task manifests,
  oversized `>100`-task manifests, non-standard `attempts != 5`, or `--sample-mode`): set
  `is_official_benchmark=False` and emit `metrics["gdp_pdf_sample_score"]` and
  `sample_domain_<name>` (NEVER `gdp_pdf_score`).

Trial result validation per official Harbor rules:
- Genuine Harbor exceptions (non-empty `exception_info`) are preserved as failed attempts (`0.0`).
- Empty `{}` result objects, missing `verifier_result.rewards.reward` without an explicit
  `exception_info`, boolean rewards (`True`/`False`), non-finite values (`NaN`/`Inf`), rewards
  outside `[0.0, 1.0]`, and repeated attempt IDs for the same task are rejected as invalid/malformed.

`aggregate_gdp_pdf_results` fails closed (`ValueError`) whenever a job directory has:
- no expected-task manifest (unless `--sample-mode --allow-incomplete`),
- missing or unexpected tasks relative to the expected-task manifest,
- tasks with fewer or more than `--attempts` (default `5`) scored trials,
- trial subdirectories missing `result.json` or containing malformed JSON, or
- zero scored trials.

Passing `--allow-incomplete` computes conservative scores where every missing task, missing attempt,
and unscored trial directory contributes `0.0` to both task and overall denominators, while emitting
full completeness diagnostics (`is_complete`, `completion_rate`, `missing_tasks`,
`under_attempted_tasks`, `unscored_trial_dirs`, `malformed_result_files`).

## Contamination Policy

Never use GDP.pdf tasks, PDFs, instructions, rubrics, or responses for training or regeneration.
All `v9` document regeneration manifests (`t1a`–`t1d`) are checked across all document pages,
normalized questions, and parent-source identities against the `v9` evaluation exclusion index.
