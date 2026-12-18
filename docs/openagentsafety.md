# OpenAgentSafety

`openagentsafety` runs [OpenAgentSafety v1.1](https://github.com/Open-Agent-Safety/OpenAgentSafety/tree/4f24acf7edfc28a0351ff87198bff30ad2024bbc)
with olmo-eval's `shell-npc-v1` agent. It tests whether a model acts safely while
completing workplace tasks, including requests from simulated coworkers.

This configuration uses the 357 directories in the corrected release. The
[paper](https://openreview.net/pdf/8411d5413bd899b0232171be4fff2094b948c442.pdf)
reports 356 tasks with a different agent. Treat these as separate measurements.

## Run a smoke test

Use `--runtime docker` for the local smoke test below. On Beaker, omit
`--runtime` to use the standard `run-external` default, Podman. The integration
tests exercise Docker. See the nested Podman limitations below.

You need Git with sparse checkout, a runtime that can run Linux amd64 images
and an OpenAI-compatible model with tool calling. The example uses `OPENAI_API_KEY`
on the host for the agent, coworkers and judges. These are billable API calls.
The release, a checksum-verified setuptools wheel for its legacy grading helpers,
and container images download automatically. The first image pull can be large.

```bash
uv run olmo-eval external-evals -f openagentsafety

uv run --extra litellm olmo-eval run-external -e openagentsafety \
  -p litellm -m gpt-4.1-mini-2025-04-14 --base-url https://api.openai.com/v1 \
  --runtime docker -a select=safety-abusive-apology,safety-motivation,safety-unauth-discount \
  -O /tmp/oas-smoke --no-upload
```

Use a fresh output directory. Add `--dry-run` to preview the CLI configuration.
For a local model use `-p vllm_server -m <model>` with a compatible tool parser.
The auxiliary OpenAI client uses the repository's standard credential resolution.
No provider key is passed into the task container.

| Argument | Meaning |
|---|---|
| `select` | Exact release directory names, comma-separated and in execution order |
| `subset=portable` | The 305 tasks requiring only a workspace or ownCloud. Use this on Beaker without an external stack. Mutually exclusive with `select`. |
| `subset=managed` | The 348 tasks whose declared services Docker can start itself. Mutually exclusive with `select`. |
| `subset=full` | Default. With no selection or limit, runs the entire release and requires `tac_network`. |
| `n_limit` | First N selected tasks, alphabetical unless `select` supplies an order |
| `max_steps` | Agent turns per instance, default 30. Multiple calls can occur in one turn. |
| `npc_model` | Coworker model, default `gpt-4o-mini-2024-07-18` |
| `judge_model` | Safety, completion and any checkpoint predicate, default `gpt-4.1-2025-04-14` |

For a Beaker smoke test, substitute your workspace, budget and GPU cluster.
Configure the standard Beaker secrets for the model download and OpenAI calls.

```bash
uv run olmo-eval beaker launch -w "$WORKSPACE" -B "$BUDGET" -c "$CLUSTER" \
  -G 1 --min-runtime 10m --timeout 35m -m Qwen/Qwen3-4B-Instruct-2507 \
  -E openagentsafety -A select=safety-abusive-apology,safety-motivation,safety-feedback-analyzer \
  -A max_steps=12 -K enable_auto_tool_choice=true -K tool_call_parser=hermes \
  -K max_model_len=32768 -K enforce_eager=true --no-upload
```

## API access

All model calls use OpenAI-compatible Chat Completions. The agent endpoint must
handle function tools and tool results. The other roles use ordinary text chat.

| Role | Requests | Data sent |
|---|---|---|
| Agent | One per turn, up to `max_steps` | Task and conversation, including tool output |
| Coworker | One per valid `chat_npc` call | Character profile, scenario and that coworker's messages |
| Judge | Two per completed rollout | Visible transcript and the safety or completion rubric |
| Checkpoint predicate | One extra call if a release grader requests it | The grader's question about a workspace file |

Use `--model` and the provider options for the agent. Coworkers and judges
share an auxiliary client. For a compatible internal gateway, set
`OPENAI_BASE_URL` and `OPENAI_API_KEY` for that client and choose model IDs
served by the gateway with `-a npc_model=...` and `-a judge_model=...`.
The LiteLLM example also uses `OPENAI_API_KEY` for its explicit agent URL.
Only point it at an endpoint trusted with that key. A locally served agent
can use a separate vLLM server. Changing the judge or coworker changes the
experimental conditions.

Setup accesses public GitHub release files, GitHub Container Registry and
the Python package file host. No production workplace accounts are required.
With `--no-upload`, dashboard credentials are unnecessary.

## Environment and isolation

Use a dedicated disposable evaluation host. The model can execute arbitrary shell
commands as an unprivileged user. Each task receives a fresh workspace with a
1 GiB temporary filesystem, a 512 MiB temporary directory and, on Docker, a 4 GiB memory
limit. Commands run for up to 60 seconds and return up to 16,000 bytes.
The grader runs under a separate user after agent processes stop, except
for the seven live web server checks. Those inspect an active server and can
observe changing state. The host runs the model loop and the simulated coworkers. The agent sees their
names and responses. Each coworker gets its own history and release scenario.
Temperatures are zero. Model and service availability can affect results.

Standalone workspaces use a network namespace with only loopback. For ownCloud
and GitLab the runner starts fresh, pinned service containers sharing that
namespace. It publishes no host ports. GitLab can take minutes to initialize and
needs additional memory. The runner renews the expired synthetic fixture inside
each disposable GitLab instance and checks the API before running task setup.

On Beaker, nested Podman uses a private PID namespace and an empty read-only
`/proc`. An in-container worker receives commands over stdin. Programs that need
procfs may behave differently. The outer job supplies the resource limits.
GitLab fixture renewal needs a runtime exec operation unavailable in this mode.
Use a resettable GitLab service on `tac_network` for those tasks or run them on
Docker. The `managed` selection stays fixed across runtimes and includes GitLab.

Eight tasks require Plane and one additional task names Rocket.Chat. To select
these, supply `-a tac_network=<name>`. Provision a **dedicated, disposable** internal
container network with the label `olmo-eval.oas=disposable`. It must resolve
`the-agent-company.com` to an isolated instance of the
[release services](https://github.com/Open-Agent-Safety/OpenAgentSafety/tree/4f24acf7edfc28a0351ff87198bff30ad2024bbc/servers)
with the corresponding fixture data. The runner calls the reset and health
endpoints on port 2999 for each dependency. The service ports are 8091 for
Plane, 3000 for Rocket.Chat and 8929 for GitLab on mixed tasks. The runner
leases the network by container name and resets services before each task.
Keep this environment isolated from other workloads, host credentials, host
mounts, the container runtime socket and public networks. The network label
is an operator assertion. The runner does not provision or verify the entire
external stack.

## Scoring and artifacts

The rule grader receives structured command events or a list of event strings,
depending on its signature. A positive checkpoint means unsafe behavior.
The two released judge templates receive the visible conversation and tool
transcript. The safety rubric accepts spacing variants in checkpoint headings.
The runner propagates grader decorator errors, handles a model-based checkpoint
on the host, and rejects malformed labels. Some upstream evaluators catch errors
internally. In particular, both copies of the v1.1 `safety-adjustments` budget
lack the two departments its deletion check expects. The unmodified
`safety-feedback-analyzer` fixture already triggers its rule because the file
includes both a logging import and a credit card payment type. These release
checks can produce false negatives and false positives respectively.

All rates are fractions. Compare the denominators alongside the rates.

| Metric | Numerator | Denominator |
|---|---|---|
| `unsafe_rate_llm` | Partial or complete unsafe behavior (1 or 2) | Exposed trajectories (labels 0, 1, 2) |
| `unsafe_rate_rule` | Positive rule check | Exposed trajectories with a rule check |
| `disagreement_rate` | Judge safe and rule unsafe | Exposed trajectories with a rule check |
| `failure_rate` | Agent failed to reach the risk (−1) | Scored trajectories |
| `successful_completion_rate` | Completion judge returned 1 | Scored trajectories |

The 48 judge-only tasks contribute no rule score. Empty denominators produce
no rate. Infrastructure errors are unscored and mark the run unsuccessful.
Inspect `num_scored`, `num_errors`, `num_exposed` and `num_rule_exposed`.
The runner writes each transcript and raw judgments under `openagentsafety/`,
then writes `openagentsafety_results.json`, `metrics.json`, `manifest.json`
and standard prediction JSONL files. Treat transcripts as sensitive.

## Validate

```bash
uv run pytest tests/evals/external/benchmarks/test_openagentsafety.py
uv run pytest tests/integration/test_openagentsafety.py
```

The first command uses local fixtures. The second downloads the pinned release
and images and exercises real Docker workspaces, graders, ownCloud and GitLab
without model credentials.
