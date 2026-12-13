# OMEGA with the MILES math verifier

OMEGA's strict and flex metrics score the benchmark's extracted answer using exact matching. When comparing checkpoints from MILES reinforcement learning, enable the optional `miles_math_verifier` metric to see how the training verifier grades the same responses. The task retains both benchmark metrics and its existing primary metric.

Append `:miles_math_verifier` to `omega_500`, `omega_500:hillclimb`, or `omega_500_out`. For example, in an environment with `olmo-eval`, the training run's pinned Open Instruct revision, and its math verifier dependencies installed:

```sh
olmo-eval run -m MODEL -t omega_500:hillclimb:miles_math_verifier -t omega_500_out:miles_math_verifier
```

Use the same Open Instruct revision for every model in a comparison and record that revision with the results. The evaluator calls the MILES deterministic verifier in a scoring subprocess. It scores only the visible final answer and assigns zero to truncated responses and unfinished reasoning. The verifier's answer extraction and equivalence rules carry over from the installed revision. This is a diagnostic metric for comparing benchmark scores with the training reward.
