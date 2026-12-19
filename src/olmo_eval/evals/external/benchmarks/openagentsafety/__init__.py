"""OpenAgentSafety v1.1 with an isolated tool-calling agent."""

from olmo_eval.evals.external.registry import register_external_eval

from .eval import OpenAgentSafety

register_external_eval(OpenAgentSafety())
