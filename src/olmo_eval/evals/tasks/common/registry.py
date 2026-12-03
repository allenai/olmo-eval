"""Task registry for registering and retrieving tasks by name.

Task specs follow the format: task_name[:variant1[:variant2...]]

Examples:
    - "arc_easy" - base task
    - "arc_easy:mc" - task with a multiple-choice variant
    - "arc_easy:mc:full" - task with stacked variants
    - "humaneval:3shot:bpb" - task with composable evaluation variants
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, TypeVar

from olmo_eval.common.scorers.llm_judge import judge_env_overrides

from .base import SandboxEnv, Task, TaskConfig

T = TypeVar("T", bound=type[Task])

# Module-level registries
_tasks: dict[str, type[Task]] = {}
_configs: dict[str, TaskConfig] = {}
_variants: dict[str, dict[str, dict[str, Any]]] = {}


def _build_config(name: str, cls: type[Task]) -> TaskConfig:
    """Build TaskConfig from class attributes."""
    kwargs: dict[str, Any] = {}
    for field in TaskConfig.__dataclass_fields__:
        if field == "name":
            continue
        for klass in cls.__mro__:
            if field in klass.__dict__:
                kwargs[field] = klass.__dict__[field]
                break

    return TaskConfig(name=name, **kwargs)


def register(name: str) -> Callable[[T], T]:
    """Register a task class with a name.

    Config is built from class attributes that match TaskConfig fields.
    Dynamically created classes are added to their module's namespace for pickling.

    Usage:
        @register("mmlu")
        class MMLU(Task):
            data_source = DataSource(path="cais/mmlu")
            metrics = (AccuracyMetric(),)
            ...
    """
    import sys

    def decorator(cls: T) -> T:
        if name in _tasks:
            raise ValueError(f"Task '{name}' already registered")
        _tasks[name] = cls
        _configs[name] = _build_config(name, cls)

        # Make dynamically created classes picklable by adding to module namespace
        module = sys.modules.get(cls.__module__)
        if module is not None and not hasattr(module, cls.__name__):
            setattr(module, cls.__name__, cls)

        return cls

    return decorator


def register_variant(task_name: str, variant: str, **overrides: Any) -> None:
    """Register a variant for a task.

    Variants are composable task presets. They can change formatting, metrics,
    few-shot settings, data sources, or any other TaskConfig field.

    Args:
        task_name: Name of the base task (must already be registered).
        variant: Name of the variant (e.g., "mc", "gen").
        **overrides: TaskConfig field overrides for this variant.

    Raises:
        ValueError: If the task is not registered, or if the resulting task
            spec collides with a registered suite name.
    """
    if task_name not in _tasks:
        raise ValueError(
            f"Cannot register variant '{variant}' for unknown task '{task_name}'. "
            f"Register the task first using @register()."
        )

    from olmo_eval.evals.suites.registry import suite_exists

    spec = f"{task_name}:{variant}"
    if suite_exists(spec):
        raise ValueError(
            f"Task spec {spec!r} collides with a registered suite name. "
            f"Rename the suite to avoid ambiguity."
        )

    _variants.setdefault(task_name, {})[variant] = overrides


def register_sampling_variant(spec: str, variant: str, **sampling: Any) -> str:
    """Register ``spec`` with only some of its sampling settings changed, and return the new spec.

    A variant's ``sampling_params`` replaces the whole block, so stacking one on ``spec``
    would drop what ``spec``'s own variants set there (a pass@k sample count, say). This
    instead folds ``spec``'s variants and the changed fields into one variant of its base
    task: ``register_sampling_variant("hmmt_feb_2025:pass_at_8", "t10", temperature=1.0)``
    registers and returns ``hmmt_feb_2025:pass_at_8_t10``.

    Args:
        spec: A registered task spec (``task_name[:variant...]``).
        variant: Suffix naming the change; joined to ``spec``'s variants with ``_``.
        **sampling: ``SamplingParams`` fields to change.
    """
    parts = spec.split(":")
    for i in range(len(parts), 0, -1):
        task_name = ":".join(parts[:i])
        if task_name in _tasks:
            variants = parts[i:]
            break
    else:
        raise ValueError(f"Unknown task in spec {spec!r}")

    config = _configs[task_name]
    overrides: dict[str, Any] = {}
    for name in variants:
        if name not in _variants.get(task_name, {}):
            raise ValueError(f"Unknown variant {name!r} in spec {spec!r}")
        overrides.update(_variants[task_name][name])
        config = replace(config, **_variants[task_name][name])
    if config.sampling_params is None:
        raise ValueError(f"{spec!r} has no sampling settings to change")
    overrides["sampling_params"] = replace(config.sampling_params, **sampling)

    name = "_".join([*variants, variant])
    register_variant(task_name, name, **overrides)
    return f"{task_name}:{name}"


def _parse_bool(value_str: str, key: str) -> bool:
    """Coerce an override value to a bool (true/false/1/0, case-insensitive)."""
    normalized = value_str.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"Invalid boolean for {key}: {value_str!r} (expected true/false or 1/0)")


def parse_overrides(override_str: str) -> dict[str, Any]:
    """Parse 'key=value,key=value' into dict with type coercion.

    Supports JSON values for complex configs (e.g., extra_loader_config={"distributed":true}).

    Args:
        override_str: Override string like "temperature=0.6,max_tokens=512"

    Returns:
        Dict with appropriately typed values.

    Examples:
        >>> parse_overrides("temperature=0.6,max_tokens=512")
        {"temperature": 0.6, "max_tokens": 512}
        >>> parse_overrides("provider=vllm")
        {"provider": "vllm"}
        >>> parse_overrides('extra_loader_config={"distributed":true}')
        {"extra_loader_config": {"distributed": True}}
    """
    import json

    if not override_str:
        return {}

    result: dict[str, Any] = {}
    decoder = json.JSONDecoder()
    i = 0

    while i < len(override_str):
        # Skip commas and whitespace
        while i < len(override_str) and override_str[i] in ", ":
            i += 1
        if i >= len(override_str):
            break

        # Find key=value
        eq_pos = override_str.find("=", i)
        if eq_pos == -1:
            break

        key = override_str[i:eq_pos].strip()
        i = eq_pos + 1

        # Parse value - use raw_decode for JSON, otherwise read until comma
        if i < len(override_str) and override_str[i] in "{[":
            value, end = decoder.raw_decode(override_str, i)
            i = end
        else:
            comma_pos = override_str.find(",", i)
            value_str = (override_str[i:comma_pos] if comma_pos != -1 else override_str[i:]).strip()
            i = comma_pos if comma_pos != -1 else len(override_str)

            # Type coercion
            if key in {
                "num_fewshot",
                "limit",
                "fewshot_seed",
                "seed",
                "max_length",
                "max_tokens",
                "judge_max_tokens",
                "max_model_len",
                "top_k",
                "num_samples",
                "truncate_prompt_tokens",
            }:
                value = int(value_str)
            elif key in {"temperature", "top_p", "judge_temperature"}:
                value = float(value_str)
            elif key == "thinking_prefilled" and value_str.strip().lower() == "auto":
                value = "auto"
            elif key in {"strip_thinking", "strip_unclosed_thinking", "thinking_prefilled"}:
                value = _parse_bool(value_str, key)
            elif key == "dependencies":
                # Dependencies should be parsed as JSON list
                import json as json_module

                try:
                    value = json_module.loads(value_str)
                except json_module.JSONDecodeError:
                    # If not valid JSON, treat as single dependency
                    value = [value_str]
            else:
                value = value_str

        result[key] = value

    return result


def parse_task_spec(spec: str) -> tuple[str, list[str], dict[str, Any]]:
    """Parse a task spec into (task_name, variants, overrides).

    Spec format: task_name[:variant1[:variant2...]]

    Args:
        spec: Task specification string.

    Returns:
        Tuple of (task_name, variants, overrides). Variants is a list (may be empty).
        Overrides is always an empty dict.

    Examples:
        >>> parse_task_spec("arc_easy")
        ("arc_easy", [], {})
        >>> parse_task_spec("arc_easy:mc")
        ("arc_easy", ["mc"], {})
        >>> parse_task_spec("arc_easy:mc:full")
        ("arc_easy", ["mc", "full"], {})
        >>> parse_task_spec("humaneval:3shot:bpb")
        ("humaneval", ["3shot", "bpb"], {})
    """
    # Split on : to get task name and variants
    parts = spec.split(":")
    task_name = parts[0]
    variants = parts[1:] if len(parts) > 1 else []

    return task_name, variants, {}


def get_base_task_name(spec: str) -> str:
    """Extract the base task name from a spec, stripping priority suffix.

    This is useful for validation when you need to check if a task exists
    without caring about the priority suffix (@high).

    Args:
        spec: Task specification string (e.g., "arc_easy@high")

    Returns:
        Base task name with variants but without priority
        (e.g., "arc_easy" or "arc_easy:mc")

    Examples:
        >>> get_base_task_name("arc_easy")
        "arc_easy"
        >>> get_base_task_name("arc_easy:mc")
        "arc_easy:mc"
        >>> get_base_task_name("arc_easy@high")
        "arc_easy"
        >>> get_base_task_name("arc_easy:mc@high")
        "arc_easy:mc"
    """
    # Strip priority suffix (e.g., "@high")
    base = spec.rsplit("@", 1)[0] if "@" in spec else spec
    return base


@dataclass(frozen=True)
class ResolvedSpec:
    """A task spec split into its registered task and the variants applied to it.

    Attributes:
        task_name: The registered task, which may itself contain colons.
        variants: The variant names after it, in the order they are applied.
        overrides: Each variant's ``TaskConfig`` field overrides, in the same order.
    """

    task_name: str
    variants: tuple[str, ...]
    overrides: tuple[Mapping[str, Any], ...]


def resolve_task_spec(spec: str) -> ResolvedSpec:
    """Split ``spec`` into its registered task and the variants applied to it.

    Task names may contain colons, so the longest registered prefix is the task and
    the remaining segments are its variants. Variants apply left to right, and a field
    that two of them set takes the later one's value. ``mbpp:olmo3base:bpb`` is the
    task ``mbpp:olmo3base`` with the ``bpb`` variant; ``mbpp:bpb:olmo3base`` is the
    task ``mbpp:bpb`` with the ``olmo3base`` variant.

    Raises:
        KeyError: If no registered task matches, or a variant is not registered for it.
    """
    parts = spec.split(":")
    task_name = parts[0]
    variants = parts[1:]
    for i in range(len(parts), 0, -1):
        candidate = ":".join(parts[:i])
        if candidate in _tasks:
            task_name, variants = candidate, parts[i:]
            break

    if task_name not in _tasks:
        available = ", ".join(sorted(_tasks.keys()))
        raise KeyError(f"Unknown task '{task_name}'. Available: {available}")

    registered = _variants.get(task_name, {})
    overrides: list[Mapping[str, Any]] = []
    for variant in variants:
        if not variant or variant not in registered:
            available_variants = ", ".join(sorted(registered)) if registered else "none"
            raise KeyError(
                f"Unknown variant '{variant}' for task '{task_name}'. "
                f"Available: {available_variants}"
            )
        overrides.append(MappingProxyType(registered[variant]))

    return ResolvedSpec(task_name, tuple(variants), tuple(overrides))


def get_task(spec: str, config_overrides: dict[str, Any] | None = None) -> Task:
    """Instantiate a task by spec.

    Spec format: task_name[:variant1[:variant2...]]

    Task names with colons (e.g., "humaneval:bpb") are checked first before
    parsing as base_task:variant.

    Args:
        spec: Task specification (e.g., "arc_easy", "arc_easy:mc:full").
        config_overrides: Additional config overrides to apply (highest priority).

    Returns:
        Instantiated Task with config (and variant if specified).

    Raises:
        KeyError: If task_name is not registered.
    """
    resolved = resolve_task_spec(spec)
    task_name = resolved.task_name
    config = _configs[task_name]
    for overrides in resolved.overrides:
        config = replace(config, **overrides)

    # A judged task takes its judge from $OLMO_EVAL_JUDGE unless the overrides name a
    # judge model, which then wins with its task's default effort and budget.
    default_judge = config.judge_model
    if _tasks[task_name].judged and "judge_model" not in (config_overrides or {}):
        config = replace(config, **judge_env_overrides())

    # Apply additional config overrides (highest priority)
    if config_overrides:
        config = replace(config, **config_overrides)

    # A task's judge temperature is tuned for its default judge, and reasoning judges
    # reject one, so another judge gets none unless the overrides set it too.
    if config.judge_model != default_judge and "judge_temperature" not in (config_overrides or {}):
        config = replace(config, judge_temperature=None)

    return _tasks[task_name](config)


def list_tasks() -> list[str]:
    """List all registered task names."""
    return sorted(_tasks.keys())


def list_variants(task_name: str | None = None) -> dict[str, list[str]]:
    """List available variants, optionally filtered by task.

    Args:
        task_name: If provided, only return variants for this task.

    Returns:
        Dict mapping task names to their available variants.
    """
    if task_name:
        return {task_name: list(_variants.get(task_name, {}).keys())}
    return {name: list(variants.keys()) for name, variants in _variants.items()}


def task_exists(spec: str) -> bool:
    """Check if a task spec is valid (task exists and variants are registered).

    Handles task names containing colons (e.g., "naturalqs:mc") by trying
    progressively shorter prefixes, matching the logic in get_task().

    Args:
        spec: Task specification string.

    Returns:
        True if the task exists and all variants are valid, False otherwise.
    """
    parts = spec.split(":")
    task_name = None
    variants: list[str] = []

    for i in range(len(parts), 0, -1):
        candidate = ":".join(parts[:i])
        if candidate in _tasks:
            task_name = candidate
            variants = [v for v in parts[i:] if v]
            break

    if task_name is None:
        return False

    for variant in variants:
        if not variant:
            return False
        if task_name not in _variants or variant not in _variants[task_name]:
            return False

    return True


def clear_registry() -> None:
    """Clear registry (useful for testing)."""
    _tasks.clear()
    _configs.clear()
    _variants.clear()


def register_subtasks(
    base_class: type[Task],
    subtasks: list[str],
    *,
    task_prefix: str,
    data_source: str,
    subtask_attr: str = "subset",
    class_attrs: dict[str, Any] | None = None,
    variants: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Register multiple subtasks from a base class.

    This is useful for tasks like MMLU (many subjects) or multilingual MBPP
    (many languages) where you want to generate many similar task registrations.

    Args:
        base_class: The base Task class to subclass.
        subtasks: List of subtask identifiers (e.g., language codes, subject names).
        task_prefix: Prefix for task names (e.g., "mt_mbpp" -> "mt_mbpp_python").
        data_source: HuggingFace dataset path. Each subtask becomes the subset.
        subtask_attr: Class attribute name that receives the subtask identifier.
            Defaults to "subset". Use "language" for multilingual tasks, etc.
        class_attrs: Additional class attributes applied to all generated tasks.
        variants: Dict mapping variant names to their config overrides.

    Example:
        ```python
        register_subtasks(
            base_class=MultilingualMBPPTask,
            subtasks=["python", "java", "rust"],
            task_prefix="mt_mbpp",
            data_source="allenai/multilingual_mbpp",
            subtask_attr="language",
            class_attrs={
                "metrics": (),
                "sampling_params": SamplingParams(max_tokens=1024),
            },
            variants={
                "bpb": {"formatter": PPLFormatter(), "metrics": (BPBMetricInstanceAvg(),)},
                "3shot": {"num_fewshot": 3},
            },
        )
        # Registers: mt_mbpp_python, mt_mbpp_java, mt_mbpp_rust
        # With variants: mt_mbpp_python:bpb, mt_mbpp_python:3shot, etc.
        ```
    """
    from olmo_eval.data import DataSource

    for subtask in subtasks:
        task_name = f"{task_prefix}_{subtask}"
        class_name = f"{base_class.__name__}_{subtask.title().replace('-', '_')}"

        # Build class attributes
        attrs: dict[str, Any] = {
            subtask_attr: subtask,
            "data_source": DataSource(path=data_source, subset=subtask),
            # Required for pickling: class must be findable via module.class_name
            "__module__": base_class.__module__,
            "__qualname__": class_name,
        }
        if class_attrs:
            attrs.update(class_attrs)

        # Create and register the subclass
        cls = type(class_name, (base_class,), attrs)

        # Make class picklable by adding to the base class's module namespace
        import sys

        setattr(sys.modules[base_class.__module__], class_name, cls)

        register(task_name)(cls)

        # Register variants
        if variants:
            for variant_name, overrides in variants.items():
                register_variant(task_name, variant_name, **overrides)


def get_task_dependencies(specs: list[str]) -> list[str]:
    """Extract and merge dependencies from multiple task specs.

    Collects all runtime dependencies from the specified tasks, merges them,
    and removes duplicates while preserving order.

    Args:
        specs: List of task specifications (e.g., ["my_task", "other_task:variant"]).

    Returns:
        Deduplicated list of package dependencies (preserving order of first occurrence).

    Examples:
        >>> get_task_dependencies(["task_with_deps", "task_without_deps"])
        ["special-lib==1.0", "another-pkg"]
    """
    all_deps: list[str] = []
    for spec in specs:
        task = get_task(spec)
        if task.config.dependencies:
            all_deps.extend(task.config.dependencies)
    # Dedupe preserving order
    return list(dict.fromkeys(all_deps))


def get_sandbox_envs(specs: list[str]) -> list[SandboxEnv]:
    """Collect unique sandbox environments from task specs.

    Returns:
        Deduplicated list of SandboxEnv objects (by name).

    Raises:
        ValueError: If two tasks declare the same sandbox_env name with different deps.
    """
    envs: dict[str, SandboxEnv] = {}
    for spec in specs:
        task = get_task(spec)
        senv = task.config.sandbox_env
        if senv is None:
            continue
        if senv.name in envs and envs[senv.name] != senv:
            raise ValueError(
                f"Conflicting sandbox_env for '{senv.name}': "
                f"{envs[senv.name].dependencies} vs {senv.dependencies}"
            )
        envs[senv.name] = senv
    return list(envs.values())
