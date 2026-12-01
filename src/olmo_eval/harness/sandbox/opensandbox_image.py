"""Image preparation shared by OpenSandbox deployments and the task image builder."""

from __future__ import annotations

import hashlib
import os
import shlex
from pathlib import Path

from .errors import SandboxInfrastructureError
from .image import UV_IMAGE, _dockerfile_user, build_context_hash, build_swerex_dockerfile

DEFAULT_IMAGE_PREFIX = "us-docker.pkg.dev/ai2-skiff2-oe-rl-sandbox/docker-hub-remote-repository"


def mirror_image(image: str, prefix: str) -> str:
    """Expand Docker Hub shorthand through the mirror, preserving qualified references."""
    host, slash, _ = image.partition("/")
    if not prefix or (slash and ("." in host or ":" in host or host == "localhost")):
        return image
    return f"{prefix.rstrip('/')}/{image if slash else f'library/{image}'}"


def registry_layer(base: str, extra: tuple[str, ...] = ()) -> tuple[str, str]:
    """Translate the default swe-rex Dockerfile layer to an install and an ENV script."""
    dockerfile = build_swerex_dockerfile(base, extra).replace("\\\n", "")
    install = []
    environment = []
    for line in dockerfile.splitlines():
        directive, _, value = line.strip().partition(" ")
        match directive:
            case "RUN":
                install.append(value)
            case "COPY" if value == f"--from={UV_IMAGE} /uv /uvx /usr/local/bin/":
                version = UV_IMAGE.rsplit(":", 1)[1]
                url = f"https://astral.sh/uv/{version}/install.sh"
                install.append(
                    f"curl -fsSL {shlex.quote(url)} -o /tmp/olmo-install-uv.sh && "
                    "UV_UNMANAGED_INSTALL=/usr/local/bin sh /tmp/olmo-install-uv.sh && "
                    "rm /tmp/olmo-install-uv.sh"
                )
            case "ENV":
                environment.append(f"export {value}")
            case "USER" if value == "root":
                continue
            case "" | "FROM":
                continue
            case _ if directive.startswith("#"):
                continue
            case _:
                raise SandboxInfrastructureError(f"Unsupported OpenSandbox layer directive: {line}")
    # Each Dockerfile RUN is a separate shell. Stop at the first failed layer step.
    return " &&\n".join(f"(\n{command}\n)" for command in install), "\n".join(environment)


def task_image(
    context: Path, extra: tuple[str, ...] = (), *, registry: str | None = None
) -> tuple[str, str]:
    """Return the registry reference and pristine combined Dockerfile for a task context."""
    registry = (registry or os.environ.get("OLMO_OPENSANDBOX_TASK_REGISTRY", "")).rstrip("/")
    if not registry:
        raise SandboxInfrastructureError(
            "OLMO_OPENSANDBOX_TASK_REGISTRY is required for OpenSandbox task Dockerfiles. "
            "Build and push them with scripts/opensandbox/build_push_task_images.py."
        )
    task_dockerfile = context / "Dockerfile"
    try:
        layer = build_swerex_dockerfile(
            "scratch", extra, pristine=True, user=_dockerfile_user(task_dockerfile)
        )
        body = "\n".join(line for line in layer.splitlines() if not line.startswith("FROM "))
        combined = task_dockerfile.read_text().rstrip("\n") + "\n" + body + "\n"
        context_hash = build_context_hash(context)
    except OSError as exc:
        raise SandboxInfrastructureError(
            f"Could not read OpenSandbox task context {context}: {exc}"
        ) from exc
    digest = hashlib.sha256(combined.encode() + b"\0" + context_hash.encode())
    return f"{registry}/olmo-eval-task:{digest.hexdigest()[:24]}", combined
