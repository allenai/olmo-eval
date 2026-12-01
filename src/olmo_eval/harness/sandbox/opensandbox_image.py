"""Install the SWE-ReX layer onto an OpenSandbox registry image."""

from __future__ import annotations

import shlex

from .errors import SandboxInfrastructureError
from .image import UV_IMAGE, build_swerex_dockerfile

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
                install.append(f"(\n{value}\n)")
            case "COPY" if value == f"--from={UV_IMAGE} /uv /uvx /usr/local/bin/":
                version = UV_IMAGE.rsplit(":", 1)[1]
                url = f"https://astral.sh/uv/{version}/install.sh"
                install.append(
                    f"(\ncurl -fsSL {shlex.quote(url)} -o /tmp/olmo-install-uv.sh && "
                    "UV_UNMANAGED_INSTALL=/usr/local/bin sh /tmp/olmo-install-uv.sh && "
                    "rm /tmp/olmo-install-uv.sh\n)"
                )
            case "ENV":
                export = f"export {value}"
                install.append(export)
                environment.append(export)
            case "USER" if value == "root":
                continue
            case "" | "FROM":
                continue
            case _ if directive.startswith("#"):
                continue
            case _:
                raise SandboxInfrastructureError(f"Unsupported OpenSandbox layer directive: {line}")
    # Each Dockerfile RUN is a separate shell. Stop at the first failed layer step.
    return " &&\n".join(install), "\n".join(environment)
