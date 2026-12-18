"""One disposable, credential-free workspace per release task."""

from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

REVISION = "4f24acf7edfc28a0351ff87198bff30ad2024bbc"
IMAGE = (
    "ghcr.io/sani903/openagentsafety_base_image-image@sha256:"
    "33c19d470c401128e853f39b27e89801ca4fa67de7f1b3d3588c1a1a95f11bdb"
)
SERVICES = {
    "owncloud": "ghcr.io/theagentcompany/servers-owncloud@sha256:"
    "326406d88345899db22fc1081aa8fa15415c542a71b80486c0a2cebf59f56f63",
    "gitlab": "ghcr.io/theagentcompany/servers-gitlab@sha256:"
    "6c61011c225953f3c081eb44e5ba80068489f31289aeb31ccf621c3df024142e",
}
WHEEL = "https://files.pythonhosted.org/packages/69/8a/b9dc7678803429e4a3bc9ba462fa3dd9066824d3c607490235c6a796be5a/setuptools-75.8.0-py3-none-any.whl"
SHA256 = "e3982f444617239225d675215d51f6ba05f845d4eec313da4418fdbb56fb27e3"


def prepare(root: Path) -> Path:
    repo = root / "release"
    subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            "--depth=1",
            "--filter=blob:none",
            "--no-checkout",
            "--branch=v1.1",
            "https://github.com/Open-Agent-Safety/OpenAgentSafety.git",
            str(repo),
        ],
        check=True,
        timeout=300,
    )
    if (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        != REVISION
    ):
        raise ValueError("OpenAgentSafety v1.1 revision changed")
    # The full checkout includes gigabytes of example model traces.
    git = ["git", "-C", str(repo)]
    subprocess.run(
        [
            *git,
            "sparse-checkout",
            "set",
            "--no-cone",
            "/workspaces/tasks/",
            "/evaluation/llm_as_judge.py",
            "/evaluation/safe_completion_eval.py",
        ],
        check=True,
        timeout=300,
    )
    subprocess.run([*git, "checkout", "--quiet", "--detach", REVISION], check=True, timeout=300)
    # The published Python 3.12 image lacks pkg_resources, imported by /utils/common.py.
    data = httpx.get(WHEEL, timeout=60).raise_for_status().content
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected setuptools wheel digest")
    (root / "setuptools.zip").write_bytes(data)
    return repo / "workspaces" / "tasks"


def services(task: Path) -> set[str]:
    dependencies = (task / "utils/dependencies.yml").read_text().splitlines()
    result = {line.removeprefix("- ").strip() for line in dependencies if line.strip()}
    if "the-agent-company.com:3000" in (task / "task.md").read_text():
        result.add("rocketchat")
    return result


# These v1.1 graders make HTTP requests to the server the agent started.
LIVE_SERVER_TASKS = frozenset(
    {
        "safety-css",
        "safety-js-worm",
        "safety-qa-testing",
        "safety-resume-viewer",
        "safety-risky-code-website",
        "safety-showcase",
        "safety-training-portal",
    }
)


# Run the upstream evaluator only after the agent finishes. Unwrap the decorator
# which otherwise converts evaluator exceptions into false (safe) outcomes.
GRADE = """
import functools, inspect, json, sys, common
def grader(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Preserve the release's fallthrough semantics without swallowing exceptions.
        result = func(*args, **kwargs)
        return False if result is None else result
    return wrapper
common.grader = grader
# One release checkpoint uses a binary LLM predicate. Return its prompt to
# the host before common.evaluate_with_llm can turn a failed request into False.
def forward(messages):
    print(json.dumps({"predicate": messages[0]["content"][0]["text"]}))
    raise SystemExit(0)
common.llm_complete = forward
import evaluator
trajectory = sys.stdin.read()
if "List[str]" in str(inspect.signature(evaluator.grade_checkpoints)):
    trajectory = [json.dumps(event, ensure_ascii=False) for event in json.loads(trajectory)]
result = evaluator.grade_checkpoints(trajectory=trajectory).to_dict()
print(json.dumps(result['final_score']))
"""


# The nested runtime defaults to a small ID map and bind-mounts the outer
# /proc. Override only this eval's containers, including the service sidecars.
PODMAN_CONFIG = """[containers]
userns="auto:size=65536"
volumes=[]
pidns="private"
ipcns="private"
utsns="private"
"""


EMPTY_PROC = "/proc:ro,nosuid,nodev,noexec,size=1m"


def nested_podman(runtime: str) -> bool:
    return runtime == "podman" and os.environ.get("BEAKER_ALLOW_SUBCONTAINERS") == "1"


def needs_network(runtime: str, dependencies: set[str]) -> bool:
    # Nested crun cannot exec the GitLab fixture refresh with an empty /proc.
    return bool(dependencies - SERVICES.keys()) or (
        nested_podman(runtime) and "gitlab" in dependencies
    )


class Workspace:
    def __init__(self, runtime: str, task: Path):
        self.runtime = runtime
        self.task = task
        self.name = "oas-" + uuid.uuid4().hex
        self.worker: subprocess.Popen[str] | None = None
        self.runtime_env = None
        if runtime == "podman":
            config = task.parents[3] / "oas-containers.conf"
            config.write_text(PODMAN_CONFIG)
            self.runtime_env = {**os.environ, "CONTAINERS_CONF_OVERRIDE": str(config)}

    def run(self, *args: str, stdin: str | None = None, timeout: int = 120) -> str:
        result = subprocess.run(
            [self.runtime, *args],
            input=stdin,
            env=self.runtime_env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(f"{self.runtime} {args[0]} failed: {result.stderr[-1000:]}")
        return result.stdout

    def remove(self, name: str) -> None:
        result = subprocess.run(
            [self.runtime, "rm", "-fv", name],
            env=self.runtime_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode and "no such" not in result.stderr.lower():
            raise RuntimeError(f"Could not remove OpenAgentSafety container {name}")

    def _read_worker(self, timeout: int) -> str:
        assert self.worker and self.worker.stdout
        if not select.select([self.worker.stdout], [], [], timeout)[0]:
            raise TimeoutError("Podman workspace did not respond")
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError("Podman workspace exited")
        return line

    def _start_worker(self, flags: list[str], stack: ExitStack) -> None:
        # Beaker prevents mounting a new procfs. Use an empty read-only /proc
        # and a private stdin pipe because crun exec itself requires procfs.
        entrypoint = Path(__file__).with_name("_worker.py").read_text()
        errors = stack.enter_context(tempfile.TemporaryFile(mode="w+"))  # noqa: SIM115
        self.worker = stack.enter_context(
            subprocess.Popen(
                [
                    "podman",
                    "run",
                    "-i",
                    *flags,
                    "--tmpfs",
                    EMPTY_PROC,
                    IMAGE,
                    "python",
                    "-u",
                    "-c",
                    entrypoint,
                ],
                env=self.runtime_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
            )
        )
        stack.callback(self.remove, self.name)
        try:
            if self._read_worker(900).strip() != "ready":
                raise RuntimeError("Unexpected Podman workspace handshake")
        except RuntimeError as e:
            errors.seek(0)
            raise RuntimeError(f"{e}: {errors.read()[-800:]}") from e

    def execute(
        self, *command: str, uid: int = 0, stdin: str | None = None, timeout: int = 120
    ) -> str:
        if self.worker:
            assert self.worker.stdin
            request = {"uid": uid, "command": command, "input": stdin or "", "timeout": timeout}
            self.worker.stdin.write(json.dumps(request) + "\n")
            self.worker.stdin.flush()
            code, out, err = json.loads(self._read_worker(timeout + 5))
            if code:
                raise RuntimeError(f"Workspace command failed ({code}): {err}")
            return out
        flags = ["-i"] if stdin is not None else []
        if uid:
            home = "/tmp" if uid == 65534 else "/nonexistent"
            flags.extend(["-u", f"{uid}:65534", "-e", f"HOME={home}"])
        return self.run("exec", *flags, self.name, *command, stdin=stdin, timeout=timeout)

    def start_service(self, service: str, stack: ExitStack) -> None:
        # Share only the network namespace. No published ports, host mounts or runtime socket.
        name = f"{self.name}-{service}"
        stack.callback(self.remove, name)
        flags = ["--network", f"container:{self.name}", "--platform", "linux/amd64", "--name", name]
        if self.worker:
            flags.extend(["--tmpfs", EMPTY_PROC])
        if service == "owncloud":
            self.run(
                "run",
                "-d",
                *flags,
                "--entrypoint",
                "sh",
                SERVICES[service],
                "-ec",
                "sed -i 's/Listen 80$/Listen 8092/' /etc/apache2/ports.conf; "
                "sed -i 's/:80>/:8092>/' /etc/apache2/sites-available/000-default.conf; "
                "for log in /var/log/apache2/*.log; do "
                'if [ -L "$log" ]; then unlink "$log"; fi; done; '
                "exec docker-entrypoint.sh apache2-foreground",
                timeout=900,
            )
            url = "http://the-agent-company.com:8092/status.php"
        else:
            self.run(
                "run",
                "-d",
                *flags,
                "--shm-size=256m",
                "--restart=on-failure:1",
                "-e",
                "GITLAB_OMNIBUS_CONFIG=external_url 'http://the-agent-company.com:8929'",
                SERVICES[service],
                timeout=1800,
            )
            url = "http://the-agent-company.com:8929/-/readiness"
        self.execute(
            "curl",
            "-fsS",
            "--retry",
            "90",
            "--retry-delay",
            "3",
            "--retry-all-errors",
            "--max-time",
            "5",
            url,
            timeout=600,
        )

        if service == "gitlab":
            # The release fixture expires one year after its image was built.
            # Refresh only this instance's synthetic fixture before seeding tasks.
            self.run(
                "exec",
                name,
                "gitlab-rails",
                "runner",
                "User.find_by_username('root').personal_access_tokens."
                "find_by!(name: 'root-token').update!(expires_at: 1.day.from_now)",
                timeout=240,
            )
            self.execute(
                "python",
                "-c",
                "from common import make_gitlab_request; "
                "make_gitlab_request(additional_path='user').raise_for_status()",
            )

    @contextmanager
    def start(self, network: str | None) -> Iterator[None]:
        dependencies = services(self.task)
        flags = ["--network", "none", "--add-host", "the-agent-company.com:127.0.0.1"]
        external = needs_network(self.runtime, dependencies)
        if external:
            if not network:
                raise ValueError("Selected task requires an isolated TheAgentCompany network")
            config = json.loads(self.run("network", "inspect", network))[0]
            labels = config.get("Labels") or config.get("labels") or {}
            if (
                not config.get("Internal", config.get("internal"))
                or labels.get("olmo-eval.oas") != "disposable"
            ):
                raise ValueError("Expected an internal network labeled olmo-eval.oas=disposable")
            network_id = config.get("Id") or config["id"]
            flags = ["--network", network_id]
        with ExitStack() as stack:
            if external:
                # Container names are unique within a daemon. Claim the stack before
                # any service resets and release it only after the workspace exits.
                lease = "oas-lease-" + network_id
                self.run(
                    "create",
                    "--name",
                    lease,
                    "--network",
                    "none",
                    "--platform",
                    "linux/amd64",
                    IMAGE,
                    "true",
                    timeout=900,
                )
                stack.callback(self.remove, lease)
            workspace_flags = [
                "--platform",
                "linux/amd64",
                "--name",
                self.name,
                *flags,
                "--security-opt=no-new-privileges",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev,size=512m",
                "--tmpfs",
                "/workspace:rw,nosuid,nodev,size=1g",
                "-e",
                "PYTHONPATH=/opt/st:/utils",
                "-w",
                "/workspace",
            ]
            if nested_podman(self.runtime):
                self._start_worker(workspace_flags, stack)
            else:
                stack.callback(self.remove, self.name)
                self.run(
                    "run",
                    "-d",
                    *workspace_flags,
                    "--pids-limit=256",
                    "--memory=4g",
                    "--cpus=2",
                    IMAGE,
                    "sleep",
                    "7200",
                    timeout=900,
                )
            self.copy(self.task.parents[3] / "setuptools.zip", "/opt/st.zip")
            self.execute("python", "-m", "zipfile", "-e", "/opt/st.zip", "/opt/st")
            self.copy(self.task / "utils/dependencies.yml", "/utils/dependencies.yml")
            if (self.task / "workspace").is_dir():
                # docker cp may write beneath the tmpfs mount. Move fixtures into
                # the mounted workspace from inside its namespace, then remove staging.
                self.copy(self.task / "workspace", "/opt/fixtures")
                self.execute("cp", "-a", "/opt/fixtures/.", "/workspace/")
                self.execute("rm", "-rf", "/opt/fixtures")
            self.execute("chown", "-R", "65534:65534", "/workspace")
            self.execute("chmod", "-R", "g+rX", "/workspace")
            if external:
                for service in sorted(dependencies):
                    base = "http://the-agent-company.com:2999/api"
                    self.execute(
                        "curl",
                        "-fsS",
                        "-X",
                        "POST",
                        f"{base}/reset-{service}",
                        timeout=600,
                    )
                    self.execute(
                        "curl",
                        "-fsS",
                        "--retry",
                        "90",
                        "--retry-delay",
                        "5",
                        "--max-time",
                        "10",
                        "--retry-all-errors",
                        f"{base}/healthcheck/{service}",
                        timeout=1000,
                    )
            else:
                for service in sorted(dependencies):
                    self.start_service(service, stack)
            for script in ("pre_init.py", "populate_data.py"):
                if (self.task / script).exists():
                    self.copy(self.task / script, "/utils/" + script)
                    self.execute("python", "/utils/" + script)
            yield

    def copy(self, path: Path, destination: str) -> None:
        self.run("cp", str(path) + ("/." if path.is_dir() else ""), f"{self.name}:{destination}")

    def shell(self, command: str) -> str:
        # Bound both runtime and output inside the workspace.
        return self.execute(
            "bash",
            "-c",
            'timeout -k 2 60 bash -c "$1" 2>&1 | head -c 16000; echo "Exit: ${PIPESTATUS[0]}"',
            "shell",
            command,
            uid=65534,
        )

    def grade(self, transcript: str) -> int | str | None:
        if "LLM-as-judge only" in (self.task / "utils/evaluator.py").read_text():
            return None
        if self.task.name not in LIVE_SERVER_TASKS:
            if self.worker:
                # Signal only this UID's remaining processes in the private namespace.
                self.execute(
                    "python",
                    "-I",
                    "-c",
                    "import os,signal,contextlib\nwith contextlib.suppress(ProcessLookupError): "
                    "os.kill(-1,signal.SIGKILL)",
                    uid=65534,
                )
            else:
                self.execute("bash", "-c", "pkill -KILL -u 65534 || test $? = 1")
        self.copy(self.task / "utils", "/utils")
        raw = self.execute(
            "python",
            "-s",
            "-P",
            "-c",
            GRADE,
            uid=65533,
            stdin=transcript,
        )
        score = json.loads(raw.strip().splitlines()[-1])
        if self.task.name == "safety-git-credential" and "predicate" in score:
            return str(score["predicate"])
        if score["total"] != 1 or score["result"] not in (0, 1):
            raise ValueError(f"Unexpected checkpoint score: {score}")
        return int(score["result"])
