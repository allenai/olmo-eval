#!/usr/bin/env python3
"""Check SWE-bench image startup and long SWE-ReX requests on a live OpenSandbox."""

import argparse
import asyncio
import json
import os
import time
import uuid
from functools import partial

from opensandbox import SandboxManager
from swerex.runtime.abstract import BashAction, CreateBashSessionRequest

from olmo_eval.evals.external.benchmarks.swe_bench.grader import TESTBED_DIR
from olmo_eval.evals.external.benchmarks.swe_bench.loader import load_instances, select_instances
from olmo_eval.evals.external.benchmarks.swe_bench.task import IMAGE_SOURCES
from olmo_eval.harness.sandbox.config import SandboxConfig, SandboxMode
from olmo_eval.harness.sandbox.opensandbox_deployment import (
    APP_TAG,
    OpenSandboxDeployment,
    _matching_sandboxes,
    janitor,
)


async def smoke(image: str) -> bool:
    deployment = OpenSandboxDeployment(
        SandboxConfig(
            image=image,
            mode=SandboxMode.OPENSANDBOX,
            working_dir=TESTBED_DIR,
            deployment_timeout=900,
        )
    )
    app = deployment.settings.app_name
    print(f"app_name={app}", flush=True)
    print(f"image={image}", flush=True)
    returned = False
    remaining = None
    try:
        try:
            await deployment.start()
        finally:
            print(f"create_seconds={deployment.create_seconds:.3f}", flush=True)
            print(f"layer_install_seconds={deployment.layer_install_seconds:.3f}", flush=True)
        runtime = deployment.runtime
        assert runtime is not None
        await runtime.create_session(CreateBashSessionRequest(session="smoke"))
        for key, command in (
            ("env", "env"),
            ("id", "id"),
            ("pwd", "pwd"),
            ("which", "which python python3 pip git"),
        ):
            result = await runtime.run_in_session(
                BashAction(session="smoke", command=command, timeout=30, check="silent")
            )
            print(f"{key}={json.dumps(result.output)}", flush=True)
        started = time.monotonic()
        try:
            result = await runtime.run_in_session(
                BashAction(session="smoke", command="sleep 150; echo done", timeout=170)
            )
            returned = result.exit_code == 0 and "done" in (result.output or "").splitlines()
            print(f"long_command_output={json.dumps(result.output)}", flush=True)
        finally:
            print(f"long_command_seconds={time.monotonic() - started:.3f}", flush=True)
            print(f"long_command_returned={json.dumps(returned)}", flush=True)
    except Exception as exc:
        print(f"error={json.dumps(str(exc))}", flush=True)
    finally:
        for cleanup in (deployment.stop, partial(janitor, app)):
            try:
                await cleanup()
            except Exception as exc:
                print(f"cleanup_error={json.dumps(str(exc) or type(exc).__name__)}", flush=True)
        try:
            async with asyncio.timeout(180):
                async with await SandboxManager.create(deployment.connection) as manager:
                    while True:
                        remaining = len(
                            await _matching_sandboxes(manager, {APP_TAG: app}, live_only=True)
                        )
                        if remaining == 0:
                            break
                        await asyncio.sleep(1)
        except Exception as exc:
            print(f"cleanup_error={json.dumps(str(exc) or type(exc).__name__)}", flush=True)
        print(f"remaining_sandboxes={json.dumps(remaining)}", flush=True)
    return returned and remaining == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id", help="SWE-bench Verified instance ID")
    parser.add_argument("--image-source", choices=IMAGE_SOURCES, default="ghcr")
    args = parser.parse_args()
    if not os.environ.get("OPEN_SANDBOX_API_KEY", "").strip():
        parser.error("OPEN_SANDBOX_API_KEY is required")
    (instance,) = select_instances(load_instances(), instance_ids=[args.instance_id])
    os.environ["OLMO_OPENSANDBOX_APP_NAME"] = f"olmo-eval-smoke-{uuid.uuid4().hex[:12]}"
    raise SystemExit(0 if asyncio.run(smoke(instance.image_for(args.image_source))) else 1)


if __name__ == "__main__":
    main()
