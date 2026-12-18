"""Entrypoint run inside a nested, network-isolated Podman workspace.

The outer process supplies only workspace operations on stdin. Child processes
receive their own stdin and captured output, never the control channel.
"""

import json
import os
import subprocess
import sys


def main() -> None:
    if os.getpid() != 1 or os.path.exists("/proc/1") or os.path.exists("/proc/self"):
        raise RuntimeError("Expected a private PID namespace and empty /proc")
    print("ready", flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        uid = request["uid"]
        env = os.environ.copy()
        if uid:
            env["HOME"] = "/tmp" if uid == 65534 else "/nonexistent"
        result = subprocess.run(
            request["command"],
            user=uid,
            group=65534 if uid else 0,
            extra_groups=[],
            input=request["input"],
            capture_output=True,
            text=True,
            errors="replace",
            env=env,
            timeout=request["timeout"],
        )
        print(json.dumps([result.returncode, result.stdout, result.stderr[-1000:]]), flush=True)


if __name__ == "__main__":
    main()
