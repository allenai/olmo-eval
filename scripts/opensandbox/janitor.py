#!/usr/bin/env python3
"""Delete live OpenSandbox pods tagged for one olmo-eval app."""

import argparse
import asyncio
import os

from olmo_eval.harness.sandbox.opensandbox_deployment import janitor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default=os.environ.get("OLMO_OPENSANDBOX_APP_NAME"))
    args = parser.parse_args()
    if not args.app:
        parser.error("Pass --app or set OLMO_OPENSANDBOX_APP_NAME")
    print(f"Cleaned up {asyncio.run(janitor(args.app))} sandbox(es) for {args.app}")


if __name__ == "__main__":
    main()
