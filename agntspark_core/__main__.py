"""Entry point for the ``agntspark`` CLI command."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="agntspark",
        description="AgntSpark Core — Agent runtime engine CLI",
    )
    sub = parser.add_subparsers(dest="command")

    # version
    sub.add_parser("version", help="Print the version and exit.")

    # metrics
    metrics_cmd = sub.add_parser("metrics", help="Export Prometheus metrics.")
    metrics_cmd.add_argument(
        "--port",
        type=int,
        default=9090,
        help="Port for the metrics HTTP endpoint.",
    )

    # health
    health_cmd = sub.add_parser("health", help="Run a health check.")
    health_cmd.add_argument("--agent-id", type=str, help="Agent ID to check.")

    args = parser.parse_args()

    if args.command == "version":
        from . import __version__

        print(f"agntspark-core v{__version__}")
        return 0

    if args.command == "metrics":
        from .metrics import export

        print(export().decode())
        return 0

    if args.command == "health":
        print("Health check requires a running runtime. Start the server first.")
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
