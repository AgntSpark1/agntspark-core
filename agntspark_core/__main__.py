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
    metrics_cmd = sub.add_parser(
        "metrics", help="Print Prometheus metrics for this process to stdout."
    )
    metrics_cmd.add_argument(
        "--port",
        type=int,
        default=9090,
        help="Accepted for compatibility; ignored. Metrics are printed to stdout.",
    )

    # health
    health_cmd = sub.add_parser(
        "health",
        help="Placeholder: always exits 1. Use GET /health on a running serve process.",
    )
    health_cmd.add_argument("--agent-id", type=str, help="Unused. Agent ID to check.")

    # serve
    serve_cmd = sub.add_parser(
        "serve", help="Serve this agent over HTTP (runtime contract v1: /, /health, /invoke)."
    )
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind address.")
    serve_cmd.add_argument(
        "--port", type=int, default=None, help="Port (default: $PORT, else 8080)."
    )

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

    if args.command == "serve":
        from .server import serve

        serve(host=args.host, port=args.port)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
