"""CLI entrypoint for `python -m carpnn.service`."""

from __future__ import annotations

import argparse

from .. import config
from .server import serve_forever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m carpnn.service", description="Run the standalone CARPNN HTTP service")
    parser.add_argument("--config", default=None, help="Path to deployment JSON config (default: config/local.json)")
    parser.add_argument("--host", default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    args = parser.parse_args(argv)

    dep = config.DeploymentConfig.load(args.config)
    serve_forever(dep, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
