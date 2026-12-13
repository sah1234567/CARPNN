"""Allow running CARPNN CLI via `python -m carpnn`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
