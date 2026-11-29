"""Böngészős felület indítása: python -m tozsde.dashboard [--open] [--port 8765]

Tájékoztató eszköz, nem vételi / eladási jelzés.
"""
from __future__ import annotations

import argparse
import logging

from .server import serve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tőzsde felület a böngészőben (helyi gépen).")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="megnyitja a böngészőben")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    serve(args.port, args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
