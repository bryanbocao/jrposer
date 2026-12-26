"""Evaluate a locally trained JRPoser model on held-out prepared subjects."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jrposer.cli import main as evaluate


def main():
    return evaluate(["evaluate"] + sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
