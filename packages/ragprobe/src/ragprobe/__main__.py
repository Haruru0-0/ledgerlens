"""Command line: `python -m ragprobe compare BASE.json NEW.json`.

Prints how each run metric changed, then every question whose score went down.
Exit code 0: nothing got worse; 1: some question got worse; 2: a file could not be read
or the runs used different questions.
"""

import argparse
import sys
from pathlib import Path

from ragprobe.runs import compare, load_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ragprobe")
    commands = parser.add_subparsers(dest="command", required=True)
    compare_cmd = commands.add_parser("compare", help="compare a new run with a base run")
    compare_cmd.add_argument("base", type=Path, help="the saved base run (JSON)")
    compare_cmd.add_argument("new", type=Path, help="the saved new run (JSON)")
    args = parser.parse_args(argv)

    try:
        result = compare(load_run(args.base), load_run(args.new))
    except (OSError, ValueError) as error:
        message = " ".join(str(error).split())
        print(f"error: {message}", file=sys.stderr)
        return 2

    print("Metric changes (new - base):")
    for metric, delta in result.deltas.items():
        print(f"  {metric}: {delta:+.3f}")
    if not result.worse:
        print("No question got worse.")
        return 0
    worse_ids = {change.id for change in result.worse}
    print(f"Questions that got worse ({len(worse_ids)}):")
    for change in result.worse:
        print(f"  {change.id} {change.metric}: {change.before:.3f} -> {change.after:.3f}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
