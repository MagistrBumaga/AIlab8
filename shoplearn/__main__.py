import argparse

from .reporting import compare, evaluate
from .training import train


def main():
    parser = argparse.ArgumentParser(prog="python -m shoplearn")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    for name in ("fee", "days", "seed"):
        training.add_argument(f"--{name}", type=int, required=True)
    training.add_argument("--out", required=True)
    training.add_argument("--resume")
    for name in ("alpha", "half-life", "epsilon"):
        training.add_argument(f"--{name}", type=float)
    training.set_defaults(handler=train)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("file")
    evaluation.set_defaults(handler=evaluate)
    comparison = commands.add_parser("compare")
    for name in ("fee", "days", "n-seeds"):
        comparison.add_argument(f"--{name}", type=int, required=True)
    comparison.set_defaults(handler=compare)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
