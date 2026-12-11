import argparse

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
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
