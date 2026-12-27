"""Regenerate tokenized public inputs and run the practice benchmark."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, choices=[1, 3], default=3)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    inputs = root / "public-inputs.json"

    # Use separate Python processes in the same environment.
    subprocess.run(
        [sys.executable, str(root / "benchmark" / "prepare_inputs.py"),
         "--out", str(inputs)],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "benchmark.run_practice",
         "--trials", str(args.trials), "--inputs", str(inputs)],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
