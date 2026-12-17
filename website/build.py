"""Build the public site, or opt into a private review paper explicitly."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    parser.add_argument("--private-whitepaper", type=Path)
    args = parser.parse_args()
    environment = os.environ.copy()
    environment.pop("GSP_PRIVATE_WHITEPAPER", None)
    if args.private_whitepaper:
        environment["GSP_PRIVATE_WHITEPAPER"] = str(args.private_whitepaper.resolve(strict=True))
    output = args.output.resolve()
    subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(output)],
        cwd=ROOT,
        env=environment,
        check=True,
    )
    subprocess.run([sys.executable, str(ROOT / "website/audit.py"), str(output)], check=True)


if __name__ == "__main__":
    main()
