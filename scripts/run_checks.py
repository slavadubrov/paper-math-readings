# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3"]
# ///
"""Run the NumPy check of each reading and compare its output with the printed output.

uv run scripts/run_checks.py            all readings
uv run scripts/run_checks.py dpo rope   only these
"""

import re
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from textwrap import dedent

READINGS = Path(__file__).resolve().parent.parent / "readings"
BLOCK = re.compile(r"^( *)```(\w+)\n(.*?)^\1```$", re.S | re.M)
IMPORT = re.compile(r"^import ", re.M)


def checks(text: str) -> list[tuple[str, str]]:
    """The checks of one reading: code and printed output.

    A Python block that imports something is a check, and the next block has its output.
    A Python block without imports quotes code from the paper.
    """
    blocks = [(m[2], dedent(m[3])) for m in BLOCK.finditer(text)]
    found = []
    for (language, code), (following, output) in pairwise([*blocks, ("", "")]):
        if language == "python" and IMPORT.search(code):
            if following != "text":
                raise ValueError("a check without its output")
            found.append((code, output))
    if not found:
        raise ValueError("a reading without a check")
    return found


def run(code: str) -> str:
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60
    )
    return done.stdout if done.returncode == 0 else done.stderr


def main() -> int:
    names = sys.argv[1:] or sorted(path.stem for path in READINGS.glob("*.md"))
    failed = 0
    for name in names:
        for code, printed in checks((READINGS / f"{name}.md").read_text(encoding="utf-8")):
            output = run(code)
            ok = output.strip() == printed.strip()
            print(f"{'same output' if ok else 'DIFFERENT  '}  {name}")
            if not ok:
                failed += 1
                print(f"--- printed in the reading\n{printed}--- now\n{output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
