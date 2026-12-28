"""Run the whiteboard demos exactly as a reader would copy them."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
THEORY = ROOT / "docs" / "theory.md"
CONTENT = THEORY.read_text(encoding="utf-8")
EXAMPLES = re.findall(r"```python\n(.*?)```", CONTENT, flags=re.DOTALL)


@pytest.mark.parametrize("source", EXAMPLES, ids=["cos", "antithetic", "mesh", "market"])
def test_guide_example(source):
    subprocess.run([sys.executable, "-c", source], cwd=ROOT, check=True)


def test_guide_navigation():
    for link in re.findall(r"\]\(([^)]+)\)", CONTENT):
        if link.startswith("#"):
            assert f'id="{link[1:]}"' in CONTENT
        elif "://" not in link:
            assert (THEORY.parent / link).exists(), link
