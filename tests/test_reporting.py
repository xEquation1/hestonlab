import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_uses_frozen_results_and_existing_links():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "readme.py"), "--check"], check=True)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)", text):
        if "://" not in link:
            assert (ROOT / link.split("#")[0]).exists(), link
