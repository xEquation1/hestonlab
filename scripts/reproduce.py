"""Regenerate the repository's experimental results, figures and README offline."""

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    root = Path(__file__).resolve().parents[1]
    for script in ("benchmarks", "convergence", "calibrate", "hedge", "readme"):
        print(f"Running {script}", flush=True)
        subprocess.run(
            [sys.executable, str(root / "scripts" / (script + ".py"))],
            cwd=root,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
