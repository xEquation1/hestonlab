"""Small visual defaults shared across the reproducible experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
INK = "#152f4e"
BLUE = "#15689a"
ORANGE = "#ce5638"
TEAL = "#008571"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cad6e2",
            "axes.grid": True,
            "grid.color": "#e7edf3",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "xtick.color": "#496079",
            "ytick.color": "#496079",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig: Figure, name: str) -> None:
    fig.savefig(REPORTS / (name + ".png"), dpi=165, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
