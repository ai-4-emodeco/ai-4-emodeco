"""Shared style and colours for the report figures (IEEE two-column paper).

Figures are drawn at their final printed size, so fonts are not shrunk by LaTeX:
- one column: width COLUMN (3.5 in), \\includegraphics[width=\\columnwidth]
- full page width: width PAGE (7.16 in), figure* with \\includegraphics[width=\\textwidth]

Colours (one meaning each, the same in every figure; checked for colour-blind separation):
- SIGNAL: EEG, ECG, skin conductance, breathing
- GROUP: guilt reported vs not
- INPUT: what a model was given (physiology, video, both)
- grey: chance, controls and reference values
"""

from pathlib import Path

import matplotlib.pyplot as plt

COLUMN, PAGE = 3.5, 7.16          # inches

INK, MUTED, LIGHT = "#191919", "#666666", "#c8c8c8"
GRID, AXIS = "#e6e6e6", "#9c9c9c"
SIGNAL = {"eeg": "#257de0", "ecg": "#f47230", "gsr": "#00b894", "resp": "#f2a600"}
SIGNAL_NAME = {"eeg": "EEG", "ecg": "ECG", "gsr": "skin conductance", "resp": "breathing"}
GROUP = {"reported": "#6a4ce2", "not reported": "#9c9c9c"}
INPUT = {"physiology": "#008a17", "video only": "#ec4647", "video + physiology": "#1757ac", "time only": "#9c9c9c"}
CHANCE = LIGHT                    # histogram of shuffled-label scores
OBSERVED = INK                    # the real score

STYLE = {
    "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "lines.markersize": 4,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
}

FIGURES = Path(__file__).resolve().parent.parent / "figures"


def use():
    """Apply the report style to every figure drawn afterwards."""
    plt.rcParams.update(STYLE)


def save(fig, name):
    """Save a report figure as figures/<name>.png (300 dpi) and return its path."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    return path
