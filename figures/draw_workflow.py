"""Draw the full study workflow without participant inputs."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = {
        "acquire": (.18, .87, "HBN Rest and MovieTP\nSelect paired fMRIPrep data"),
        "preprocess": (.5, .87, "Motion QC and preprocessing\nCensor frames and regress nuisance"),
        "maps": (.82, .87, "Generate paired 3D PSC-SD maps\nDerive multiscale representations"),
        "agreement": (.18, .53, "Agreement and spatial fidelity\n60 methodological · 389 confirmation"),
        "condition": (.5, .53, "Rest–Movie condition discrimination\n449 development · 121 locked benchmark"),
        "clinical": (.82, .53, "Exploratory externalizing prediction\n449 initial · 425 matched emotion-aware"),
        "synthesis": (.5, .18, "Integrated evidence\nAgreement, information retention and predictive utility"),
    }
    edges = (
        ("acquire", "preprocess"), ("preprocess", "maps"),
        ("maps", "agreement"), ("maps", "condition"), ("maps", "clinical"),
        ("agreement", "synthesis"), ("condition", "synthesis"), ("clinical", "synthesis"),
    )
    artists = {}
    for key, (x, y, label) in boxes.items():
        face = "#e9f5f5" if key in ("agreement", "condition", "clinical") else "#edf2fa"
        artists[key] = ax.text(x, y, label, ha="center", va="center", fontsize=11, linespacing=1.5,
                               color="#142c40", zorder=3,
                               bbox={"boxstyle": "round,pad=.62", "facecolor": face, "edgecolor": "#8fa6b8"})
    fig.canvas.draw()
    for start, end in edges:
        ax.annotate("", boxes[end][:2], boxes[start][:2],
                    arrowprops={"arrowstyle": "-|>", "lw": 1.25, "color": "#567587",
                                "patchA": artists[start].get_bbox_patch(),
                                "patchB": artists[end].get_bbox_patch(), "shrinkA": 4, "shrinkB": 4},
                    zorder=2)
    fig.subplots_adjust(left=.01, right=.99, bottom=.03, top=.98)
    fig.savefig(Path(__file__).with_name("research_workflow.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
