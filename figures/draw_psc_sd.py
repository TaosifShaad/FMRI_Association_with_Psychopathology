"""Draw the PSC-SD workflow without study data."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    steps = (
        ("1  Paired fMRIPrep BOLD", "Rest and MovieTP, processed separately"),
        ("2  Retained frames and voxel baseline", "Apply the motion and nonsteady-state masks within frames [3, 250)."),
        ("3  Retained percent-signal-change series", "Center and scale each voxel using its retained-frame BOLD mean."),
        ("4  Retained nuisance-regressed PSC series", "Project out motion, aCompCor, intercept and linear trend."),
        ("5  Rank-adjusted residual standard deviation", "Divide residual sum of squares by retained frames minus design rank, then take the square root."),
        ("6  Paired 3D PSC-SD maps", "Apply the common spatial mask to the Rest and MovieTP maps."),
    )
    fig, ax = plt.subplots(figsize=(10.4, 5.5))
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for i, (heading, detail) in enumerate(steps):
        y = .925 - .17 * i
        ax.text(.13, y, heading, fontsize=13, va="center", color="#122333", weight="bold")
        ax.text(.13, y - .045, detail, fontsize=10.5, va="center", color="#324a5f")
        ax.scatter(.07, y - .025, s=270, color="#007b82", zorder=3)
        if i < len(steps) - 1:
            ax.annotate("", (.07, y - .194), (.07, y - .025),
                        arrowprops={"arrowstyle": "->", "color": "#7998a3", "lw": 1.5}, zorder=2)
    fig.subplots_adjust(left=.02, right=.98, bottom=.015, top=.985)
    fig.savefig(Path(__file__).with_name("psc_sd_generation.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
