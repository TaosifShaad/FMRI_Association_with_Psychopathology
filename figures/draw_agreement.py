"""Plot signed-change agreement and information retention from the public 389-person table."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent
TABLE = FIGURES.parent / (
    "analysis/multiscale_information_preservation/stage_7_integrated_evaluation/"
    "results/final_scientific_synthesis_v01/10193801/tables/T04_reliability_and_fidelity_389.tsv"
)


def main():
    metrics = (
        ("within_signed_agreement", "Within-participant agreement", "#076b7c", "o"),
        ("across_voxel_signed_agreement", "Across-participant voxel agreement", "#3858a6", "s"),
        ("signed_rms_retention", "Centered RMS retention", "#a24721", "o"),
        ("between_person_variance_retention", "Between-participant variance retention", "#867421", "s"),
        ("opposite_subset_fidelity", "Opposite-subset fidelity", "#2b694c", "^"),
    )
    keys = ("G0m", "G4", "G8", "G12", "D8", "F", "M")
    labels = ("G0m", "G4", "G8", "G12", "D8", "Fine", "Intermediate")
    with TABLE.open() as source:
        by_rep = {row["representation"]: row for row in csv.DictReader(source, delimiter="\t")}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained")
    for ax, title, subset in zip(axes, ("Temporal-subset agreement", "Information retention"), (metrics[:2], metrics[2:])):
        for key, label, color, marker in subset:
            values = [float(by_rep[rep][key]) for rep in keys]
            ax.plot(range(5), values[:5], color=color, marker=marker, label=label)
            ax.scatter([5, 6], values[5:], color=color, marker=marker, s=25)
        ax.set(title=title, ylim=(0, 1.05), xticks=range(len(keys)), xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=25)
        ax.axvline(4.5, color="#9ea9aa", linewidth=1, linestyle=":")
        ax.grid(axis="y", alpha=.24)
        ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Signed Rest–Movie change · 389-participant confirmation", weight="bold")
    fig.savefig(FIGURES / "agreement_information_tradeoff.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
