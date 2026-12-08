"""Produce publication-ready figures from the verified metrics."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .protocol import CONDITIONS, ROOT

LABELS = {"baseline": "Baseline", "uncertainty": "Uncertainty-aware"}


def make_figure(summary, section, metric_labels):
    colors = ("#295677", "#a84f31")
    f, ax = plt.subplots(figsize=(7.1, 3.15))
    keys, labels = zip(*metric_labels)
    x = np.arange(len(keys))
    for offset, condition, color in zip((-0.18, 0.18), CONDITIONS, colors):
        display = [summary[condition][key]["value"] for key in keys]
        bars = ax.bar(x + offset, [v if v is not None else 0 for v in display],
                      width=0.34, label=LABELS[condition], color=color)
        ax.bar_label(bars, labels=[f"{v:.1%}" if v is not None else "N/A" for v in display],
                     padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Percentage")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(section.replace("_", " ").capitalize(), loc="left", fontsize=13, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    f.tight_layout()
    folder = ROOT / "results" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    f.savefig(folder / f"{section}.pdf", metadata={"CreationDate": None})
    f.savefig(folder / f"{section}.png", dpi=180)
    plt.close(f)


def render(summary):
    make_figure(summary, "accuracy_and_answering", [
        ("selective_accuracy", "Accuracy among\nanswers"),
        ("coverage", "Answer rate"),
        ("abstention_rate", "Abstention rate"),
        ("incorrect_rate", "Incorrect answer\nrate"),
    ])
    make_figure(summary, "abstention_by_answerability", [
        ("appropriate_abstention", "Appropriate abstention\nUnanswerable items"),
        ("unnecessary_abstention", "Unnecessary abstention\nAnswerable items"),
    ])
