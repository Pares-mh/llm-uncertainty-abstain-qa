"""Produce publication-ready figures from the verified metrics."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .protocol import CONDITIONS, ROOT

LABELS = {"baseline": "Baseline", "uncertainty": "Uncertainty-aware"}


def save_plot(figure, name):
    folder = ROOT / "results" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(folder / f"{name}.png", dpi=180)
    plt.close(figure)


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
    save_plot(f, section)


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


def render_prompt_effects(differences):
    figure, axis = plt.subplots(figsize=(7.2, 3.45))
    metrics = {
        "appropriate_abstention": "Appropriate abstention",
        "unnecessary_abstention": "Unnecessary abstention",
        "correct_rate": "Correct answers",
        "incorrect_rate": "Incorrect answers",
        "invalid_rate": "Invalid replies",
    }
    lookup = {(row["contrast"], row["metric"]): row for row in differences}
    y = np.arange(len(metrics))
    for key, label, color, offset in (
        ("recorded_prompt_effect", "Unconstrained", "#295677", -0.15),
        ("structured_prompt_effect", "Structured", "#a84f31", 0.15),
    ):
        rows = [lookup[key, metric] for metric in metrics]
        axis.hlines(y + offset, [100 * r["lower_95"] for r in rows],
                    [100 * r["upper_95"] for r in rows], color=color, linewidth=1.6)
        axis.scatter([100 * r["delta"] for r in rows], y + offset, color=color, s=29, label=label)
    axis.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
    axis.set_yticks(y, list(metrics.values()))
    axis.invert_yaxis()
    axis.set_xlabel("Uncertainty-aware minus baseline (percentage points)")
    axis.set_title("Prompt effects with and without structured decoding", loc="left", weight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.18)
    axis.set_axisbelow(True)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    save_plot(figure, "structured_prompt_effects")


def render_option_order(by_position):
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True)
    figure.suptitle("Abstention by option position", weight="bold", fontsize=13)
    for axis, metric, title in zip(
        axes, ("appropriate_abstention", "unnecessary_abstention"),
        ("Unanswerable questions", "Answerable questions"),
    ):
        for mode, color, marker in zip(CONDITIONS, ("#295677", "#a84f31"), ("o", "s")):
            rows = [row for row in by_position if row["condition"] == mode and row["metric"] == metric]
            axis.plot([row["abstention_position"] for row in rows],
                      [row["value"] for row in rows], color=color, marker=marker, label=LABELS[mode])
        axis.set_title(title, loc="left", weight="bold", fontsize=11)
        axis.set_xticks(range(1, 6))
        axis.set_xlabel("Abstention option position")
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Abstention rate")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.1, 1, 0.9))
    save_plot(figure, "abstention_by_option_position")
