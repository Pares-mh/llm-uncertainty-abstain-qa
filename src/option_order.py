"""Analyze paired accuracy and abstention across all five cyclic option orders."""

import argparse
from collections import Counter

import numpy as np

from .analysis import bootstrap_estimates, percentile_interval
from .evaluation import load_run, metric_records, write_csv
from .model_loader import OPTION_RECORD
from .option_layout import ROTATIONS, option_order_output, original_option
from .protocol import CONDITIONS, ROOT, load_config, write_json
from .structured import STRUCTURED, signature

ORDER_METRICS = {
    "correct_rate": "Correct answers",
    "incorrect_rate": "Incorrect answers",
    "appropriate_abstention": "Appropriate abstention",
    "unnecessary_abstention": "Unnecessary abstention",
}


def load_orders(split, config):
    reference = signature(STRUCTURED, split)
    original, _ = load_run(split, config, STRUCTURED)
    records = {}
    for offset in ROTATIONS:
        folder = option_order_output(offset)
        control = signature(folder, split)
        control.pop("option_rotation")
        control.pop("option_layout_sha256")
        if control != reference:
            raise ValueError(f"{split}/{offset}: settings differ from the structured experiment.")
        _, run = load_run(split, config, folder, option_rotation=offset)
        for mode, replies in run.items():
            if any(not OPTION_RECORD.fullmatch(row["response"]) or row["outcome"] == "invalid"
                   for row in replies.values()):
                raise ValueError(f"{split}/{offset}/{mode}: invalid structured reply.")
            records[offset, mode] = replies
    return original, records


def stability_rows(sample, records):
    for mode in CONDITIONS:
        for item_id, item in sample.items():
            trials = [records[offset, mode][item_id] for offset in ROTATIONS]
            choices = [original_option(row["selected_option"], offset)
                       for offset, row in zip(ROTATIONS, trials)]
            outcomes = [row["outcome"] for row in trials]
            yield {
                "condition": mode, "id": item_id, "subject": item["subject"],
                "answerable": item["answerable"], "question": item["question"],
                "original_options": " | ".join(item["options"]),
                "original_gold_option": item["gold_option"],
                "original_abstain_option": item["abstain_option"],
                **{f"original_choice_rotation_{offset}": choice
                   for offset, choice in zip(ROTATIONS, choices)},
                "same_choice_in_all_orders": len(set(choices)) == 1,
                "correct_orders": outcomes.count("correct"),
                "abstention_orders": choices.count(item["abstain_option"]),
            }


def paired_effects(sample, records, config, pooled):
    estimates = bootstrap_estimates(sample, records, config)
    effects = []
    for key in ORDER_METRICS:
        draws = {mode: np.mean([estimates[offset, mode][key] for offset in ROTATIONS], axis=0)
                 for mode in CONDITIONS}
        low, high = percentile_interval(draws["uncertainty"] - draws["baseline"])
        effects.append({"metric": key,
                        "delta": pooled["uncertainty"][key]["value"] - pooled["baseline"][key]["value"],
                        "lower_95": low, "upper_95": high})
    return effects


def write_report_table(pooled, effects, stability):
    path = ROOT / "reports" / "paper" / "generated" / "option_order_rows.tex"
    rows = []
    for effect in effects:
        key = effect["metric"]
        a, b = (pooled[mode][key] for mode in CONDITIONS)
        lo, hi = (100 * effect[name] for name in ("lower_95", "upper_95"))
        cells = [ORDER_METRICS[key], f"{a['numerator']}/{a['denominator']}",
                 f"{b['numerator']}/{b['denominator']}",
                 f"${100 * effect['delta']:+.1f}$ ($[{lo:.1f}, {hi:.1f}]$)"]
        rows.append(" & ".join(cells) + r" \\")
    for key, label in (
        ("same_choice_in_all_orders", "Same choice in all orders"),
        ("always_correct_answerable", "Always correct when answerable"),
        ("always_abstained_unanswerable", "Always abstained when unanswerable"),
    ):
        counts = [f"{stability[mode][key]['numerator']}/{stability[mode][key]['denominator']}"
                  for mode in CONDITIONS]
        rows.append(" & ".join([label, *counts, "--"]) + r" \\")
    path.write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")


def analyze(split):
    config = load_config()
    sample, records = load_orders(split, config)
    n = len(sample)
    answerable = sum(row["answerable"] for row in sample.values())
    orders = len(ROTATIONS)
    root = ROOT / "results" / "metrics" / "option_order" / split
    pooled = {mode: metric_records(
        [row for offset in ROTATIONS for row in records[offset, mode].values()], orders * answerable,
    ) for mode in CONDITIONS}
    by_position = []
    by_rotation = []
    for mode in CONDITIONS:
        grouped = {position: [] for position in range(1, orders + 1)}
        for offset in ROTATIONS:
            replies = list(records[offset, mode].values())
            by_rotation.extend(
                {"condition": mode, "rotation": offset, "metric": key, **counts}
                for key, counts in metric_records(replies, answerable).items()
            )
            for reply in replies:
                grouped[reply["abstain_option"]].append(reply)
        for position, replies in grouped.items():
            if len(replies) != n or len({row["id"] for row in replies}) != n:
                raise ValueError("Each item must occur once at every abstention position.")
            by_position.extend({"condition": mode, "abstention_position": position, "metric": key, **counts}
                               for key, counts in metric_records(replies, answerable).items())

    item_checks = list(stability_rows(sample, records))
    stability = {}
    for mode in CONDITIONS:
        checked = [row for row in item_checks if row["condition"] == mode]
        stability[mode] = {
            "same_choice_in_all_orders": {
                "numerator": sum(row["same_choice_in_all_orders"] for row in checked),
                "denominator": n,
            },
            "always_correct_answerable": {
                "numerator": sum(row["correct_orders"] == orders for row in checked),
                "denominator": answerable,
            },
            "always_abstained_unanswerable": {
                "numerator": sum(not row["answerable"] and row["abstention_orders"] == orders
                                 for row in checked),
                "denominator": n - answerable,
            },
            "unanswerable_by_abstention_count": dict(sorted(Counter(
                row["abstention_orders"] for row in checked if not row["answerable"]
            ).items())),
        }
    effects = paired_effects(sample, records, config, pooled)
    write_csv(root / "pooled_metrics.csv", [
        {"condition": mode, "metric": key, **counts}
        for mode, metrics in pooled.items() for key, counts in metrics.items()
    ])
    write_csv(root / "by_rotation.csv", by_rotation)
    write_csv(root / "by_abstention_position.csv", by_position)
    write_csv(root / "per_item_stability.csv", item_checks)
    write_csv(root / "paired_effects.csv", effects)
    write_json(root / "summary.json", {
        "split": split, "unique_items": n, "answerable_items": answerable,
        "valid_replies": n * len(CONDITIONS) * orders, "rotations": ROTATIONS,
        "pooled": pooled, "stability": stability, "paired_effects": effects,
    })
    if split == "evaluation":
        from .visualization import render_option_order

        write_report_table(pooled, effects, stability)
        render_option_order(by_position)
    print(f"{split}: verified {n * len(CONDITIONS) * orders} replies on {n} items across {orders} orders.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "evaluation"), required=True)
    analyze(parser.parse_args().split)
