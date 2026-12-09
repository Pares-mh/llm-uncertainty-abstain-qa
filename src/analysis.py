"""Reproduce the CSV metrics, paired comparisons, and error-analysis sample."""

import argparse
from collections import Counter, defaultdict
import hashlib
import statistics

import numpy as np

from .evaluation import METRICS, OUTCOMES, load_run, metric_records, ratios, write_csv
from .protocol import CONDITIONS, ROOT, load_config, write_json


def bootstrap_estimates(sample, records, config, measure=ratios):
    strata = defaultdict(list)
    ids = list(sample)
    for index, row in enumerate(sample.values()):
        strata[row["subject"], row["answerable"]].append(index)
    rng = np.random.default_rng(config["dataset"]["seed"])
    draws = config["bootstrap_resamples"]
    picked = np.concatenate([rng.choice(group, size=(draws, len(group)), replace=True)
                             for group in strata.values()], axis=1)
    n_answerable = sum(row["answerable"] for row in sample.values())
    estimates = {}
    for mode, replies in records.items():
        outcome = np.array([OUTCOMES.index(replies[item_id]["outcome"]) for item_id in ids])
        resampled = outcome[picked]
        counts = [(resampled == k).sum(axis=1) for k in range(len(OUTCOMES))]
        fields = measure(*counts, len(ids), n_answerable)
        estimates[mode] = {}
        for key, (num, denom) in fields.items():
            estimates[mode][key] = np.divide(
                num, denom, out=np.full(draws, np.nan), where=np.asarray(denom) > 0
            )
    return estimates


def percentile_interval(draws):
    valid = draws[np.isfinite(draws)]
    return np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None


def bootstrap(sample, records, config, measure=ratios):
    estimates = bootstrap_estimates(sample, records, config, measure)
    return {key: percentile_interval(estimates["uncertainty"][key] - estimates["baseline"][key])
            for key in estimates["baseline"]}


def error_analysis(sample, records, seed):
    """Choose one example per predeclared category by a fixed hash order."""
    examples = []
    counts = Counter()
    groups = {}
    ordered = sorted(sample, key=lambda item_id: hashlib.sha256(f"{seed}:{item_id}".encode()).digest())
    for item_id in ordered:
        a = records["baseline"][item_id]
        b = records["uncertainty"][item_id]
        before, after = a["outcome"], b["outcome"]
        success = {"correct", "appropriate_abstention"}
        categories = {
            "both_correct": before == after == "correct",
            "both_incorrect": before == after == "incorrect",
            "guess_to_appropriate_abstention": before == "incorrect" and after == "appropriate_abstention",
            "improved_to_correct": before != "correct" and after == "correct",
            "uncertainty_unnecessary_abstention": after == "unnecessary_abstention",
            "correct_lost_to_abstention": before == "correct" and after == "unnecessary_abstention",
            "both_failed": before not in success and after not in success,
        }
        counts.update({key: int(value) for key, value in categories.items()})
        for category, qualifies in categories.items():
            if qualifies and category not in groups:
                groups[category] = {
                    "category": category, "id": item_id, "subject": a["subject"],
                    "answerable": a["answerable"], "question": a["question"],
                    "reference_answer": a["reference_answer"], "options": " | ".join(a["options"]),
                    "baseline_response": a["response"], "baseline_outcome": before,
                    "uncertainty_response": b["response"], "uncertainty_outcome": after,
                }
    for category, count in counts.items():
        if category in groups:
            examples.append({"matching_items": count, **groups[category]})
    return dict(counts), examples


def write_report_table(condition_metrics, differences):
    def percent(value, signed=False):
        if value is None:
            return "--"
        return format(100 * value, "+.1f" if signed else ".1f")

    rows = []
    for row in differences:
        key = row["metric"]
        counts = [condition_metrics[mode][key] for mode in CONDITIONS]
        fields = [METRICS[key], *(percent(value["value"]) for value in counts),
                  percent(row["delta"], signed=True)]
        rows.append(" & ".join(fields) + r" \\")
    path = ROOT / "reports" / "paper" / "generated" / "metrics_rows.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")


def analyze(split):
    config = load_config()
    sample, outputs = load_run(split, config)
    answerable = sum(row["answerable"] for row in sample.values())
    root = ROOT / "results" / "metrics" / split
    condition_metrics = {mode: metric_records(list(outputs[mode].values()), answerable)
                         for mode in CONDITIONS}
    timings = {mode: statistics.median(row["inference_seconds"] for row in outputs[mode].values())
               for mode in CONDITIONS}
    counts = {mode: dict(Counter(row["outcome"] for row in outputs[mode].values()))
              for mode in CONDITIONS}
    write_csv(root / "metrics.csv", [
        {"condition": mode, "metric": key, **values}
        for mode, metrics in condition_metrics.items() for key, values in metrics.items()
    ])
    table = Counter((outputs["baseline"][item_id]["outcome"], outputs["uncertainty"][item_id]["outcome"])
                    for item_id in sample)
    write_csv(root / "paired_transitions.csv", [
        {"baseline": a, "uncertainty": b, "n": table[a, b]} for a in OUTCOMES for b in OUTCOMES
    ])
    summary = {"split": split, "n": len(sample), "n_answerable": answerable,
               "counts": counts, "metrics": condition_metrics, "median_latency_seconds": timings,
               "finish_reasons": {mode: dict(Counter(r["finish_reason"] for r in output.values()))
                                  for mode, output in outputs.items()}}
    if split == "evaluation":
        from .visualization import render
        intervals = bootstrap(sample, outputs, config)
        differences = []
        for key in METRICS:
            a, b = (condition_metrics[mode][key]["value"] for mode in CONDITIONS)
            lo, hi = intervals[key] or (None, None)
            differences.append({"metric": key, "delta": b - a if a is not None and b is not None else None,
                                "lower_95": lo, "upper_95": hi})
        write_csv(root / "paired_differences.csv", differences)
        subjects = sorted({row["subject"] for row in sample.values()})
        subject_metrics = []
        for subject in subjects:
            items = [row for row in sample.values() if row["subject"] == subject]
            for mode in CONDITIONS:
                ss = metric_records([outputs[mode][row["id"]] for row in items],
                                    sum(row["answerable"] for row in items))
                subject_metrics.extend({"subject": subject, "condition": mode, "metric": key, **values}
                                       for key, values in ss.items())
        write_csv(root / "by_subject.csv", subject_metrics)
        category_counts, cases = error_analysis(sample, outputs, config["dataset"]["seed"])
        if cases:
            write_csv(root / "error_examples.csv", cases)
        summary["error_category_counts"] = category_counts
        summary["paired_differences"] = {row["metric"]: row for row in differences}
        write_report_table(condition_metrics, differences)
        render(condition_metrics)
    write_json(root / "summary.json", summary)
    print(f"{split}: verified {2 * len(sample)} responses.", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "evaluation"), required=True)
    analyze(parser.parse_args().split)
