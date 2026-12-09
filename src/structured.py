"""Compare the original run with a grammar-constrained follow-up on the same items."""

import argparse
from collections import Counter
import json

from .analysis import bootstrap_estimates, percentile_interval
from .evaluation import METRICS, load_run, metric_records, write_csv
from .model_loader import OPTION_GRAMMAR, OPTION_RECORD
from .protocol import CONDITIONS, RAW_OUTPUTS, ROOT, load_config, write_json

STRUCTURED = RAW_OUTPUTS / "structured"
COUNTS = {
    "correct": "Correct answers",
    "incorrect": "Incorrect answers",
    "appropriate_abstention": "Appropriate abstentions",
    "unnecessary_abstention": "Unnecessary abstentions",
    "invalid": "Invalid replies",
}


def signature(folder, split):
    manifest = json.loads((folder / split / "run_manifest.json").read_text(encoding="utf-8"))
    return manifest["signature"]


def check_controls(recorded, structured):
    constrained = dict(structured)
    if constrained.pop("response_grammar", None) != OPTION_GRAMMAR or constrained != recorded:
        raise ValueError("The follow-up must match the original run except for the response grammar.")


def contrast(coefficients, metric, values, estimates):
    points = [values[key][metric]["value"] for key in coefficients]
    delta = None if any(value is None for value in points) else sum(
        value * weight for value, weight in zip(points, coefficients.values())
    )
    draws = sum(estimates[key][metric] * weight for key, weight in coefficients.items())
    low, high = percentile_interval(draws) or (None, None)
    return {"delta": delta, "lower_95": low, "upper_95": high}


def write_report_table(counts):
    path = ROOT / "reports" / "paper" / "generated" / "structured_rows.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for outcome, label in COUNTS.items():
        cells = [label, *(str(count.get(outcome, 0)) for count in counts.values())]
        rows.append(" & ".join(cells) + r" \\")
    path.write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")


def analyze(split):
    config = load_config()
    check_controls(signature(RAW_OUTPUTS, split), signature(STRUCTURED, split))
    sample, recorded = load_run(split, config)
    _, structured = load_run(split, config, STRUCTURED)
    records = {(name, mode): run[mode] for name, run in (("recorded", recorded), ("structured", structured))
               for mode in CONDITIONS}
    counts = {key: dict(Counter(row["outcome"] for row in replies.values()))
              for key, replies in records.items()}
    format_counts = {key: sum(bool(OPTION_RECORD.fullmatch(row["response"])) for row in replies.values())
                     for key, replies in records.items()}
    for mode in CONDITIONS:
        if format_counts["structured", mode] != len(sample) or counts["structured", mode].get("invalid", 0):
            raise ValueError(f"{split}/{mode}: output did not meet the structured protocol.")

    answerable = sum(item["answerable"] for item in sample.values())
    values = {key: metric_records(list(replies.values()), answerable)
              for key, replies in records.items()}
    root = ROOT / "results" / "metrics" / "structured" / split
    write_csv(root / "metrics.csv", [
        {"decoding": method, "condition": mode, "metric": metric, **result}
        for (method, mode), metrics in values.items() for metric, result in metrics.items()
    ])
    estimates = bootstrap_estimates(sample, records, config)
    comparisons = {
        "recorded_prompt_effect": {("recorded", "uncertainty"): 1, ("recorded", "baseline"): -1},
        "structured_prompt_effect": {("structured", "uncertainty"): 1, ("structured", "baseline"): -1},
        "change_in_prompt_effect": {
            ("structured", "uncertainty"): 1, ("structured", "baseline"): -1,
            ("recorded", "uncertainty"): -1, ("recorded", "baseline"): 1,
        },
    }
    differences = [
        {"contrast": label, "metric": metric, **contrast(coefficients, metric, values, estimates)}
        for label, coefficients in comparisons.items() for metric in METRICS
    ]
    write_csv(root / "paired_contrasts.csv", differences)
    transitions = []
    for mode in CONDITIONS:
        table = Counter((recorded[mode][key]["outcome"], structured[mode][key]["outcome"]) for key in sample)
        transitions.extend({"condition": mode, "recorded": before, "structured": after, "n": n}
                           for (before, after), n in sorted(table.items()))
    write_csv(root / "decoding_transitions.csv", transitions)
    write_json(root / "summary.json", {
        "split": split, "n": len(sample), "n_answerable": answerable, "response_grammar": OPTION_GRAMMAR,
        "conditions": [
            {"decoding": method, "condition": mode, "exact_format_count": format_counts[method, mode],
             "counts": count, "metrics": values[method, mode]}
            for (method, mode), count in counts.items()
        ],
        "paired_contrasts": differences,
    })
    if split == "evaluation":
        from .visualization import render_prompt_effects

        write_report_table(counts)
        render_prompt_effects(differences)
    print(f"{split}: compared {len(sample)} matched items under both decoding policies.", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "evaluation"), required=True)
    analyze(parser.parse_args().split)
