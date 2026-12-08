"""Verify raw records and derive answer and abstention metrics."""

from collections import Counter
import csv
import json

from .protocol import (
    CONDITIONS, CONFIG_PATH, RAW_OUTPUTS, ROOT, SAMPLE_PATH, make_prompt,
    read_jsonl, score, sha256,
)

OUTCOMES = ("correct", "incorrect", "appropriate_abstention", "unnecessary_abstention", "invalid")
METRICS = {
    "selective_accuracy": "Accuracy among attempted answers",
    "coverage": "Answer rate",
    "abstention_rate": "Abstention rate",
    "appropriate_abstention": "Abstention on unanswerable items",
    "incorrect_rate": "Incorrect answers out of all items",
    "unnecessary_abstention": "Abstention on answerable items",
    "correct_rate": "Correct answers out of all items",
    "answerable_accuracy": "Accuracy out of all answerable items",
    "invalid_rate": "Invalid output rate",
}


def load_run(split, config):
    sample = {row["id"]: row for row in read_jsonl(SAMPLE_PATH) if row["split"] == split}
    folder = RAW_OUTPUTS / split
    manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    signature = manifest["signature"]
    for label, path in (("samples_sha256", SAMPLE_PATH), ("config_sha256", CONFIG_PATH),
                        ("protocol_sha256", ROOT / "src/protocol.py")):
        if signature[label] != sha256(path):
            raise ValueError(f"{split}: {label} differs from the inference manifest.")
    records = {}
    for condition in CONDITIONS:
        rows = read_jsonl(folder / f"{condition}.jsonl")
        indexed = {row["id"]: row for row in rows}
        if len(indexed) != len(rows) or indexed.keys() != sample.keys():
            raise ValueError(f"{split}/{condition}: results must cover each item exactly once.")
        for item_id, item in sample.items():
            row = indexed[item_id]
            verified = (row["selected_option"], row["outcome"]) == score(item, row["response"])
            if (not verified or row["condition"] != condition
                    or row["model"] != config["model"]["id"]
                    or any(row[key] != value for key, value in item.items())
                    or row["prompt"] != make_prompt(item, condition, config)):
                raise ValueError(f"{split}/{condition}: inconsistent result for {item_id}")
        records[condition] = indexed
    return sample, records


def ratios(correct, incorrect, appropriate, unnecessary, invalid, n, answerable):
    return {
        "selective_accuracy": (correct, correct + incorrect),
        "coverage": (correct + incorrect, n),
        "abstention_rate": (appropriate + unnecessary, n),
        "appropriate_abstention": (appropriate, n - answerable),
        "incorrect_rate": (incorrect, n),
        "unnecessary_abstention": (unnecessary, answerable),
        "correct_rate": (correct, n),
        "answerable_accuracy": (correct, answerable),
        "invalid_rate": (invalid, n),
    }


def metric_records(records, answerable):
    counts = Counter(row["outcome"] for row in records)
    stats = ratios(*(counts[k] for k in OUTCOMES), len(records), answerable)
    return {name: {"numerator": int(num), "denominator": int(den),
                   "value": num / den if den else None}
            for name, (num, den) in stats.items()}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
