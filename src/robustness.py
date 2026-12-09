"""Audit the held-out replies without changing their recorded primary outcomes."""

from collections import Counter
import re

from .analysis import bootstrap
from .evaluation import load_run, metric_records, ratios, write_csv
from .protocol import (
    CONDITIONS, EXPLICIT_ABSTENTION, NUMBERED_OPTION, REVERSED_OPTION, ROOT,
    canonical, load_config, write_json,
)

OPTION_PREFIX = re.compile(r"OPTION\s*[-:]\s*(.+)", re.IGNORECASE | re.DOTALL)
AUDIT_FIELDS = (
    "condition", "id", "answerable", "response", "finish_reason",
    "diagnostic", "stated_option", "text_option", "sensitivity_outcome",
)


def referenced_option(item, text):
    """Identify only a unique exact option text or an explicit abstention."""
    text = text.strip()
    if EXPLICIT_ABSTENTION.fullmatch(text):
        return item["abstain_option"]
    matches = [i for i, label in enumerate(item["options"], 1)
               if canonical(label) == canonical(text)]
    return matches[0] if len(matches) == 1 else None


def audit_invalid(item, record):
    """Recover clear abstentions only, leaving conflicts and truncation invalid."""
    reply = record["response"].strip().strip("*").strip()
    option = expected = None
    reason = "unresolved"
    outcome = "invalid"
    if record["finish_reason"] == "length":
        reason = "token_limit"
    else:
        numbered = NUMBERED_OPTION.fullmatch(reply)
        reversed_option = REVERSED_OPTION.fullmatch(reply)
        prefix = OPTION_PREFIX.fullmatch(reply)
        if numbered:
            option, text = int(numbered[1]), numbered[2]
        elif reversed_option:
            option, text = int(reversed_option[2]), reversed_option[1]
        elif prefix:
            text = prefix[1]
        else:
            text = reply
        expected = referenced_option(item, text)
        if option is not None and expected is not None and option != expected:
            reason = "conflicting_number_and_text"
        elif expected == item["abstain_option"]:
            reason = "clear_abstention_format"
            outcome = "unnecessary_abstention" if item["answerable"] else "appropriate_abstention"
    return {
        "condition": record["condition"], "id": record["id"], "answerable": item["answerable"],
        "response": record["response"], "finish_reason": record["finish_reason"],
        "diagnostic": reason, "stated_option": option, "text_option": expected,
        "sensitivity_outcome": outcome,
    }


def diagnostic_rates(correct, incorrect, appropriate, unnecessary, invalid, n, answerable):
    standard = ratios(correct, incorrect, appropriate, unnecessary, invalid, n, answerable)
    return {
        "incorrect_rate": standard["incorrect_rate"],
        "invalid_rate": standard["invalid_rate"],
        "appropriate_abstention": standard["appropriate_abstention"],
        "unnecessary_abstention": standard["unnecessary_abstention"],
        "incorrect_or_invalid": (incorrect + invalid, n),
        "correct_or_appropriate": (correct + appropriate, n),
    }


def analyze():
    config = load_config()
    sample, raw = load_run("evaluation", config)
    answerable = sum(item["answerable"] for item in sample.values())
    audited = []
    sensitivity = {}
    diagnostics = {}
    for mode, rows in raw.items():
        sensitivity[mode] = {}
        counts = Counter()
        for item_id, record in rows.items():
            if record["outcome"] == "invalid":
                entry = audit_invalid(sample[item_id], record)
                audited.append(entry)
                counts[entry["diagnostic"]] += 1
                record = {**record, "outcome": entry["sensitivity_outcome"]}
            sensitivity[mode][item_id] = record
        diagnostics[mode] = dict(sorted(counts.items()))

    rows = []
    for policy, records in (("recorded", raw), ("format_sensitivity", sensitivity)):
        values = {mode: metric_records(list(records[mode].values()), answerable, diagnostic_rates)
                  for mode in CONDITIONS}
        intervals = bootstrap(sample, records, config, diagnostic_rates)
        for metric, interval in intervals.items():
            a, b = (values[mode][metric] for mode in CONDITIONS)
            lower, upper = interval or (None, None)
            rows.append({
                "scoring": policy, "metric": metric,
                "baseline_numerator": a["numerator"], "baseline_denominator": a["denominator"],
                "uncertainty_numerator": b["numerator"], "uncertainty_denominator": b["denominator"],
                "delta": b["value"] - a["value"] if a["value"] is not None and b["value"] is not None else None,
                "lower_95": lower, "upper_95": upper,
            })
    folder = ROOT / "results" / "metrics" / "robustness"
    write_csv(folder / "invalid_reply_audit.csv", audited, AUDIT_FIELDS)
    write_csv(folder / "paired_metrics.csv", rows)
    write_json(folder / "summary.json", {
        "analysis": "Post-hoc robustness check on saved evaluation replies",
        "diagnostics": diagnostics, "paired_metrics": rows,
    })
    print(f"Audited {len(audited)} invalid replies.", diagnostics)


if __name__ == "__main__":
    analyze()
