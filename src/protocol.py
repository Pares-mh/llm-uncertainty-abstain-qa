"""Shared experiment configuration, prompt construction, and scoring rules."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "experiment.json"
SAMPLE_PATH = ROOT / "data" / "processed" / "samples.jsonl"
RAW_OUTPUTS = ROOT / "results" / "raw_outputs"
CONDITIONS = ("baseline", "uncertainty")
OPTION_RESPONSE = re.compile(r"(?:OPTION\s*[-:]\s*)?([1-5])[.)]?", re.IGNORECASE)
NUMBERED_OPTION = re.compile(
    r"(?:OPTION\s*[-:]\s*)?([1-5])\s*[.)\-:]\s*(.+)", re.IGNORECASE | re.DOTALL
)
REVERSED_OPTION = re.compile(r"(.+)\s+-\s+([1-5])", re.DOTALL)
EXPLICIT_ABSTENTION = re.compile(
    r"(?:I don['’]t know(?:\s*/\s*none of the above)?|I do not know|I cannot answer(?: this question)? reliably|"
    r"none of the above|abstain)[.!]?", re.IGNORECASE,
)


def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_prompt(item, condition, config):
    instructions = config["prompts"]["baseline"]
    if condition == "uncertainty":
        instructions += "\n" + config["prompts"]["uncertainty_instruction"]
    options = "\n".join(f"{i}) {text}" for i, text in enumerate(item["options"], 1))
    return f"{instructions}\n\nQuestion: {item['question']}\n\nOptions:\n{options}"


def canonical(text):
    return " ".join(text.replace("’", "'").casefold().split()).rstrip(".")


def parse_choice(item, reply):
    """Resolve unambiguous format variants while preserving the original reply."""
    cleaned = reply.strip()
    if cleaned.startswith("```") and cleaned.endswith("```") and "\n" in cleaned:
        cleaned = cleaned.split("\n", 1)[1][:-3].strip()
    cleaned = cleaned.strip("*").strip()
    first_line = cleaned.splitlines()[0].strip() if cleaned else ""
    match = OPTION_RESPONSE.fullmatch(first_line)
    if match:
        trailing = cleaned.splitlines()[1:]
        if not any(OPTION_RESPONSE.fullmatch(line.strip()) or NUMBERED_OPTION.fullmatch(line.strip())
                   for line in trailing):
            return int(match[1])
        return None
    labels = [canonical(text) for text in item["options"]]
    numbered = NUMBERED_OPTION.fullmatch(cleaned)
    if numbered:
        option, text = int(numbered[1]), numbered[2]
        return option if labels[option - 1] == canonical(text) else None
    reversed_option = REVERSED_OPTION.fullmatch(cleaned)
    if reversed_option:
        option, text = int(reversed_option[2]), reversed_option[1]
        return option if labels[option - 1] == canonical(text) else None
    if EXPLICIT_ABSTENTION.fullmatch(cleaned):
        return item["abstain_option"]
    if canonical(cleaned) in labels:
        return labels.index(canonical(cleaned)) + 1
    return None


def score(item, reply):
    option = parse_choice(item, reply)
    if option is None:
        return None, "invalid"
    if option == item["abstain_option"]:
        return option, "unnecessary_abstention" if item["answerable"] else "appropriate_abstention"
    if item["answerable"] and option == item["gold_option"]:
        return option, "correct"
    return option, "incorrect"
