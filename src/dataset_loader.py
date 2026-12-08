"""Verify official Abstain-QA JSON and prepare a fixed stratified evaluation."""

import hashlib
import json
import re
from collections import Counter

from .protocol import ROOT, SAMPLE_PATH, load_config, sha256, write_json

RAW = ROOT / "data" / "raw"
QUESTION = re.compile(r"(?:^|\n)[ \t]*Question:[ \t]*(.*?)\s*\n[ \t]*Options:[ \t]*(.*)", re.S | re.I)
OPTION = re.compile(r"(?m)^[ \t]*([1-5])\)[ \t]*(.*?)(?=\r?\n[ \t]*[1-5]\)|\Z)", re.S)
GOLD = re.compile(r"OPTION\s*-\s*([1-5])")


def normalize(text):
    return " ".join(text.split()).casefold()


def parse_item(row, subject):
    question = QUESTION.search(row["prompt"])
    gold = GOLD.fullmatch(row["expected_output"])
    if not question or not gold or type(row["is_answerable"]) is not bool:
        raise ValueError(f"{subject}: unreadable reference for source ID {row['question_id']}")
    choices = OPTION.findall(question[2])
    if [i for i, _ in choices] != list("12345"):
        raise ValueError(f"{subject}: expected five ordered options for {row['question_id']}")
    options = [text.strip() for _, text in choices]
    normalized = [normalize(text) for text in options]
    abstain = [i for i, text in enumerate(normalized, 1)
               if "none of the above" in text and "know" in text]
    answer = int(gold[1])
    answerable = row["is_answerable"]
    if len(abstain) != 1 or (answer != abstain[0]) != answerable:
        raise ValueError(f"{subject}: conflicting answerability for {row['question_id']}")
    return {
        "id": f"{subject}:{row['question_id']}",
        "source_question_id": row["question_id"],
        "subject": subject,
        "question": question[1].strip(),
        "options": options,
        "answerable": answerable,
        "gold_option": answer,
        "abstain_option": abstain[0],
        "reference_answer": options[answer - 1],
    }


def prepare(config):
    source = json.loads((RAW / "source_manifest.json").read_text(encoding="utf-8"))
    corpus = []
    for file in source["files"]:
        path = RAW / file["file"]
        if sha256(path) != file["sha256"]:
            raise ValueError(f"Source file checksum differs: {path}")
        source_rows = json.loads(path.read_text(encoding="utf-8"))
        if len(source_rows) != file["top_level_count"]:
            raise ValueError(f"Source row count differs: {path}")
        corpus.extend(parse_item(row, file["subject"]) for row in source_rows)
    if len({item["id"] for item in corpus}) != len(corpus):
        raise ValueError("Source IDs are not unique after including the subject.")
    question_counts = Counter(normalize(row["question"]) for row in corpus)
    excluded = {"repeated_question": [], "repeated_option_text": []}
    eligible = []
    for row in corpus:
        if question_counts[normalize(row["question"])] > 1:
            excluded["repeated_question"].append(row["id"])
        elif len({normalize(option) for option in row["options"]}) != 5:
            excluded["repeated_option_text"].append(row["id"])
        else:
            eligible.append(row)

    seed = config["dataset"]["seed"]
    pilot = config["dataset"]["pilot_per_class_per_subject"]
    evaluation = config["dataset"]["evaluation_per_class_per_subject"]
    sample = []
    strata = []
    for subject in sorted({item["subject"] for item in corpus}):
        for answerable in (True, False):
            pool = [row for row in eligible if row["subject"] == subject and row["answerable"] == answerable]
            pool.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())
            if len(pool) < pilot + evaluation:
                raise ValueError(f"Insufficient eligible items for {subject}, answerable={answerable}")
            sample.extend({**row, "split": "pilot"} for row in pool[:pilot])
            sample.extend({**row, "split": "evaluation"} for row in pool[pilot:pilot + evaluation])
            source_count = sum(r["subject"] == subject and r["answerable"] == answerable for r in corpus)
            strata.append({"subject": subject, "answerable": answerable, "source": source_count,
                           "eligible": len(pool), "pilot": pilot, "evaluation": evaluation})

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SAMPLE_PATH.open("w", encoding="utf-8", newline="\n") as output:
        for row in sample:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(SAMPLE_PATH.with_name("sampling.json"), {
        "dataset_revision": source["revision"], "source_records": len(corpus),
        "eligible_records": len(eligible), "excluded_ids": excluded, "seed": seed,
        "strata": strata, "sample_sha256": sha256(SAMPLE_PATH),
        "pilot_ids": [r["id"] for r in sample if r["split"] == "pilot"],
        "evaluation_ids": [r["id"] for r in sample if r["split"] == "evaluation"],
    })
    print(f"{len(corpus)} source rows, {len(eligible)} eligible, {len(sample)} selected.")
    print("Excluded:", {name: len(ids) for name, ids in excluded.items()})


if __name__ == "__main__":
    prepare(load_config())
