"""Run baseline, uncertainty prompting, or both on one fixed split."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from time import perf_counter

from src.model_loader import DEFAULT_SERVER, DEFAULT_WEIGHTS, OPTION_GRAMMAR, request_json, runtime_version, serve
from src.option_layout import ROTATIONS, option_order_output, order_prompt, rotate_item
from src.protocol import (
    CONDITIONS, CONFIG_PATH, RAW_OUTPUTS, ROOT, SAMPLE_PATH,
    load_config, make_prompt, read_jsonl, score, sha256, write_json,
)


def run(args):
    rotation = args.option_rotation
    if rotation is not None and not args.structured:
        raise ValueError("The option-order experiment requires --structured.")
    config = load_config()
    model = config["model"]
    weights = args.weights.resolve()
    server = args.server.resolve()
    model_hash = sha256(weights)
    if model_hash != model["weights_sha256"]:
        raise ValueError("Model weights do not match the pinned checkpoint.")
    signature = {
        "config_sha256": sha256(CONFIG_PATH), "samples_sha256": sha256(SAMPLE_PATH),
        "protocol_sha256": sha256(ROOT / "src/protocol.py"),
        "runtime_sha256": sha256(server), "weights_sha256": model_hash,
        "runtime_version": runtime_version(server), "configuration": config,
    }
    grammar = OPTION_GRAMMAR if args.structured else None
    default_root = RAW_OUTPUTS / "structured" if grammar else RAW_OUTPUTS
    if grammar is not None:
        signature["response_grammar"] = grammar
    if rotation is not None:
        signature["option_rotation"] = rotation
        signature["option_layout_sha256"] = sha256(ROOT / "src/option_layout.py")
        default_root = option_order_output(rotation)
    output_root = args.output or default_root
    output = output_root.resolve() / args.split
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "run_manifest.json"
    modes = CONDITIONS if args.condition == "both" else (args.condition,)
    sample = [item for item in read_jsonl(SAMPLE_PATH) if item["split"] == args.split]
    prompt_builder = make_prompt
    if rotation is not None:
        sample = [rotate_item(item, rotation) for item in sample]
        prompt_builder = order_prompt
    if not sample:
        raise ValueError(f"No sample rows for the {args.split} split.")
    items = {row["id"]: row for row in sample}
    requests = [(row, mode) for row in sample for mode in CONDITIONS]
    random.Random(config["decoding"]["seed"]).shuffle(requests)
    lock = output / ".run-lock"
    lock.mkdir()
    try:
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8"))["signature"] != signature:
                raise ValueError("Output directory belongs to a different experiment.")
        elif any(output.glob("*.jsonl")):
            raise ValueError("Raw records require a matching run manifest.")
        else:
            write_json(manifest, {"signature": signature, "split": args.split,
                                  "utc_started": datetime.now(timezone.utc).isoformat()})
        paths = {mode: output / f"{mode}.jsonl" for mode in modes}
        seen = set()
        for mode, path in paths.items():
            if not path.exists():
                continue
            for row in read_jsonl(path):
                key = (row["id"], mode)
                if key in seen or row["id"] not in items or row["condition"] != mode:
                    raise ValueError(f"Unexpected or duplicate result record: {key}")
                seen.add(key)
        pending = [(row, mode) for row, mode in requests
                   if mode in modes and (row["id"], mode) not in seen]
        if not pending:
            print(f"{args.split}: {len(seen)} requested replies already collected.")
            return
        print(f"{args.split}: collecting {len(pending)} replies.", flush=True)
        with serve(server, weights, model, output / "server.log", grammar=grammar) as url:
            for count, (item, mode) in enumerate(pending, 1):
                prompt = prompt_builder(item, mode, config)
                started = perf_counter()
                response = request_json(f"{url}/v1/chat/completions", {
                    "model": model["id"], "messages": [{"role": "user", "content": prompt}],
                    **config["decoding"],
                })
                duration = perf_counter() - started
                reply = response["choices"][0]
                raw = reply["message"]["content"] or ""
                option, outcome = score(item, raw)
                saved = {
                    **item, "condition": mode, "model": model["id"], "prompt": prompt,
                    "response": raw, "selected_option": option, "outcome": outcome,
                    "answered": outcome in {"correct", "incorrect"},
                    "abstained": outcome in {"appropriate_abstention", "unnecessary_abstention"},
                    "correct": outcome == "correct", "inference_seconds": round(duration, 6),
                    "finish_reason": reply["finish_reason"], "usage": response.get("usage"),
                }
                with paths[mode].open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(saved, ensure_ascii=False) + "\n")
                if count == 1 or count % 25 == 0 or count == len(pending):
                    print(f"{args.split}: {count}/{len(pending)} saved.", flush=True)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("pilot", "evaluation"), required=True)
    parser.add_argument("--condition", choices=(*CONDITIONS, "both"), default="both")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--structured", action="store_true", help="Constrain replies to one numbered option.")
    parser.add_argument("--option-rotation", type=int, choices=ROTATIONS,
                        help="Run an option-order trial with this left rotation. Requires --structured.")
    run(parser.parse_args())
