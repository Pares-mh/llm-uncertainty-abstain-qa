"""Run the pinned quantized model through a loopback-only llama.cpp server."""

import contextlib
import json
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from .protocol import ROOT

TOOLS = ROOT.parent / ".project-tools"
DEFAULT_SERVER = TOOLS / "llama" / "llama-server.exe"
DEFAULT_WEIGHTS = TOOLS / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
OPTION_GRAMMAR = 'root ::= "OPTION - " [1-5]'
OPTION_RECORD = re.compile(r"OPTION - [1-5]")


def request_json(url, payload=None, timeout=90):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def runtime_version(server):
    return subprocess.check_output(
        [str(server), "--version"], stderr=subprocess.STDOUT, text=True, timeout=20
    ).strip()


@contextlib.contextmanager
def serve(server: Path, weights: Path, model: dict, log_path: Path, grammar=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(server), "-m", str(weights), "--alias", model["id"],
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(model["context_size"]), "-np", "1",
        "-t", str(model["threads"]), "-ngl", str(model["gpu_layers"]),
    ]
    if grammar is not None:
        command.extend(("--grammar", grammar))
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            started = time.monotonic()
            while time.monotonic() - started < 60:
                if process.poll() is not None:
                    raise RuntimeError(f"Model server exited. See {log_path}")
                try:
                    if request_json(f"{url}/health", timeout=2).get("status") == "ok":
                        break
                except URLError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Model server did not start. See {log_path}")
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
