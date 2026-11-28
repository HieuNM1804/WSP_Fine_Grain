"""Editor backend for hosts without Internet (Kaggle with Internet off): the editor runs on another machine.

The driver runs here (sandbox kernel, forward passes, evaluation, state, snapshots). For every turn this backend writes
the request into <run>/relay/req_<turn>_<n>.json and waits for <run>/relay/resp_<turn>_<n>.json. The local relay
(wsp_fg/local/relay.py) fetches the request through the VS Code notebook bridge, makes the call with
harness/backend_claude.py on that machine (a new Claude Code session with its own state folder, tools off, the neutral
system prompt), and writes the response back. The response holds the same record backend_claude returns, plus the raw
events.jsonl and stderr.log, so the turn files and the tool-free audit here are those of the real call.
"""
import json
import os
import time
import uuid

POLL_S = 2.0


def new_session_id():
    return str(uuid.uuid4())


def call(prompt, session_id, resume, turn_dir, model, effort, instructions, timeout=7200, retries=4,
         log=print, autocompact=None):
    os.makedirs(turn_dir, exist_ok=True)
    run_dir = os.path.dirname(os.path.dirname(turn_dir))
    relay = os.path.join(run_dir, "relay")
    os.makedirs(relay, exist_ok=True)
    turn = os.path.basename(turn_dir)
    n = 1
    while os.path.exists(os.path.join(relay, f"req_{turn}_{n}.json")):
        n += 1
    key = f"{turn}_{n}"
    request = {"key": key, "turn": turn, "prompt": prompt, "session_id": session_id, "resume": resume,
               "model": model, "effort": effort, "instructions": instructions, "timeout": timeout,
               "retries": retries, "autocompact": autocompact, "created": time.time()}
    tmp = os.path.join(relay, f".req_{key}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(request, f)
    os.replace(tmp, os.path.join(relay, f"req_{key}.json"))
    response_path = os.path.join(relay, f"resp_{key}.json")
    t0, last_log = time.time(), time.time()
    while not os.path.exists(response_path):
        if time.time() - last_log >= 600:
            log(f"{turn}: waiting for the local relay ({(time.time() - t0) / 60:.0f} min)")
            last_log = time.time()
        time.sleep(POLL_S)
    with open(response_path, encoding="utf-8") as f:
        response = json.load(f)
    record = response["record"]
    for name in ("events.jsonl", "stderr.log"):
        with open(os.path.join(turn_dir, name), "w", encoding="utf-8") as f:
            f.write(response.get("files", {}).get(name, ""))
    if record.get("ok") and record.get("answer") is not None:
        with open(os.path.join(turn_dir, "answer.md"), "w", encoding="utf-8") as f:
            f.write(record["answer"])
    record["relay"] = {"key": key, "waited_s": round(time.time() - t0, 1), "editor_host": response.get("host")}
    with open(os.path.join(turn_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in record.items() if k != "answer"}, f, indent=1)
    return record
