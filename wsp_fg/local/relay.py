"""Run WSP-FG on an offline Kaggle session, with the editor (Claude Code) on this machine.

Kaggle (Internet off) runs the driver, the sandbox kernel, the forward passes, the evaluations and the snapshots.
This machine runs only the editor: for every turn it fetches the prompt through the VS Code notebook bridge, calls
Claude Code locally (harness/backend_claude.py: a new session with its own state folder, tools off, the neutral
system prompt) and sends the reply back. Nothing of this terminal, of VS Code or of any other Claude Code session
reaches the editor. Keep VS Code open with kaggle.ipynb connected to the Kaggle kernel, and do not run long cells in
that notebook while a run is served (the bridge needs an idle kernel).

  python wsp_fg/local/relay.py check                    # bridge, kernel, GPU, dataset, remote code
  python wsp_fg/local/relay.py push                     # this repository at HEAD -> Kaggle (git archive)
  python wsp_fg/local/relay.py weights                  # ViT-B-32.pt from ~/.cache/clip, unless already there
  python wsp_fg/local/relay.py deps                     # wheels for Python packages missing on Kaggle
  python wsp_fg/local/relay.py setup                    # setup_kaggle.sh on Kaggle (practice split, tests)
  python wsp_fg/local/relay.py baseline                 # unedited CLIP on the unseen split
  python wsp_fg/local/relay.py start --budget 50        # launch a run on Kaggle, then serve its editor turns
  python wsp_fg/local/relay.py serve --run <name>       # (re)attach to a run and serve its turns
  python wsp_fg/local/relay.py resume --run <name>      # restart a stopped run (or restore it from its snapshot)
  python wsp_fg/local/relay.py status --run <name>
  python wsp_fg/local/relay.py fetch --run <name> [--snapshot]
  python wsp_fg/local/relay.py stop --run <name>

Authentication: ANTHROPIC_API_KEY (a paid API key, sk-ant-api...) or CLAUDE_CODE_OAUTH_TOKEN (a subscription token
from `claude setup-token`, sk-ant-oat...) in the environment, or typed into a hidden prompt when the relay starts (the
kind is recognized from its prefix). A test call in a throwaway session checks it before any editor turn. It is used
only on this machine and never sent to Kaggle.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "wsp_fg" / "harness"))

from bridge import Bridge, BridgeError  # noqa: E402

REMOTE_REPO = os.environ.get("WSP_REMOTE_REPO", "/kaggle/working/WSP_Fine_Grain")
REMOTE_RUNS = os.environ.get("WSP_REMOTE_RUNS", "/wsp/runs")  # reachable by the unprivileged kernel user
REMOTE_LOGS = "/root/wsp_logs"                                  # root-only: driver output, setup, baseline
SNAPSHOTS = os.environ.get("WSP_REMOTE_SNAPSHOTS", "/kaggle/working/wsp_snapshots")
DATA = os.environ.get("WSP_DATA", "/kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg")
LOCAL_RUNS = REPO / "wsp_fg" / "runs_local"
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
POLL_S = 5


def now():
    return time.strftime("%H:%M:%S")


def say(text):
    print(f"[{now()}] {text}", flush=True)


def remote_run(name):
    return f"{REMOTE_RUNS}/{name}"


def follow(b, log_path, rc_path, every=5):
    """Print a remote log as it grows until rc_path appears; return the exit code."""
    offset = 0
    while True:
        text, offset, _ = b.read_from(log_path, offset)
        if text:
            print(text, end="", flush=True)
        rc = b.run_json(f"""
            import os
            p = {rc_path!r}
            return open(p).read().strip() if os.path.isfile(p) else None
        """)
        if rc is not None:
            text, offset, _ = b.read_from(log_path, offset)
            print(text, end="", flush=True)
            return int(rc or 1)
        time.sleep(every)


def run_script(b, name, shell_cmd, cwd=REMOTE_REPO):
    """Run a shell command on Kaggle in the background and follow its output."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    log, rc = f"/root/wsp_logs/{name}-{stamp}.log", f"/root/wsp_logs/{name}-{stamp}.rc"
    b.spawn(["bash", "-c", f"{shell_cmd}; echo $? > {rc}"], log, cwd)
    code = follow(b, log, rc)
    if code:
        raise SystemExit(f"{name} failed with exit code {code} (log on Kaggle: {log})")


# ---------------------------------------------------------------------------------------------- commands
def cmd_check(b, _args):
    info = b.run_json(f"""
        import os, platform, subprocess, sys, urllib.request
        def online():
            try:
                urllib.request.urlopen("https://pypi.org", timeout=6)
                return True
            except Exception:
                return False
        gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().splitlines()
        stamp = os.path.join({REMOTE_REPO!r}, ".source_commit")
        import shutil
        return {{"python": sys.version.split()[0], "executable": sys.executable, "gpus": gpus,
                 "internet": online(), "dataset": os.path.isdir(os.path.join({DATA!r}, "sketch")),
                 "remote_commit": open(stamp).read().strip() if os.path.isfile(stamp) else None,
                 "task_ready": os.path.isfile(os.path.join({REMOTE_REPO!r}, "wsp_fg/tasks/sketchy_fg/task.json")),
                 "weights": os.path.exists(os.path.join({REMOTE_REPO!r}, "ViT-B-32.pt")),
                 "bwrap": shutil.which("bwrap") is not None, "user": os.environ.get("USER") or os.getuid(),
                 "disk_free_gb": {{p: round(shutil.disk_usage(p).free / 2**30, 1)
                                   for p in ("/kaggle/working", "/root") if os.path.isdir(p)}}}}
    """, timeout=120)
    print(json.dumps(info, indent=1))
    local = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print("local HEAD:", local, "| on Kaggle:", info["remote_commit"] == local)


def cmd_push(b, args):
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty and not args.allow_dirty:
        raise SystemExit("Uncommitted changes to tracked files; commit first (push sends HEAD), or pass --allow-dirty.")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    data = subprocess.run(["git", "-C", str(REPO), "archive", "--format=zip", "HEAD"], capture_output=True,
                          check=True).stdout
    say(f"pushing {commit[:10]} ({len(data) / 2**20:.1f} MiB)")
    zip_path = f"/kaggle/working/.wsp_push_{commit[:12]}.zip"
    b.upload(data, zip_path, label="code")
    info = b.run_json(f"""
        import os, zipfile
        root = {REMOTE_REPO!r}
        os.makedirs(root, exist_ok=True)
        with zipfile.ZipFile({zip_path!r}) as z:
            names = z.namelist()
            for n in names:
                if n.startswith("/") or ".." in n.split("/"):
                    raise ValueError(n)
            z.extractall(root)
        for n in names:
            if n.endswith(".sh"):
                os.chmod(os.path.join(root, n), 0o755)
        with open(os.path.join(root, ".source_commit"), "w") as f:
            f.write({commit!r})
        os.remove({zip_path!r})
        return {{"files": len(names), "root": root}}
    """, timeout=600)
    say(f"code at {info['root']} ({info['files']} entries), commit {commit[:10]}")


def cmd_weights(b, _args):
    target = f"{REMOTE_REPO}/ViT-B-32.pt"
    found = b.run_json(f"""
        import glob, hashlib, os
        for p in [{target!r}] + glob.glob("/kaggle/input/**/ViT-B-32.pt", recursive=True):
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == {CLIP_SHA!r}:
                        if p != {target!r}:
                            os.makedirs(os.path.dirname({target!r}), exist_ok=True)
                            if os.path.lexists({target!r}):
                                os.remove({target!r})
                            os.symlink(p, {target!r})
                        return p
        return None
    """, timeout=900)
    if found:
        say(f"ViT-B-32.pt already on Kaggle: {found}")
        return
    local = Path(os.environ.get("WSP_LOCAL_WEIGHTS", Path.home() / ".cache" / "clip" / "ViT-B-32.pt"))
    if not local.is_file():
        raise SystemExit(f"{local} not found; set WSP_LOCAL_WEIGHTS to a ViT-B-32.pt file")
    data = local.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest() != CLIP_SHA:
        raise SystemExit(f"{local} has the wrong SHA-256")
    say(f"uploading {local} ({len(data) / 2**20:.0f} MiB; about one minute per 30 MiB)")
    b.upload(data, target, label="ViT-B-32.pt")
    say("weights uploaded")


def cmd_deps(b, _args):
    info = b.run_json("""
        import importlib.util, sys
        need = {"ftfy": ["ftfy", "wcwidth"], "regex": ["regex"], "sympy": ["sympy", "mpmath"],
                "networkx": ["networkx"], "safetensors": ["safetensors"]}
        missing = [m for m in need if importlib.util.find_spec(m) is None]
        return {"missing": missing, "packages": sorted({p for m in missing for p in need[m]}),
                "py": f"{sys.version_info.major}{sys.version_info.minor}"}
    """)
    if not info["packages"]:
        say("no missing packages on Kaggle")
        return
    say(f"missing on Kaggle: {info['missing']}; downloading wheels for Python {info['py']}")
    out = REPO / "wsp_fg" / "runs_local" / "_wheels"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:", "-d", str(out),
                    "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64",
                    "--platform", "any", "--python-version", info["py"], "--implementation", "cp",
                    *info["packages"]], check=True)
    for wheel in sorted(out.glob("*.whl")):
        b.upload(wheel.read_bytes(), f"{REMOTE_REPO}/wheels/{wheel.name}", label=wheel.name)
        say(f"uploaded {wheel.name}")
    run_script(b, "deps", f"{sys_python(b)} -m pip install -q --no-index --find-links wheels wheels/*.whl")


def sys_python(b):
    return b.run_json("import sys\nreturn sys.executable")


def cmd_setup(b, _args):
    run_script(b, "setup", f"WSP_BACKEND=relay bash wsp_fg/setup_kaggle.sh {DATA}")


def cmd_baseline(b, args):
    for split in ("test", "val"):
        run_script(b, f"baseline-{split}", f"CUDA_VISIBLE_DEVICES={args.gpu} {sys_python(b)} "
                                           f"wsp_fg/eval/evaluate_edit.py --original --split {split} --workers 8")
    print_scores(b, None)


def launch(b, name, driver_args):
    run = remote_run(name)
    env = {"WSP_BACKEND": "relay", "WSP_SNAPSHOT_DIR": SNAPSHOTS}
    pid = b.spawn(["bash", "wsp_fg/run_kaggle.sh", *driver_args], f"{REMOTE_LOGS}/{name}.out", REMOTE_REPO, env)
    local = LOCAL_RUNS / name
    local.mkdir(parents=True, exist_ok=True)
    (local / "remote.json").write_text(json.dumps({"name": name, "remote_run": run, "pid": pid}, indent=1))
    say(f"driver started on Kaggle: {run} (pid {pid}); log {REMOTE_LOGS}/{name}.out")


def cmd_start(b, args):
    ready = b.run_json(f"import os\nreturn os.path.isfile({REMOTE_REPO + '/wsp_fg/tasks/sketchy_fg/task.json'!r})")
    if not ready:
        raise SystemExit("Kaggle is not set up yet: run push, weights, setup first")
    name = args.name or (f"opus55-{args.effort}-fg-b{args.budget}-"
                         f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}")
    ensure_auth()
    launch(b, name, ["--task", "wsp_fg/tasks/sketchy_fg", "--run", remote_run(name), "--budget", str(args.budget),
                     "--checkpoints", args.checkpoints, "--gpu", args.gpu, "--model", args.model,
                     "--effort", args.effort])
    serve(b, name)


def cmd_resume(b, args):
    name = args.run
    run = remote_run(name)
    where = b.run_json(f"""
        import os
        if os.path.isfile({run + '/state.json'!r}):
            return "run"
        return "snapshot" if os.path.isfile({SNAPSHOTS + '/' + name + '.tar.gz'!r}) else None
    """)
    if where is None:
        raise SystemExit(f"no run folder and no snapshot for {name} on Kaggle")
    if where == "snapshot":
        run_script(b, "restore", f"{sys_python(b)} wsp_fg/harness/snapshot.py restore --archive "
                                 f"{SNAPSHOTS}/{name}.tar.gz --runs-dir {REMOTE_RUNS} --task wsp_fg/tasks/sketchy_fg "
                                 f"--snapshot-dir {SNAPSHOTS}")
    ensure_auth()
    launch(b, name, ["--run", run, "--resume"])
    serve(b, name)


def remote_state(b, name):
    run = remote_run(name)
    return b.run_json(f"""
        import glob, json, os
        run = {run!r}
        relay = os.path.join(run, "relay")
        reqs = sorted(os.path.basename(p)[4:-5] for p in glob.glob(os.path.join(relay, "req_*.json")))
        pending = [k for k in reqs if not os.path.exists(os.path.join(relay, "resp_" + k + ".json"))]
        state = json.load(open(os.path.join(run, "state.json"))) if os.path.isfile(os.path.join(run, "state.json")) else {{}}
        pid_file = os.path.join(run, ".driver_pid")
        alive = False
        if os.path.isfile(pid_file):
            try:
                with open("/proc/%s/stat" % open(pid_file).read().strip()) as f:
                    alive = f.read().split()[2] != "Z"
            except OSError:
                alive = False
        return {{"pending": pending, "alive": alive,
                 "state": {{k: state.get(k) for k in ("turn", "passes", "budget", "runs", "done", "handoffs")}}}}
    """)


_AUTH_CHECKED = False


def ensure_auth(model="claude-opus-5-5"):
    """Credentials for the editor's CLI, then one tiny call in a throwaway session to check them (once per process).

    Each run uses a fresh Claude Code state folder, so a login stored in your own ~/.claude is not available:
    give an Anthropic API key (ANTHROPIC_API_KEY, sk-ant-api...) or a subscription token (CLAUDE_CODE_OAUTH_TOKEN
    from `claude setup-token`, sk-ant-oat...). They are used only on this machine."""
    global _AUTH_CHECKED
    auth_vars = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
    # Your own Claude Code may reach the API through settings.json (for example a third-party gateway:
    # ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN). The run's fresh state folder does not read that file, so its
    # ANTHROPIC_* environment entries that this shell does not set are carried over; nothing else of your
    # configuration is (no memory, history, hooks or other settings).
    settings = Path.home() / ".claude" / "settings.json"
    try:
        env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    except (OSError, json.JSONDecodeError):
        env = {}
    carried = {k: str(v) for k, v in env.items() if k.startswith("ANTHROPIC_") and v and not os.environ.get(k)}
    if carried:
        os.environ.update(carried)
        say(f"using {sorted(carried)} from {settings}")
    if not any(os.environ.get(v) for v in auth_vars):
        secret = getpass("Anthropic API key (sk-ant-api...) or Claude subscription token (sk-ant-oat...), "
                         "input hidden: ").strip()
        if not secret:
            raise SystemExit("Credentials are needed: each run uses a fresh Claude Code state folder, without your "
                             "login.")
        os.environ["CLAUDE_CODE_OAUTH_TOKEN" if secret.startswith("sk-ant-oat") else "ANTHROPIC_API_KEY"] = secret
    if os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        say("both ANTHROPIC_API_KEY and CLAUDE_CODE_OAUTH_TOKEN are set; the CLI decides which one it uses")
    gateway = os.environ.get("ANTHROPIC_BASE_URL")
    if gateway:
        say(f"API endpoint: {gateway} (a gateway: its prices may differ from the list prices used for costs)")
    if os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        say("both ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are set; remove the one your provider does not use "
            "(Remove-Item Env:ANTHROPIC_API_KEY) if the test call fails")
    for var in auth_vars:
        value = os.environ.get(var)
        if not value:
            continue
        clean = value.strip().strip('"').strip("'")
        if clean != value:
            os.environ[var] = value = clean
        bad = [c for c in value if ord(c) < 33 or ord(c) > 126]
        say(f"{var}: {value[:6]}... ({len(value)} characters)")
        anthropic_key = not gateway and var != "ANTHROPIC_AUTH_TOKEN"
        if bad or value.endswith("...") or len(value) < 20 or (anthropic_key and not value.startswith("sk-ant-")):
            raise SystemExit(f"{var} does not look like a real key (no spaces or control characters; an Anthropic "
                             "key starts with sk-ant-; a third-party key also needs ANTHROPIC_BASE_URL). Set it "
                             f"with $env:{var} = \"<the whole key>\" and run again.")
    if _AUTH_CHECKED:
        return
    import tempfile
    import backend_claude
    with tempfile.TemporaryDirectory(prefix="wsp-auth-") as d:
        rec = backend_claude.call("Reply with the single word OK.", backend_claude.new_session_id(), False,
                                  os.path.join(d, "turns", "t000"), model, "low", "Answer the user's request.",
                                  timeout=300, retries=1, log=say)
    if not rec["ok"]:
        result = (rec.get("audit") or {}).get("result") or {}
        raise SystemExit(f"The editor's CLI could not answer a test call (rc {rec['rc']}): "
                         f"{(rec.get('answer') or '')[:200]} {rec.get('stderr_tail', '')[-500:]} {result}. "
                         "Check the key or token.")
    kind = ("API key" if os.environ.get("ANTHROPIC_API_KEY") else
            "gateway token" if os.environ.get("ANTHROPIC_AUTH_TOKEN") else "subscription token")
    say(f"credentials ok ({kind}; "
        f"test call answered by {((rec['audit'] or {}).get('init') or {}).get('model')}, "
        f"tool_free={rec['audit']['tool_free']})")
    _AUTH_CHECKED = True


def answer(b, name, key):
    """Serve one editor request: fetch it, call Claude Code here, send the response back."""
    import backend_claude

    local = LOCAL_RUNS / name
    resp_local = local / "relay" / f"resp_{key}.json"
    if not resp_local.is_file():
        req = json.loads(b.download(f"{remote_run(name)}/relay/req_{key}.json").decode("utf-8"))
        turn_dir = local / "turns" / req["turn"]
        say(f"{req['turn']}: editor call ({'resume' if req['resume'] else 'new conversation'}, "
            f"{len(req['prompt']):,} chars)")
        record = backend_claude.call(req["prompt"], req["session_id"], req["resume"], str(turn_dir), req["model"],
                                     req["effort"], req["instructions"], timeout=req["timeout"],
                                     retries=req["retries"], log=say, autocompact=req.get("autocompact"))
        if record.get("cmd"):
            record["cmd"] = ["claude"] + list(record["cmd"][1:])  # no local install path in the Kaggle records
        files = {}
        for fn in ("events.jsonl", "stderr.log"):
            path = turn_dir / fn
            files[fn] = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        resp_local.parent.mkdir(parents=True, exist_ok=True)
        tmp = resp_local.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "record": record, "files": files, "host": "local relay"}),
                       encoding="utf-8")
        tmp.replace(resp_local)
        usage = ((record.get("audit") or {}).get("result") or {}).get("usage") or {}
        import costs
        upto = int(req["turn"][1:])
        before = costs.summarize(str(local / "turns"), req["model"], upto_turn=upto - 1)["cost_usd"]
        total = costs.summarize(str(local / "turns"), req["model"], upto_turn=upto)
        say(f"{req['turn']}: reply ok={record['ok']} tool_free={record['audit']['tool_free']} "
            f"{record['wall_s']} s, output tokens {usage.get('output_tokens')}, turn cost "
            f"${total['cost_usd'] - before:.3f}; run so far ${total['cost_usd']:.2f} "
            f"(token estimate ${total['cost_estimate_usd']:.2f})")
    b.upload(resp_local.read_bytes(), f"{remote_run(name)}/relay/resp_{key}.json")


def scores(b, name):
    """{label: {"test": metrics, "val": metrics}} of a run (or of the unedited model when name is None)."""
    return b.run_json(f"""
        import glob, json, os
        base = {REMOTE_REPO + '/wsp_fg/eval/'!r}
        name = {name!r}
        if name is None:
            paths = [(p, "unedited") for p in glob.glob(base + "unedited_*/result.json")]
        else:
            paths = [(p, os.path.basename(p)[:-5]) for p in glob.glob(base + name + "/*.json")]
        out = {{}}
        for p, label in sorted(paths):
            r = json.load(open(p))
            if label.endswith("_cost"):
                t = r["tokens"]
                out.setdefault(label[:-5], {{}})["cost"] = {{
                    "usd": r["cost_usd"], "estimate_usd": r["cost_estimate_usd"], "calls": r["editor_calls"],
                    "input": t["input_all"], "cache_read": t["cache_read"], "output": t["output"],
                    "thinking": t["thinking"], "passes": r.get("passes")}}
                continue
            split = "val" if r.get("split") == "val" or label.endswith("_val") or p.endswith("_val/result.json")                 else "test"
            label = label[:-4] if label.endswith("_val") else label
            out.setdefault(label, {{}})[split] = {{k: round(r[k], 4) for k in ("acc@1", "acc@5", "mrr") if k in r}}
        return out
    """)


def print_scores(b, name, only=None):
    table = scores(b, name)
    for label in sorted(table, key=lambda l: (l != "unedited", l)):
        if only is not None and label not in only:
            continue
        row = table[label]
        cells = [f"{split} " + " ".join(f"{k} {v:.4f}" for k, v in row[split].items())
                 for split in ("val", "test") if split in row]
        print(f"  [{label}] " + " | ".join(cells), flush=True)
        if "cost" in row:
            c = row["cost"]
            print(f"  [{label}] editor use up to here: {c['calls']} calls, input {c['input']:,} tokens "
                  f"(cache read {c['cache_read']:,}), output {c['output']:,} (thinking {c['thinking']:,}), "
                  f"cost ${c['usd']:.2f} (token estimate ${c['estimate_usd']:.2f})", flush=True)
    return table


def print_local_cost(b, name, label):
    """Editor tokens and cost up to the turn of a checkpoint, from the turn records kept on this machine."""
    import costs
    run = remote_run(name)
    info = b.run_json(f"""
        import json, os
        run = {run!r}
        path = os.path.join(run, "checkpoints", {label!r}, "info.json")
        cfg = json.load(open(os.path.join(run, "config.json")))
        turn = json.load(open(path))["turn"] if os.path.isfile(path) else json.load(open(os.path.join(run, "state.json")))["turn"]
        return {{"turn": turn, "model": cfg["model"]}}
    """)
    s = costs.summarize(str(LOCAL_RUNS / name / "turns"), info["model"], upto_turn=info["turn"])
    print(f"  [{label}] editor use up to turn {info['turn']}: {costs.describe(s)}", flush=True)
    (LOCAL_RUNS / name / f"{label}_cost.json").write_text(json.dumps(s, indent=1), encoding="utf-8")


def serve(b, name):
    ensure_auth()
    seen_scores = set(scores(b, name))
    say(f"serving editor turns of {name} (Ctrl+C to detach; the run waits on Kaggle until you serve again)")
    last = None
    while True:
        try:
            st = remote_state(b, name)
            for key in st["pending"]:
                answer(b, name, key)
            if st["pending"]:
                continue
            current = scores(b, name)
            fresh = [l for l, row in current.items() if l not in seen_scores and "val" in row and "test" in row]
            if fresh:
                say("checkpoint scores (validation = 21 held-out seen classes, test = 21 unseen classes; never shown "
                    "to the editor):")
                print_scores(b, None)
                print_scores(b, name, only=fresh)
                for label in fresh:
                    if "cost" not in current[label]:
                        print_local_cost(b, name, label)
                seen_scores.update(fresh)
            s = st["state"]
            line = f"turn {s.get('turn')}, passes {s.get('passes')}/{s.get('budget')}, python runs {s.get('runs')}"
            if line != last:
                say(line)
                last = line
            if not st["alive"]:
                if s.get("done"):
                    say("run finished; fetching results")
                    fetch(b, name, snapshot=False)
                else:
                    say("the driver is not running on Kaggle (see status); resume with: relay.py resume --run "
                        + name)
                return
        except BridgeError as exc:
            say(f"bridge: {exc}; retrying in 30 s")
            time.sleep(30)
            continue
        time.sleep(POLL_S)


def fetch(b, name, snapshot):
    local = LOCAL_RUNS / name
    run = remote_run(name)
    names = b.run_json(f"""
        import glob, os
        out = [p for p in [{run + '/result.zip'!r}, {run + '/state.json'!r}, {run + '/loop.log'!r},
                           {run + '/final_answer.md'!r}, {run + '/explanations.md'!r}] if os.path.isfile(p)]
        out += sorted(glob.glob({REMOTE_REPO + '/wsp_fg/eval/' + name + '/*.json'!r}))
        out += sorted(glob.glob({run + '/readable/*.md'!r}))
        return out
    """)
    if snapshot:
        names.append(f"{SNAPSHOTS}/{name}.tar.gz")
    for path in names:
        rel = ("eval/" + Path(path).name if "/wsp_fg/eval/" in path else
               "snapshot.tar.gz" if path.endswith(".tar.gz") else Path(path).relative_to(run).as_posix())
        target = local / "fetched" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b.download(path, label=rel))
        say(f"fetched {target}")


def cmd_serve(b, args):
    serve(b, args.run)


def cmd_status(b, args):
    st = remote_state(b, args.run)
    print(json.dumps(st, indent=1))
    print_scores(b, args.run)
    import costs
    model = json.loads((LOCAL_RUNS / args.run / "turns" / "t001" / "run.json").read_text(encoding="utf-8")).get(
        "model", "claude-opus-5-5") if (LOCAL_RUNS / args.run / "turns" / "t001" / "run.json").is_file() \
        else "claude-opus-5-5"
    print("editor use so far:", costs.describe(costs.summarize(str(LOCAL_RUNS / args.run / "turns"), model)))
    text, _, size = b.read_from(f"{REMOTE_LOGS}/{args.run}.out", 0, 2_000_000)
    print("".join(text.splitlines(True)[-25:]))



def cmd_fetch(b, args):
    fetch(b, args.run, args.snapshot)


def cmd_stop(b, args):
    b.run_json(f"""
        import subprocess
        return subprocess.run(["pkill", "-TERM", "-f", "driver.py .*{args.run}"]).returncode
    """)
    say("stop signal sent; the state is saved on Kaggle")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notebook", default="kaggle.ipynb", help="notebook open in VS Code with the Kaggle kernel")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("push")
    s.add_argument("--allow-dirty", action="store_true")
    sub.add_parser("weights")
    sub.add_parser("deps")
    sub.add_parser("setup")
    s = sub.add_parser("baseline")
    s.add_argument("--gpu", default="0")
    s = sub.add_parser("start")
    s.add_argument("--budget", type=int, default=50)
    s.add_argument("--checkpoints", default="10,20,30,40")
    s.add_argument("--gpu", default="0")
    s.add_argument("--model", default="claude-opus-5-5")
    s.add_argument("--effort", default="xhigh")
    s.add_argument("--name", default=None)
    for cmd in ("serve", "resume", "status", "stop"):
        sub.add_parser(cmd).add_argument("--run", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--run", required=True)
    s.add_argument("--snapshot", action="store_true")
    args = p.parse_args()
    for stream in (sys.stdout, sys.stderr):  # remote logs hold progress bars; Windows consoles default to cp1252
        stream.reconfigure(encoding="utf-8", errors="replace")
    b = Bridge(REPO, args.notebook, log=say)
    b.enable()
    handler = globals()[f"cmd_{args.cmd}"]
    try:
        handler(b, args)
    except KeyboardInterrupt:
        say("detached (the run keeps its state on Kaggle)")
    except BridgeError as exc:
        raise SystemExit(f"bridge error: {exc}")


if __name__ == "__main__":
    main()
