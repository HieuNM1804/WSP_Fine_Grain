"""Resumable snapshots of a WSP-FG run, for hosts whose sessions end (Kaggle: 12 hours per GPU session).

  python wsp_fg/harness/snapshot.py save --run wsp_fg/runs/<run> --to /kaggle/working/wsp_snapshots
  python wsp_fg/harness/snapshot.py restore --archive /kaggle/working/wsp_snapshots/<run>.tar.gz \
      --runs-dir wsp_fg/runs --task wsp_fg/tasks/sketchy_fg
  python wsp_fg/harness/driver.py --run wsp_fg/runs/<run> --resume

A snapshot holds the whole run folder and its unseen evaluations, except the large arrays of earlier forward passes
(work/fwd_<k>/**/*.npy; their CSV and JSON files are kept), the agent's empty working folder and the practice links.
After a restore the next turn starts a new conversation (the handoff message with the editor's notes.md), and the
editor is told which arrays are gone.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402

FWD_ARRAY = re.compile(r"^work/fwd_\d+/(?:.*/)?[^/]+\.npy$")
SKIP_DIRS = {"agent_cwd", "practice_view", "claude_config"}


def _keep(rel):
    top = rel.split("/", 1)[0]
    return top not in SKIP_DIRS and not FWD_ARRAY.match(rel) and not rel.endswith((".kernel_pid", ".driver_pid"))


def save(run_dir, target_dir):
    run_dir = os.path.abspath(run_dir)
    name = os.path.basename(run_dir)
    os.makedirs(target_dir, mode=0o700, exist_ok=True)
    os.chmod(target_dir, 0o700)  # snapshots hold the evaluation scores: not readable by the editor's kernel
    final = os.path.join(target_dir, f"{name}.tar.gz")
    tmp = final + ".part"
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        for dirpath, dirnames, filenames in os.walk(run_dir):
            rel_dir = os.path.relpath(dirpath, run_dir).replace(os.sep, "/")
            dirnames[:] = [d for d in dirnames if rel_dir != "." or d not in SKIP_DIRS]
            for fn in filenames:
                path = os.path.join(dirpath, fn)
                rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
                if _keep(rel) and not os.path.islink(path):
                    tar.add(path, arcname=f"run/{rel}", recursive=False)
        eval_dir = os.path.join(common.EVAL_DIR, name)
        if os.path.isdir(eval_dir):
            for fn in sorted(os.listdir(eval_dir)):
                tar.add(os.path.join(eval_dir, fn), arcname=f"eval/{fn}", recursive=False)
    os.replace(tmp, final)
    return final, os.path.getsize(final)


def restore(archive, runs_dir, task_dir=None, snapshot_dir=None):
    name = os.path.basename(archive)
    for suffix in (".tar.gz", ".tgz"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise SystemExit(f"invalid run name {name!r}")
    run_dir = os.path.abspath(os.path.join(runs_dir, name))
    if os.path.exists(os.path.join(run_dir, "state.json")):
        raise SystemExit(f"{run_dir} already exists; resume it directly")
    eval_dir = os.path.join(common.EVAL_DIR, name)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or member.name.startswith("/") or ".." in member.name.split("/"):
                continue
            head, _, rel = member.name.partition("/")
            base = {"run": run_dir, "eval": eval_dir}.get(head)
            if base is None:
                continue
            out = os.path.join(base, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with tar.extractfile(member) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    cfg_path, state_path = os.path.join(run_dir, "config.json"), os.path.join(run_dir, "state.json")
    cfg, state = json.load(open(cfg_path)), json.load(open(state_path))
    if task_dir:
        cfg["task"] = os.path.abspath(task_dir)
    if snapshot_dir:
        cfg["snapshot_dir"] = os.path.abspath(snapshot_dir)
    cfg.setdefault("restores", []).append({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "archive": name})
    state["thread"] = None        # the editor's conversation lived on the old machine: start a handoff
    state["req_keys"] = {}        # the arrays of earlier passes are gone, so repeating a request is allowed
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=1)
    with open(state_path, "w") as f:
        json.dump(state, f, indent=1)
    notices = os.path.join(run_dir, "notices")
    os.makedirs(notices, exist_ok=True)
    n = len([f for f in os.listdir(notices) if f.endswith(".txt")]) + 1
    with open(os.path.join(notices, f"{n:03d}_restored.txt"), "w") as f:
        f.write("The session was moved to a new machine. /work was restored with your notes, your edits "
                "(/work/edited and any copies you made), and the CSV and JSON files of every earlier forward pass, "
                "but the .npy arrays inside /work/fwd_<k>/ folders (embeddings, activations, statistics) are gone. "
                "Rerun a pass if you need those arrays again; an identical request is allowed this time. Your "
                "budget and counts are unchanged.")
    for d in ("work", "notices", "turns"):
        os.makedirs(os.path.join(run_dir, d), exist_ok=True)
    return run_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save")
    s.add_argument("--run", required=True)
    s.add_argument("--to", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--archive", required=True)
    r.add_argument("--runs-dir", default=os.path.join(common.WSP, "runs"))
    r.add_argument("--task", default=None, help="task folder on this machine (rewrites config.json)")
    r.add_argument("--snapshot-dir", default=None, help="where later snapshots go (rewrites config.json)")
    a = p.parse_args()
    if a.cmd == "save":
        path, size = save(a.run, a.to)
        print(f"{path} ({size / 2**20:.0f} MiB)")
    else:
        print(restore(a.archive, a.runs_dir, a.task, a.snapshot_dir))


if __name__ == "__main__":
    main()
