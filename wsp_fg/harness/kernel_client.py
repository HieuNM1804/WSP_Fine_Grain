"""Harness side of the persistent sandbox kernel (no GPU, clean environment).

  /model      read-only  model/tensors/*.npy, model/arch.json
  /practice   read-only  index.jsonl, categories.json, stats.json, sketch/<category>/, photo/<category>/ (seen only)
  /work       read-write the run's work folder, kept between runs and across kernel restarts
  /opt/kernel read-only  kernel.py, prelude.py, edit_rules.py

Two isolation modes, chosen by --sandbox (recorded in the run's config.json and in loop.log):
  bwrap  bubblewrap with --unshare-all: no network, only the folders above (and /usr) are visible.
  plain  for hosts where unprivileged namespaces are unavailable (some Kaggle images): a plain subprocess with a
         cleared environment, CUDA hidden, and /model, /practice, /work, /opt/kernel created as symlinks at the
         filesystem root (needs root; one plain-mode run per machine at a time). Started as root, the kernel drops to
         an unprivileged user (WSP_KERNEL_USER, default "nobody") that owns /work, so it cannot read root-only
         folders: the evaluation scores (wsp_fg/eval/<run>, mode 0700), the snapshots and the logs under /root.
         /practice links only the seen categories, but world-readable paths (such as the dataset mount) stay
         readable: like the rules of Exp 8 that cannot be enforced technically, the prompt forbids reading them and
         tool_calls.jsonl records every cell.
  auto   bwrap if a probe run succeeds, else plain.
"""
import json
import os
import pwd
import resource
import select
import shutil
import signal
import subprocess
import sys
import time

from resources import mem_available_gb, protect_others, tree_rss_gb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SANDBOX_PYTHON = os.environ.get("WSP_SANDBOX_PYTHON", sys.executable)
PLAIN_LINKS = ("/model", "/practice", "/work", "/opt/kernel")
PLAIN_LOCK = "/tmp/wsp_plain_kernel.lock"


def ascii_only(text):
    return text.encode("ascii", "replace").decode("ascii")


def _bwrap_base():
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--dev", "/dev", "--tmpfs", "/tmp"]
    if os.environ.get("WSP_SANDBOX_PROC", "1") != "0":
        cmd += ["--proc", "/proc"]
    python = os.path.realpath(SANDBOX_PYTHON)
    prefix = os.path.dirname(os.path.dirname(python))
    extra = [p for p in os.environ.get("WSP_SANDBOX_BINDS", "").split(":") if p]
    if not prefix.startswith("/usr/"):
        extra.append(prefix)
    for path in dict.fromkeys(extra):
        if os.path.isdir(path):
            cmd += ["--ro-bind", path, path]
    return cmd, python


def bwrap_available():
    if not shutil.which("bwrap"):
        return False
    base, python = _bwrap_base()
    try:
        p = subprocess.run(base + [python, "-I", "-c", "import numpy, torch"], capture_output=True, timeout=300)
        return p.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Kernel:
    def __init__(self, work_dir, practice_dir, dataset_root, categories, timeout=900, mem_gb=16, max_out=0,
                 threads=8, min_free_ram_gb=8.0, log=None, mode="auto"):
        self.work_dir = os.path.abspath(work_dir)
        self.practice_dir = os.path.abspath(practice_dir)
        self.dataset_root = os.path.abspath(dataset_root)
        self.categories = categories
        self.timeout, self.mem, self.max_out, self.threads = timeout, int(mem_gb) << 30, max_out, threads
        self.min_free_ram_gb = min_free_ram_gb
        self.log = log or (lambda text: None)
        self.proc = None
        self.starts = 0
        self.peak_rss_gb = 0.0
        if mode == "auto":
            mode = "bwrap" if bwrap_available() else "plain"
        if mode not in ("bwrap", "plain"):
            raise ValueError(f"unknown sandbox mode {mode!r}")
        self.mode = mode
        self.user = None  # (uid, gid) the plain-mode kernel runs as
        if mode == "plain" and os.geteuid() == 0:
            entry = pwd.getpwnam(os.environ.get("WSP_KERNEL_USER", "nobody"))
            self.user = (entry.pw_uid, entry.pw_gid)

    def fix_ownership(self):
        """Give the unprivileged kernel user /work and everything in it (forward passes write there as root)."""
        if not self.user:
            return
        for root, dirs, files in os.walk(self.work_dir):
            for name in dirs + files:
                try:
                    os.lchown(os.path.join(root, name), *self.user)
                except OSError:
                    pass
        os.lchown(self.work_dir, *self.user)

    # ------------------------------------------------------------------ commands
    def _env(self):
        return {"HOME": "/tmp", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": str(self.threads),
                "MKL_NUM_THREADS": str(self.threads), "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0"}

    def _bwrap_cmd(self):
        cmd, python = _bwrap_base()
        cmd += ["--ro-bind", os.path.join(HERE, "sandbox_lib"), "/opt/kernel",
                "--ro-bind", os.path.join(ROOT, "model"), "/model", "--dir", "/practice"]
        for name in ("index.jsonl", "categories.json", "stats.json", "split.json"):
            if os.path.exists(os.path.join(self.practice_dir, name)):
                cmd += ["--ro-bind", os.path.join(self.practice_dir, name), f"/practice/{name}"]
        for mode in ("sketch", "photo"):
            for category in self.categories:
                cmd += ["--ro-bind", os.path.join(self.dataset_root, mode, category), f"/practice/{mode}/{category}"]
        cmd += ["--bind", self.work_dir, "/work", "--chdir", "/work"]
        for key, value in self._env().items():
            cmd += ["--setenv", key, value]
        return cmd + [python, "-I", "/opt/kernel/kernel.py"]

    def _practice_view(self):
        """<run>/practice_view: the practice index files and links to the seen category folders only."""
        view = os.path.join(os.path.dirname(self.work_dir), "practice_view")
        os.makedirs(view, exist_ok=True)
        for name in ("index.jsonl", "categories.json", "stats.json", "split.json"):
            dst = os.path.join(view, name)
            if not os.path.lexists(dst) and os.path.exists(os.path.join(self.practice_dir, name)):
                os.symlink(os.path.join(self.practice_dir, name), dst)
        for mode in ("sketch", "photo"):
            os.makedirs(os.path.join(view, mode), exist_ok=True)
            for category in self.categories:
                dst = os.path.join(view, mode, category)
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(self.dataset_root, mode, category), dst)
        return view

    def _plain_links(self):
        if os.path.exists(PLAIN_LOCK):
            owner = open(PLAIN_LOCK).read().strip()
            if owner != self.work_dir and os.path.exists(owner):
                pid_file = os.path.join(os.path.dirname(owner), ".kernel_pid")
                pid = int(open(pid_file).read()) if os.path.exists(pid_file) else 0
                if pid and os.path.exists(f"/proc/{pid}"):
                    raise RuntimeError(f"another plain-mode kernel is running for {owner}; use --sandbox bwrap or "
                                       "run one plain-mode run at a time")
        targets = {"/model": os.path.join(ROOT, "model"), "/practice": self._practice_view(),
                   "/work": self.work_dir, "/opt/kernel": os.path.join(HERE, "sandbox_lib")}
        os.makedirs("/opt", exist_ok=True)
        for link, target in targets.items():
            if os.path.islink(link):
                os.remove(link)
            elif os.path.exists(link):
                raise RuntimeError(f"{link} exists and is not a symlink; plain mode cannot use it")
            os.symlink(target, link)
        with open(PLAIN_LOCK, "w") as f:
            f.write(self.work_dir)

    def _limits(self):
        resource.setrlimit(resource.RLIMIT_AS, (self.mem, self.mem))
        protect_others()
        if self.mode == "plain" and self.user:
            os.setgroups([])
            os.setgid(self.user[1])
            os.setuid(self.user[0])

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.stop()
        if self.mode == "bwrap":
            cmd, kwargs = self._bwrap_cmd(), {}
        else:
            self._plain_links()
            self.fix_ownership()
            cmd = [os.path.realpath(SANDBOX_PYTHON), "-I", "/opt/kernel/kernel.py"]
            kwargs = {"cwd": "/work", "env": self._env()}
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, bufsize=1, preexec_fn=self._limits, start_new_session=True,
                                     **kwargs)
        with open(os.path.join(os.path.dirname(self.work_dir), ".kernel_pid"), "w") as f:
            f.write(str(self.proc.pid))
        self.starts += 1

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                self.proc.kill()
            self.proc.wait()
        self.proc = None

    def run(self, code):
        """Run one cell. Returns (output text, restarted: bool, seconds)."""
        restarted_before = False
        if not self.alive():
            self.start()
            restarted_before = self.starts > 1
        t0 = time.time()
        note = ""
        try:
            self.proc.stdin.write(json.dumps({"code": code}) + "\n")
            self.proc.stdin.flush()
            ready, low_memory = [], None
            while not ready and time.time() - t0 < self.timeout:
                ready, _, _ = select.select([self.proc.stdout], [], [], 2.0)
                if ready:
                    break
                rss = tree_rss_gb(self.proc.pid)
                self.peak_rss_gb = max(self.peak_rss_gb, rss)
                ram, _ = mem_available_gb()
                if ram < self.min_free_ram_gb and rss >= 2.0:
                    low_memory = (ram, rss)
                    break
            if low_memory:
                note = (f"[stopped: the machine's free memory fell to {low_memory[0]:.1f} GB while this cell ran "
                        f"(the kernel held {low_memory[1]:.1f} GB). The kernel was restarted and its variables are "
                        "lost. Use less memory: load fewer arrays at once, use float16 or memory-mapped arrays "
                        "(open_npy), and delete what you no longer need.]")
                self.log(f"kernel watchdog: free RAM {low_memory[0]:.1f} GB < {self.min_free_ram_gb} GB with the "
                         f"kernel at {low_memory[1]:.1f} GB; cell stopped")
                out = ""
            elif not ready:
                note = f"[timed out after {self.timeout} s: the kernel was restarted and its variables are lost]"
                out = ""
            else:
                line = self.proc.stdout.readline()
                if line:
                    out = json.loads(line)["out"]
                else:
                    self.proc.wait()
                    err = self.proc.stderr.read()[-2000:]
                    note = (f"[the kernel died (exit code {self.proc.returncode}; the memory limit is "
                            f"{self.mem >> 30} GB): it was restarted and its variables are lost]")
                    if err.strip():
                        note += "\n[stderr]\n" + err
                    out = ""
        except (BrokenPipeError, OSError) as exc:
            out, note = "", f"[the kernel could not be reached ({exc}): it was restarted and its variables are lost]"
        seconds = round(time.time() - t0, 2)
        if note:
            self.stop()
            self.start()
            out = (out + "\n" + note).strip()
        out = ascii_only(out)
        if self.max_out and len(out) > self.max_out:  # 0: the whole output is returned
            out = out[:self.max_out] + f"\n[output cut at {self.max_out:,} characters]"
        return (out or "(no output)"), bool(note) or restarted_before, seconds
