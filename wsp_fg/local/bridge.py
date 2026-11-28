"""Client of the VS Code notebook bridge (extension local-datamate.colab-bridge).

The bridge is a file queue in <workspace>/.colab_bridge/: a job file in jobs/ is executed in the kernel of a notebook
open in the same VS Code window (here kaggle.ipynb, attached to the Kaggle session), and its outputs appear in
results/. It works when the Kaggle session has Internet off, because VS Code itself carries the code to the kernel.
Limits: 1 MiB per job and per output, one job at a time, a busy kernel refuses jobs (they are retried here).

Every helper wraps the code in a function so that the notebook's variables are left alone, and returns JSON printed
after a marker. Files move in base64 chunks with a SHA-256 check.
"""
import base64
import hashlib
import json
import textwrap
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MARK = "@@WSP_JSON@@"
CHUNK = 540_000          # raw bytes per transfer job (about 720 KB of base64, under the 1 MiB job and output caps)
JOB_LIMIT = 1_000_000


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, workspace=REPO, notebook="kaggle.ipynb", log=print):
        self.root = Path(workspace).resolve()
        self.dir = self.root / ".colab_bridge"
        self.notebook = notebook
        self.log = log

    # ------------------------------------------------------------------ queue
    def enable(self):
        """Write .colab_bridge/enable.json for this workspace and notebook (the extension reads it within ~1 s)."""
        self.dir.mkdir(exist_ok=True)
        path = self.dir / "enable.json"
        want = {"enabled": True, "workspaceRoot": str(self.root), "allowedNotebooks": [self.notebook]}
        if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != want:
            path.write_text(json.dumps(want, indent=1), encoding="utf-8")
            time.sleep(2)

    def status(self):
        path = self.dir / "status.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def submit(self, code, timeout=300, busy_retries=90, claim_wait=180):
        """Run code in the notebook kernel; return its stdout. Raises BridgeError on failure."""
        jobs, results = self.dir / "jobs", self.dir / "results"
        if not jobs.is_dir() or not results.is_dir():
            raise BridgeError(f"{self.dir} has no jobs/ and results/: open {self.notebook} in VS Code (connected to "
                              "the Kaggle kernel) and make sure the Local DataMate Colab Bridge extension is enabled")
        for attempt in range(busy_retries):
            key = f"wsp_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:10]}"
            body = json.dumps({"id": key, "notebook_path": self.notebook, "timeout_seconds": int(timeout),
                               "code": code})
            if len(body.encode("utf-8")) > JOB_LIMIT:
                raise BridgeError(f"job of {len(body):,} bytes exceeds the bridge limit")
            job = jobs / f"{key}.json"
            tmp = jobs / f".{key}.tmp"
            tmp.write_text(body, encoding="utf-8")
            tmp.replace(job)
            result = results / f"{key}.json"
            t0 = time.time()
            while not result.is_file():
                if job.exists() and time.time() - t0 > claim_wait:
                    job.unlink(missing_ok=True)
                    raise BridgeError(f"job {key} was not picked up in {claim_wait} s: is VS Code open with "
                                      f"{self.notebook} and the Kaggle kernel selected?")
                if time.time() - t0 > timeout + claim_wait + 60:
                    raise BridgeError(f"no result for job {key}")
                time.sleep(0.5)
            r = json.loads(result.read_text(encoding="utf-8"))
            if r.get("status") != "ok" and "kernel_busy" in str(r.get("error")):
                if attempt % 6 == 0:
                    self.log("[bridge] the notebook kernel is busy; retrying (do not run long cells while a run is "
                             "served)")
                time.sleep(10)
                continue
            texts, errors = [], []
            for group in r.get("outputs", []):
                for item in group.get("items", []):
                    if item.get("encoding") != "utf8":
                        continue
                    (errors if "error" in item.get("mime", "") or "stderr" in item.get("mime", "")
                     else texts).append(item.get("data", ""))
            if r.get("status") != "ok":
                raise BridgeError(f"job {key}: {r.get('status')}: {r.get('error')} {''.join(errors)[-2000:]}")
            if r.get("truncated"):
                raise BridgeError(f"job {key}: output truncated by the bridge")
            out = "".join(texts)
            if MARK not in out and errors:
                raise BridgeError(f"job {key} failed: {''.join(errors)[-3000:]}")
            return out
        raise BridgeError("the notebook kernel stayed busy")

    def run_json(self, body, timeout=300):
        """Run a function body (which ends with `return <json-serializable>`) and return its value."""
        code = ("def _wsp_job():\n" + textwrap.indent(textwrap.dedent(body).strip("\n"), "    ") + "\n"
                "import json as _wsp_json\n"
                "try:\n"
                f"    print({MARK!r} + _wsp_json.dumps(_wsp_job()))\n"
                "finally:\n"
                "    del _wsp_job\n")
        out = self.submit(code, timeout=timeout)
        line = next((l for l in reversed(out.splitlines()) if l.startswith(MARK)), None)
        if line is None:
            raise BridgeError(f"no result marker in the output: {out[-2000:]}")
        return json.loads(line[len(MARK):])

    # ------------------------------------------------------------------ files
    def upload(self, data, remote_path, label=None):
        """Write bytes to remote_path atomically (chunks appended to a .part file, SHA-256 checked, renamed)."""
        digest = hashlib.sha256(data).hexdigest()
        part = f"{remote_path}.part"
        n = max(1, -(-len(data) // CHUNK))
        for i in range(n):
            b64 = base64.b64encode(data[i * CHUNK:(i + 1) * CHUNK]).decode("ascii")
            self.run_json(f"""
                import base64, os
                os.makedirs(os.path.dirname({part!r}) or ".", exist_ok=True)
                with open({part!r}, {'"wb"' if i == 0 else '"ab"'}) as f:
                    f.write(base64.b64decode({b64!r}))
                return os.path.getsize({part!r})
            """)
            if label and n > 4 and (i + 1) % max(1, n // 10) == 0:
                self.log(f"[upload] {label}: {100 * (i + 1) // n}%")
        info = self.run_json(f"""
            import hashlib, os
            with open({part!r}, "rb") as f:
                h = hashlib.file_digest(f, "sha256").hexdigest()
            if h != {digest!r}:
                os.remove({part!r})
                return {{"ok": False}}
            os.replace({part!r}, {remote_path!r})
            return {{"ok": True, "size": os.path.getsize({remote_path!r})}}
        """)
        if not info["ok"]:
            raise BridgeError(f"upload of {remote_path} failed its checksum")
        return info["size"]

    def stat(self, remote_path):
        return self.run_json(f"""
            import hashlib, os
            p = {remote_path!r}
            if not os.path.isfile(p):
                return None
            with open(p, "rb") as f:
                return {{"size": os.path.getsize(p), "sha256": hashlib.file_digest(f, "sha256").hexdigest()}}
        """, timeout=900)

    def download(self, remote_path, label=None):
        info = self.stat(remote_path)
        if info is None:
            raise BridgeError(f"{remote_path} does not exist")
        chunks = []
        n = max(1, -(-info["size"] // CHUNK))
        for i in range(n):
            b64 = self.run_json(f"""
                import base64
                with open({remote_path!r}, "rb") as f:
                    f.seek({i * CHUNK})
                    return base64.b64encode(f.read({CHUNK})).decode("ascii")
            """)
            chunks.append(base64.b64decode(b64, validate=True))
            if label and n > 4 and (i + 1) % max(1, n // 10) == 0:
                self.log(f"[download] {label}: {100 * (i + 1) // n}%")
        data = b"".join(chunks)
        if len(data) != info["size"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise BridgeError(f"download of {remote_path} failed its checksum")
        return data

    # ------------------------------------------------------------------ processes
    def spawn(self, argv, log_path, cwd, env=None):
        """Start a detached process on the kernel's machine (it outlives the job); returns its pid."""
        return self.run_json(f"""
            import os, subprocess, sys
            os.makedirs(os.path.dirname({log_path!r}), exist_ok=True)
            log = open({log_path!r}, "ab")
            p = subprocess.Popen({list(argv)!r}, cwd={cwd!r}, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True,
                                 env=dict(os.environ, WSP_GPU_PYTHON=sys.executable, **{dict(env or {})!r}))
            return p.pid
        """)

    def read_from(self, remote_path, offset, limit=400_000):
        """(text from offset, new offset, file size) of a growing log file."""
        return self.run_json(f"""
            import os
            p = {remote_path!r}
            if not os.path.isfile(p):
                return ["", {offset}, -1]
            with open(p, "rb") as f:
                f.seek({offset})
                data = f.read({limit})
            return [data.decode("utf-8", "replace"), {offset} + len(data), os.path.getsize(p)]
        """)

    def alive(self, pid):
        return self.run_json(f"""
            import os
            try:
                with open(f"/proc/{int(pid)}/stat") as f:
                    return f.read().split()[2] != "Z"
            except OSError:
                return False
        """)
