"""Manage one reusable offline MLX worker per Larpy process."""
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent


def interpreter():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    if getattr(sys, "frozen", False):
        location = ROOT / "mlx-python.txt"
        if location.is_file():
            python = Path(location.read_text().strip())
        else:
            python = Path.home() / "Library/Application Support/Larpy/mlx/bin/python"
    elif importlib.util.find_spec("mlx_lm"):
        return Path(sys.executable)
    else:
        python = ROOT.parent / ".mlx-env/bin/python"
        if not (ROOT.parent / "pyproject.toml").is_file():
            return None
    return python if python.is_absolute() and python.is_file() else None


class MLX:
    def __init__(self, mtp=None):
        self.mtp = mtp
        self.process = None
        self.path = None
        self.lock = threading.RLock()
        self.timer = None

    def stop(self):
        with self.lock:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            proc, self.process = self.process, None
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self.stop()

    def generate(self, path, messages, options, limit, emit, cancelled, reuse):
        start = time.monotonic()
        with self.lock:
            if cancelled.is_set():
                raise InterruptedError()
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.path != path or not self.process or self.process.poll() is not None:
                self.stop()
                exe = interpreter()
                if not exe:
                    raise RuntimeError("The optional MLX environment is unavailable.")
                env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
                command = [str(exe), "-I", "-B", str(ROOT / "mlx_worker.py"), path]
                if self.mtp is not None:
                    command.append(str(self.mtp))
                self.process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, encoding="utf-8", env=env)
                self.path = path
            proc = self.process
        try:
            proc.stdin.write(json.dumps(dict(messages=messages, options=options, limit=limit, reuse=reuse))+"\n")
            proc.stdin.flush()
            first = None
            for line in proc.stdout:
                ev = json.loads(line)
                if "error" in ev:
                    raise RuntimeError("MLX: "+ev["error"])
                if "stats" in ev:
                    return dict(ev["stats"], first=first, seconds=round(time.monotonic()-start,3))
                if first is None:
                    first = round(time.monotonic()-start,3)
                emit(ev)
            raise RuntimeError("MLX exited unexpectedly. Check available memory and model files.")
        finally:
            with self.lock:
                if proc is self.process:
                    self.timer = threading.Timer(120, self._expire)
                    self.timer.daemon = True
                    self.timer.start()
