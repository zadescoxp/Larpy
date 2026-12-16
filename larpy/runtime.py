"""Ollama transport shared by desktop and CLI. Never pull or redirect a model."""
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import threading
import time

from .inventory import scan
from .native import MLX
from .tuning import choose, save_profile

MTP_MODELS = {f"mlx-community/Qwen3.5-{size}-MLX-4bit": size for size in ("0.8B", "2B", "4B")}

PROFILES = {
    "Balanced": {"num_ctx": 4096, "num_batch": 512},
    "Low memory": {"num_ctx": 2048, "num_batch": 128},
    "Long context": {"num_ctx": 8192, "num_batch": 512},
}


def metrics(chunk, first):
    def speed(prefix):
        duration = chunk.get(prefix + "_duration", 0)
        count = chunk.get(prefix + "_count", 0)
        return round(count * 1e9 / duration, 2) if duration and count else None
    return dict(tps=speed("eval"), prefill=speed("prompt_eval"),
                tokens=chunk.get("eval_count", 0), first=first,
                load=round(chunk.get("load_duration", 0) / 1e9, 3),
                seconds=round(chunk.get("total_duration", 0) / 1e9, 3),
                truncated=chunk.get("done_reason") == "length")


class Runtime:
    def __init__(self, mtp=None):
        self.mlx = MLX(mtp)
        self.port = int(os.getenv("LARPY_PORT", "11434"))
        self.process = None
        self.current = None
        self.cancelled = threading.Event()

    def _get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("GET", "/api/" + path)
            reply = conn.getresponse()
            if reply.status != 200:
                raise RuntimeError("Ollama failed to list local models.")
            return json.loads(reply.read())
        finally:
            conn.close()

    def _local_models(self):
        try:
            return self._get("tags")["models"]
        except (ConnectionRefusedError, ConnectionResetError):
            pass
        exe = shutil.which("ollama") or next((str(p) for p in [
            Path("/Applications/Ollama.app/Contents/Resources/ollama"),
            Path("/opt/homebrew/bin/ollama"), Path("/usr/local/bin/ollama"),
            Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "Programs/Ollama/ollama.exe"
        ] if p.is_file()), None)
        if self.cancelled.is_set():
            raise InterruptedError()
        if not exe:
            raise RuntimeError("Install Ollama or start it on this device to use chat.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{self.port}", OLLAMA_NO_CLOUD="1",
                   OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NOPRUNE="1")
        self.process = subprocess.Popen([exe, "serve"], env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(100):
            if self.cancelled.is_set() or self.process.poll() is not None:
                break
            time.sleep(.1)
            try:
                return self._get("tags")["models"]
            except (ConnectionRefusedError, ConnectionResetError):
                continue
        raise RuntimeError("Could not start Ollama. Try running ollama serve.")

    def verify(self, model):
        if self.mlx.mtp is not None:
            if model not in MTP_MODELS:
                raise ValueError("--mtp requires Qwen3.5 0.8B, 2B or 4B MLX 4-bit")
            if not Path(self.mlx.mtp).is_file():
                raise ValueError("Missing MTP head. Pass the matching local prediction head to --mtp.")
        match = next((m for m in scan() if m.name == model and m.chat), None)
        if not match:
            raise ValueError("Select an installed Ollama or supported MLX text model from Models.")
        if getattr(match,"source","") == "Hugging Face":
            self._stop_ollama()
            return {"mlx_path": match.path}
        self.mlx.stop()
        tag = next((t for t in self._local_models() if t["name"] == model), None)
        if not tag or tag.get("remote_host") or tag.get("remote_model"):
            raise ValueError("This model isn't installed in the active local Ollama server.")
        caps = tag.get("capabilities", [])
        if caps and "completion" not in caps:
            raise ValueError("This model does not support text generation.")
        return caps

    def cancel(self):
        self.cancelled.set()
        self.mlx.stop()
        conn = self.current
        if conn and (sock := conn.sock):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self):
        self.cancel()
        self._stop_ollama()

    def _stop_ollama(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def _generate(self, model, messages, profile, emit, caps, limit, bench=False):
        if self.cancelled.is_set():
            raise InterruptedError()
        if isinstance(caps, dict):
            return self.mlx.generate(caps["mlx_path"], messages, PROFILES[profile], limit, emit, self.cancelled, reuse=not bench)
        options = dict(PROFILES[profile], num_predict=limit)
        if bench:
            options.update(temperature=0, seed=42)
        payload = dict(model=model, stream=True, messages=messages,
                       options=options, keep_alive="2m")
        if "thinking" in caps:
            payload["think"] = False
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        self.current = conn
        first = None
        start = time.perf_counter()
        try:
            conn.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            if reply.status != 200:
                raise RuntimeError(json.loads(reply.read()).get("error", "Ollama request failed"))
            for line in reply:
                if self.cancelled.is_set():
                    raise InterruptedError()
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                content = chunk.get("message", {}).get("content", "")
                if content:
                    if first is None:
                        first = round(time.perf_counter() - start, 3)
                    emit({"text": content})
                if chunk.get("done"):
                    return metrics(chunk, first)
            raise RuntimeError("Ollama closed the stream before the reply finished.")
        finally:
            conn.close()
            self.current = None

    def chat(self, model, messages, profile, emit):
        caps = self.verify(model)
        if not messages or any(m["role"] not in ("assistant", "user") or
                               not isinstance(m["content"], str) for m in messages):
            raise ValueError("Invalid conversation")
        clean = [dict(role=m["role"], content=m["content"]) for m in messages]
        actual = choose(model, clean) if profile == "Auto" else profile
        stats = self._generate(model, clean, actual, emit, caps, 1024)
        return dict(stats, profile=actual)

    def optimize(self, model, emit):
        rows = []
        def relay(event):
            if "measured" in event:
                rows.append(event)
            emit(event)
        self.benchmark(model, relay)
        if self.cancelled.is_set():
            raise InterruptedError()
        return save_profile(model, rows)

    def benchmark(self, model, emit):
        """Warm each profile and compare identical workloads across both configurations."""
        caps = self.verify(model)
        prompts = ["Explain how a CPU cache works in detail with examples.",
                   "Write a detailed Python tutorial on sorting a list.",
                   "Summarize the trend in this workload log in detail.\n" + "\n".join(
                       f"Batch {i}: {1024+i*4} tokens in {10+i} seconds." for i in range(16))]
        profiles = ["Balanced", "Low memory"]
        runs = {name: [] for name in profiles}
        for i, profile in enumerate(profiles):
            emit({"progress": f"Warming up · {profile}", "step": i * 4})
            for j, prompt in enumerate(["Count from one to ten.", *prompts]):
                if j:
                    emit({"progress": f"{profile} · Run {j} of 3", "step": 4*i+j})
                result = self._generate(model, [{"role": "user", "content": prompt}], profile,
                                        lambda _: None, caps, 64 if j else 4, True)
                if j:
                    if not result["tps"] or result["first"] is None:
                        raise RuntimeError("The model did not return usable performance data.")
                    runs[profile].append(result)
            try:
                size = max(r["peak"] for r in runs[profile]) if isinstance(caps,dict) else next((m.get("size") for m in self._get("ps")["models"] if m["name"] == model), None)
            except (OSError, ValueError, KeyError, RuntimeError):
                size = None
            emit({"measured": profile, "tps": statistics.median(r["tps"] for r in runs[profile]),
                  "first": statistics.median(r["first"] for r in runs[profile]), "size": size})
        return runs
