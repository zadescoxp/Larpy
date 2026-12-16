"""Narrow native bridge for the bundled interface."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import queue
import statistics
import subprocess
import sys
import tempfile
import threading

from .inventory import scan
from .runtime import Runtime, MTP_MODELS
from .tuning import storage, calibration


MTP_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"


def prediction_head(model=MTP_MODEL):
    """Resolve a local head without accepting paths from the web view."""
    if model != MTP_MODEL:
        head = storage() / f"mtp-{MTP_MODELS[model]}.safetensors"
        return head if head.is_file() else None
    installed = storage() / "mtp.safetensors"
    if installed.is_file():
        return installed
    root = Path(__file__).resolve().parents[1]
    if getattr(sys, "frozen", False):
        location = Path(__file__).with_name("mlx-python.txt")
        if not location.is_file():
            return None
        root = Path(location.read_text().strip()).parents[2]
    local = root / "build/q35/mtp.safetensors"
    return local if local.is_file() else None


def hardware():
    if sys.platform == "darwin":
        try:
            cpu, memory = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"],
                text=True, stderr=subprocess.DEVNULL).splitlines()
            return {"chip": cpu, "memory": f"{round(int(memory) / 2**30)} GB unified memory"}
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    return {"chip": platform.machine(), "memory": platform.system()}


def state_file():
    return storage() / "state.json"


class Bridge:
    def __init__(self, state=None):
        self._state = state or state_file()
        self._engine = Runtime()
        self._lock = threading.Lock()
        self._events = queue.Queue()
        self._running = False

    def load(self):
        state = json.loads(self._state.read_text(encoding="utf-8")) if self._state.exists() else {}
        models = self.models()
        for model in models:
            if model["chat"] and (record := calibration(model["name"])):
                state.setdefault("results", {})[model["name"]] = [
                    dict(row, recommended=row["measured"] == record["profile"])
                    for row in record["measurements"]
                ]
        return {"models": models, "hardware": hardware(), "state": state}

    def models(self):
        ready = {name: prediction_head(name) is not None for name in MTP_MODELS}
        return [dict(asdict(m), mtp=ready.get(m.name) if m.chat else None)
                for m in scan()]

    def save(self, state):
        with self._lock:
            self._state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=self._state.parent, delete=False,
                                             encoding="utf-8") as out:
                json.dump(state, out, ensure_ascii=False)
            os.replace(out.name, self._state)

    def _compare_decoders(self, model, head):
        """Use one model at a time and leave Auto calibration untouched."""
        prompts = [
            "Explain how a CPU cache works in detail with examples.",
            "Write a Python function to perform a binary search, then explain its complexity.",
            "Give Python code for an iterative function reverse(head) that reverses a linked list.",
        ]
        engine = self._engine
        for i, (name, weights) in enumerate([("MLX", None), ("Metal MTP", head)]):
            engine.mlx.stop()
            engine.mlx.mtp = weights
            if engine.cancelled.is_set():
                raise InterruptedError()
            caps = engine.verify(model)
            rows = []
            for j, prompt in enumerate([prompts[0], *prompts]):
                label = f"Run {j} of 3" if j else "Warming up"
                self._events.put(dict(progress=f"{name} · {label}", step=i*4+j))
                row = engine._generate(model, [dict(role="user", content=prompt)],
                                       "Balanced", lambda _: None, caps, 128 if j else 16, True)
                if j:
                    if not row["seconds"] or row["first"] is None:
                        raise RuntimeError("Missing inference timing")
                    rows.append(row)
            self._events.put(dict(measured=name,
                                  tps=round(statistics.median(r["tokens"]/r["seconds"] for r in rows), 2),
                                  first=statistics.median(r["first"] for r in rows),
                                  size=max(r["peak"] for r in rows)))

    def start(self, task, model, messages, profile, mtp=False):
        with self._lock:
            if self._running or not self._events.empty():
                raise RuntimeError("Another request is in progress.")
            if task == "compare" and not mtp:
                raise ValueError("Comparison requires Metal MTP.")
            head = None
            if mtp:
                if model not in MTP_MODELS or task not in ("chat", "compare"):
                    raise ValueError("Metal MTP requires a supported Qwen3.5 MLX chat.")
                head = prediction_head(model)
                if head is None:
                    raise ValueError("Prediction head missing. Rescan Models or turn off Metal MTP.")
            if self._engine.mlx.mtp != head:
                self._engine.close()
                self._engine = Runtime(mtp=head)
            self._running = True
            self._engine.cancelled.clear()

        def run():
            result = {}
            try:
                if task == "compare":
                    self._compare_decoders(model, head)
                elif task == "bench":
                    result["recommended"] = self._engine.optimize(model, self._events.put)
                else:
                    result["stats"] = self._engine.chat(model, messages, profile, self._events.put)
            except Exception as exc:
                result["error"] = str(exc) or "Request interrupted"
            finally:
                with self._lock:
                    self._running = False
                    self._events.put({"done": True, **({"stopped": True} if
                                      self._engine.cancelled.is_set() else result)})
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        events = []
        try:
            events.append(self._events.get(timeout=.15))
            while True:
                events.append(self._events.get_nowait())
        except queue.Empty:
            return events

    def stop(self):
        self._engine.cancel()


def launch():
    import webview
    bridge = Bridge()
    entry = Path(__file__).parent / "ui" / "index.html"
    if not entry.with_name("main.js").is_file():
        raise SystemExit("Build the interface with npm run build first.")
    win = webview.create_window("Larpy", str(entry.resolve()), js_api=bridge, width=1210,
                                height=790, min_size=(650, 510), background_color="#131416",
                                text_select=True, zoomable=False)
    if sys.platform == "darwin":
        def dark_titlebar():
            import AppKit
            win.native.setAppearance_(AppKit.NSAppearance.appearanceNamed_("NSAppearanceNameDarkAqua"))
        win.events.before_show += dark_titlebar
    try:
        webview.start()
    finally:
        bridge._engine.close()
