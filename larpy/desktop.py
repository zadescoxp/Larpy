"""Narrow native bridge for the bundled interface."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import tempfile
import threading

from .inventory import scan
from .runtime import Runtime
from .tuning import storage, calibration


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
        return [asdict(m) for m in scan()]

    def save(self, state):
        with self._lock:
            self._state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=self._state.parent, delete=False,
                                             encoding="utf-8") as out:
                json.dump(state, out, ensure_ascii=False)
            os.replace(out.name, self._state)

    def start(self, task, model, messages, profile):
        with self._lock:
            if self._running or not self._events.empty():
                raise RuntimeError("Another request is in progress.")
            self._running = True
            self._engine.cancelled.clear()

        def run():
            result = {}
            try:
                if task == "bench":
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
