"""Per-model tuning for short chat. Manual profile selection always takes priority."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile


def storage():
    if sys.platform == "darwin":
        folder = Path.home() / "Library/Application Support"
    elif sys.platform == "win32":
        folder = Path(os.getenv("LOCALAPPDATA", str(Path.home())))
    else:
        folder = Path(os.getenv("XDG_STATE_HOME", str(Path.home() / ".local/state")))
    return folder / "Larpy"


def recommendation(rows):
    by_name = {r["measured"]: r for r in rows}
    base, low = by_name["Balanced"], by_name["Low memory"]
    speed = low["tps"] / base["tps"]
    smaller = bool(base["size"] and low["size"] and low["size"] <= base["size"] * .95)
    if low["first"] <= base["first"] * 1.10 and (speed >= 1.05 or (speed >= .97 and smaller)):
        return "Low memory"
    return "Balanced"


def file_for(model):
    return storage() / "profiles" / (sha256(model.encode()).hexdigest() + ".json")


def save_profile(model, rows):
    result = recommendation(rows)
    target = file_for(model)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as f:
        json.dump({"model":model, "profile":result, "measurements":rows}, f)
    os.replace(f.name, target)
    return result


def calibration(model):
    try:
        record = json.loads(file_for(model).read_text())
        if record.get("model") == model and record.get("profile") in {"Low memory", "Balanced"}:
            rows = record["measurements"]
            if recommendation(rows) == record["profile"]:
                return record
    except (OSError, ValueError, AttributeError, KeyError, TypeError, ZeroDivisionError):
        pass
    return {}


def choose(model, messages):
    # Only use a smaller window for short chats. Allow for chat template overhead.
    if sum(len(m["content"].encode()) + 32 for m in messages) > 900:
        return "Balanced"
    return calibration(model).get("profile", "Balanced")
