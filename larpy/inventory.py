"""Read model metadata without loading weights, starting a server or using the network."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from .native import interpreter


@dataclass(frozen=True)
class Model:
    source: str
    name: str
    path: str
    status: str
    size_bytes: int = 0
    format: str = ""
    quantization: str = ""
    detail: str = ""
    chat: bool = False


def _metadata(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError("metadata missing or too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invalid metadata")
    return data


def _ollama(root: Path, manifest: Path, name: str) -> Model:
    data = _metadata(manifest)
    config = data["config"]
    layers = data["layers"]
    if not isinstance(layers, list) or not layers:
        raise ValueError("no model layers")
    size = missing = 0
    info = {}
    for part in [config, *layers]:
        digest = part["digest"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError("invalid blob digest")
        blob = root / "blobs" / digest.replace(":", "-")
        if not blob.is_file() or blob.stat().st_size != part["size"]:
            missing += 1
        elif part is config:
            info = _metadata(blob)
        else:
            size += part["size"]
    capabilities = info.get("capabilities") or []
    chat = (not missing and not info.get("remote_host") and not info.get("remote_model")
            and not name.endswith("-cloud") and not name.endswith(":cloud")
            and ("completion" in capabilities or (not capabilities and info.get("model_format") == "gguf")))
    return Model("Ollama", name, str(manifest), "incomplete" if missing else "present",
                 size, info.get("model_format") or "", info.get("file_type") or "",
                 f"{missing} missing or wrong-size blobs" if missing else "", bool(chat))


def _huggingface(snapshot: Path, name: str) -> Model:
    config = snapshot / "config.json"
    info = _metadata(config) if config.exists() else {}
    quant = info.get("quantization") or info.get("quantization_config") or {}
    bits = quant.get("bits") if isinstance(quant, dict) else None
    files = {p for p in snapshot.rglob("*")
             if p.suffix.lower() in {".safetensors", ".gguf", ".onnx"}
             or (p.name.startswith("pytorch_model") and p.suffix == ".bin")}
    for index in snapshot.glob("*.index.json"):
        weights = _metadata(index).get("weight_map", {})
        if not isinstance(weights, dict):
            raise ValueError("invalid weight map")
        for filename in set(weights.values()):
            relative = Path(filename)
            if relative.anchor or ".." in relative.parts:
                raise ValueError("invalid shard path")
            files.add(snapshot / relative)
    sizes = [p.stat().st_size if p.is_file() else 0 for p in files]
    missing = sizes.count(0)
    status = "incomplete" if missing else "present" if files else "unknown"
    detail = f"{missing} missing or empty weights" if missing else (
        "" if files else "no recognized weights")
    formats = ", ".join(sorted({p.suffix[1:].lower() for p in files}))
    qwen8 = (name == "mlx-community/Qwen3-8B-4bit" and info.get("model_type") == "qwen3"
             and bits == 4 and info.get("num_hidden_layers") == 36
             and info.get("hidden_size") == 4096)
    eligible = (name.startswith("mlx-community/") and status == "present"
                and (qwen8 or info.get("model_type") in {"qwen3_5", "gemma4"})
                and not info.get("model_file") and "safetensors" in formats
                and all((snapshot / f).is_file() for f in ("tokenizer.json", "tokenizer_config.json")))
    chat = eligible and interpreter() is not None
    if eligible and not chat:
        detail = "Requires the MLX extra on Apple Silicon"
    return Model("Hugging Face", name, str(snapshot), status, sum(sizes), formats,
                 f"{bits}-bit" if bits else "", detail, chat)


def scan(ollama: Path | None = None, hub: Path | None = None) -> list[Model]:
    """Return one record per Ollama tag and Hugging Face snapshot."""
    home = Path.home()
    cache = Path(os.getenv("XDG_CACHE_HOME") or home / ".cache")
    hf_home = Path(os.getenv("HF_HOME") or cache / "huggingface")
    hub = (hub or Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE")
                       or hf_home / "hub")).expanduser()
    ollama = (ollama or Path(os.getenv("OLLAMA_MODELS") or home / ".ollama/models")).expanduser()
    manifests = ollama / "manifests"
    records = []
    for path in sorted(manifests.rglob("*")):
        if not path.is_file():
            continue
        parts = path.relative_to(manifests).parts
        if len(parts) < 3:
            continue
        prefix = parts[:-1]
        if prefix[0] == "registry.ollama.ai":
            prefix = prefix[1:]
            if prefix[0] == "library":
                prefix = prefix[1:]
        name = "/".join(prefix) + ":" + path.name
        try:
            records.append(_ollama(ollama, path, name))
        except (ValueError, TypeError, KeyError, OSError) as error:
            records.append(Model("Ollama", name, str(path), "error", detail=str(error)))
    for snapshot in sorted(hub.glob("models--*/snapshots/*")):
        if not snapshot.is_dir():
            continue
        name = snapshot.parents[1].name.removeprefix("models--").replace("--", "/")
        try:
            records.append(_huggingface(snapshot, name))
        except (ValueError, TypeError, KeyError, OSError) as error:
            records.append(Model("Hugging Face", name, str(snapshot), "error", detail=str(error)))
    # Prefer the locally selected revision if several snapshots share a repo ID.
    chosen = {}
    for m in records:
        if m.source == "Hugging Face" and m.chat:
            ref = Path(m.path).parents[1] / "refs/main"
            if m.name not in chosen or (ref.is_file() and ref.read_text().strip() == Path(m.path).name):
                chosen[m.name] = m.path
    from dataclasses import replace
    return [replace(m, chat=False, detail="Another revision is selected") if
            m.source == "Hugging Face" and m.chat and chosen[m.name] != m.path
            else m for m in records]


def main(argv=None) -> None:
    import argparse
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit model records as JSON")
    parser.add_argument("--ollama", type=Path, help="Ollama models directory")
    parser.add_argument("--hub", type=Path, help="Hugging Face hub cache")
    args = parser.parse_args(argv)
    records = scan(args.ollama, args.hub)
    if args.json:
        print(json.dumps([asdict(record) for record in records], indent=2))
        return
    if not records:
        print("No cached models found.")
        return
    for model in records:
        size = f"{model.size_bytes / 1e9:.2f} GB" if model.size_bytes else "—"
        print(f"{model.source:12}  {model.name:38}  {size:>9}  "
              f"{model.quantization:8}  {model.status} {model.detail}".rstrip())


if __name__ == "__main__":
    main()
