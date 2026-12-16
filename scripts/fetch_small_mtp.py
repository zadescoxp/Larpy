"""Install a verified Qwen3.5 prediction head without downloading the full checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

HEADS = {
    "0.8B": ("2fc06364715b967f1860aea9cf38778875588b17",
             "3be165b4d75e7490d9430d40e7825fc29377b3edd44fcfb7e22e42c2cbeafe13"),
    "2B": ("15852e8c16360a2fea060d615a32b45270f8a8fc",
           "0407dd9cfcbc3d69bca8d78a4054f4542639bed73f615d74a0c88da6d70fac7c"),
}


def fetch(size):
    revision, _ = HEADS[size]
    url = (f"https://huggingface.co/Qwen/Qwen3.5-{size}/resolve/{revision}/"
           "model.safetensors-00001-of-00001.safetensors")

    def read(start, stop):
        return subprocess.check_output(["curl", "-fsSL", "--retry", "2",
                                        "--range", f"{start}-{stop-1}",
                                        "--max-filesize", str(stop-start), url])

    prefix = read(0, 262144)
    offset = 8 + int.from_bytes(prefix[:8], "little")
    header = json.loads(prefix[8:offset])
    tensors = {k[4:]: v for k, v in header.items() if k.startswith("mtp.")}
    if len(tensors) != 15:
        raise ValueError("Unexpected MTP header")
    lo = min(t["data_offsets"][0] for t in tensors.values())
    hi = max(t["data_offsets"][1] for t in tensors.values())
    if not 0 < hi-lo < 200_000_000:
        raise ValueError("Unexpected MTP payload")
    for tensor in tensors.values():
        tensor["data_offsets"] = [i-lo for i in tensor["data_offsets"]]
    raw = json.dumps(tensors).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + read(offset+lo, offset+hi)


def install(size, data):
    if hashlib.sha256(data).hexdigest() != HEADS[size][1]:
        raise ValueError("Prediction head checksum mismatch")
    folder = Path.home() / "Library/Application Support/Larpy"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = folder / f"mtp-{size}.safetensors"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        f.write(data)
    os.replace(f.name, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=HEADS)
    size = parser.parse_args().size
    print(install(size, fetch(size)))
