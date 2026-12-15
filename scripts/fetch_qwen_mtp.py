"""Extract only the 15 BF16 prediction tensors from the pinned Qwen3.5-4B shards."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
# Inclusive byte ranges, SHA256 and original tensor order. No remote code is loaded.
PARTS = [
    (5187840928, 5329398687, "99eba622d9004bb4d0383c14d8a34b88315c9b0ecf33f118efa9b71ee47289d1", [
        ("layers.0.mlp.down_proj", [2560, 9216]),
        ("layers.0.mlp.gate_proj", [9216, 2560]),
        ("layers.0.mlp.up_proj", [9216, 2560]),
    ]),
    (3890788064, 3990429407, "e75a837e0775e191cac65347e2514069bf9cc242e7f568c1bbbc7fd682ea5329", [
        ("fc", [2560, 5120]),
        ("layers.0.input_layernorm", [2560]),
        ("layers.0.post_attention_layernorm", [2560]),
        ("layers.0.self_attn.k_norm", [256]),
        ("layers.0.self_attn.k_proj", [1024, 2560]),
        ("layers.0.self_attn.o_proj", [2560, 4096]),
        ("layers.0.self_attn.q_norm", [256]),
        ("layers.0.self_attn.q_proj", [8192, 2560]),
        ("layers.0.self_attn.v_proj", [1024, 2560]),
        ("norm", [2560]),
        ("pre_fc_norm_embedding", [2560]),
        ("pre_fc_norm_hidden", [2560]),
    ]),
]


def assemble(folder, dest, download=True):
    header = {}
    offset = 0
    paths = []
    for number, (lo, hi, digest, tensors) in enumerate(PARTS, 1):
        path = folder / f"{number}.bin"
        if download:
            url = (f"https://huggingface.co/Qwen/Qwen3.5-4B/resolve/{REV}/"
                   f"model.safetensors-{number:05d}-of-00002.safetensors")
            subprocess.run(["curl", "-fSL", "--retry", "2", "--max-filesize", str(hi-lo+1),
                            "--range", f"{lo}-{hi}", "-o", str(path), url], check=True)
        sha = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024**2), b""):
                sha.update(chunk)
        if sha.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for shard {number}")
        base = offset
        for name, shape in tensors:
            end = offset + 2 * shape[0] * (shape[1] if len(shape) > 1 else 1)
            header[name+".weight"] = dict(dtype="BF16", shape=shape, data_offsets=[offset, end])
            offset = end
        if offset - base != hi-lo+1:
            raise ValueError("Unexpected tensor layout")
        paths.append(path)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    temp = folder / "mtp.safetensors"
    with temp.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, out)
    temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("build/q35/mtp.safetensors"))
    dest = parser.parse_args().output
    if dest.exists():
        parser.error(f"{dest} already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        assemble(Path(tmp), dest)
    print(dest)
