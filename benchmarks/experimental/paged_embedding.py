"""Benchmark-only lookup for Qwen3 8B input rows, without allocating the entire table."""
import json

import numpy as np
import mlx.core as mx
import mlx.nn as nn


class PagedEmbedding(nn.Module):
    """Gather only referenced rows from the pinned 4-bit input table."""
    def __init__(self, path):
        super().__init__()
        file = path / 'model.safetensors'
        with file.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            if not 0 < size <= 16*1024**2:
                raise ValueError('Invalid header length')
            header = json.loads(f.read(size))
        self.tables = []
        for key, kind, cols in [('weight', 'U32', 512), ('scales', 'BF16', 64), ('biases', 'BF16', 64)]:
            info = header['model.embed_tokens.'+key]
            start, end = info['data_offsets']
            dtype = np.dtype('<u4' if kind == 'U32' else '<u2')
            if (info['dtype'] != kind or info['shape'] != [151936, cols]
                    or start < 0 or end-start != 151936*cols*dtype.itemsize):
                raise ValueError('Unexpected Qwen3 input table')
            self.tables.append(np.memmap(file, dtype=dtype, mode='r', offset=8+size+start,
                                         shape=(151936, cols)))

    def __call__(self, ids):
        idx = np.asarray(ids)
        w, s, b = (mx.array(t[idx]) for t in self.tables)
        return mx.dequantize(w, s.view(mx.bfloat16), b.view(mx.bfloat16), group_size=64, bits=4)
