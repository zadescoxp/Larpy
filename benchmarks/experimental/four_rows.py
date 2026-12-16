"""Benchmark-only four-row variant of Larpy's Qwen3 projection kernel."""
import mlx.core as mx

# MIT License
#
# Copyright © 2023 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# MLX's affine_qmv_fast (MIT, Apple Inc.) with M input vectors per weight read.
# The order of the float operations is part of the contract. Each lane sums 16
# products, applies that group's scale and bias, then joins one simd_sum.
_rows = mx.fast.metal_kernel(
    name="larpy_qwen8_four_rows",
    input_names=["w", "scales", "biases", "x"],
    output_names=["y"],
    source="""
    const int K = x_shape[1], N = w_shape[0], wr = K/2, gr = K/64;
    uint lid = thread_index_in_simdgroup;
    int out = threadgroup_position_in_grid.y*8 + simdgroup_index_in_threadgroup*4;
    const device uchar* ws = (const device uchar*)w + out*wr + lid*8;
    const device T* sl = scales + out*gr + lid/4;
    const device T* bl = biases + out*gr + lid/4;
    const device T* xs = x + lid*16;
    float res[M][4];
    for (int m=0; m<M; m++) for (int r=0; r<4; r++) res[m][r] = 0;
    for (int k=0; k<K; k+=512) {

        ushort4 packed[4];
        float acc[M][4] = {};
        float sum[M] = {};
        for (int r=0; r<4; r++)
            packed[r] = *((const device ushort4*)(ws + r*wr));
        for (int i=0; i<4; i++) {
            for (int m=0; m<M; m++) {
                const device T* p = xs + m*K + i*4;
                float x0 = p[0], x1 = p[1], x2 = p[2], x3 = p[3];
                sum[m] += x0+x1+x2+x3;
                for (int r=0; r<4; r++) {
                    ushort q = packed[r][i];
                    half c0=q&15, c1=(q>>4)&15, c2=(q>>8)&15, c3=q>>12;
                    acc[m][r] += (x0*float(c0)+x1*float(c1)+x2*float(c2)+x3*float(c3));
                }
            }
        }
        for (int r=0; r<4; r++) {
            float s=sl[r*gr], b=bl[r*gr];
            for (int m=0; m<M; m++) res[m][r] += s*acc[m][r] + sum[m]*b;
        }
        ws += 256; sl += 8; bl += 8; xs += 512;
    }
    for (int m=0; m<M; m++) for (int r=0; r<4; r++) {
        float v = simd_sum(res[m][r]);
        if (lid == 0) y[m*N + out + r] = T(v);
    }
    """,
)


def project(layer, x):
    """Accumulate four output rows while streaming four activations at a time."""
    n = x.shape[1]
    if n == 1:
        return mx.quantized_matmul(x, layer.weight, layer.scales, layer.biases,
                                   group_size=64, bits=4)
    if (not 2 <= n <= 4 or x.shape[0] != 1 or x.shape[2] != layer.weight.shape[1] * 8
            or x.dtype != layer.scales.dtype):
        raise ValueError("Invalid verification shape")
    rows = layer.weight.shape[0]
    return _rows(inputs=[layer.weight, layer.scales, layer.biases, x[0]],
                 template=[("M", n), ("T", x.dtype)],
                 grid=(64, rows // 8, 1), threadgroup=(64, 1, 1),
                 output_shapes=[(1, n, rows)], output_dtypes=[x.dtype])[0]
