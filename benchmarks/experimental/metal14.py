"""MLX kernels for local little-endian Q4_K and Q6_K matrix products."""
from gguf14 import weights, f, start
import ctypes as ct
import numpy as np
import mlx.core as mx
from gguf import dequantize,GGMLQuantizationType
types={12:(144,),14:(210,)}
def read_rows(key,offset=0,count=None):
    (m,n),kind,pos=weights[key]
    assert n%256==0 and 0<=offset<m
    if count is None: count=m-offset
    assert count>0 and offset+count<=m
    pitch=n//256*types[kind][0]
    f.seek(start+pos+offset*pitch)
    return np.fromfile(f,dtype=np.uint8,count=count*pitch).reshape(count,pitch)

def dequant(key,idx):
    (m,n),kind,pos=weights[key]
    result=np.empty((len(idx),n),np.float32)
    for i,row in enumerate(idx):
        raw=read_rows(key,row,1)
        result[i]=dequantize(raw,GGMLQuantizationType(kind))[0]
    return result

def kernel(kind):
    q4="""
    float delta = float(as_type<half>(ushort(b[0] | (uint(b[1])<<8))));
    float base = float(as_type<half>(ushort(b[2] | (uint(b[3])<<8))));
    for(uint g=0; g<8; g++){
        uint s = g<4 ? b[4+g]&63 : (b[8+g]&15) | ((b[g]>>6)<<4);
        uint z = g<4 ? b[8+g]&63 : (b[8+g]>>4) | ((b[4+g]>>6)<<4);
        uint q = (b[16+(g>>1)*32+lane] >> ((g&1)*4)) & 15;
        acc += float(x[ix+g*32]) * (delta*float(s*q)-base*float(z));
    }
    """
    q6="""
    float delta = float(as_type<half>(ushort(b[208] | (uint(b[209])<<8))));
    for(uint g=0; g<8; g++){
        uint h=g>>2, u=g&3;
        uint lo=(b[h*64+(u&1)*32+lane]>>((u>>1)*4)) & 15;
        uint hi=(b[128+h*32+lane]>>(u*2)) & 3;
        int scale=int(as_type<char>(b[192+2*g+(lane>>4)]));
        int q=int(lo+(hi<<4))-32;
        acc += float(x[ix+g*32]) * (delta*float(q*scale));
    }
    """
    source="""
    uint lane=thread_position_in_grid.x, row=thread_position_in_grid.y, t=thread_position_in_grid.z;
    float acc=0.0f;
    for(uint j=0;j<N/256;j++){
        const device uchar* b = packed+(row*(N/256)+j)*P;
        uint ix=t*N+j*256+lane;
    """ + (q4 if kind==12 else q6) + """
    }
    float total=simd_sum(acc);
    if(lane==0) out[t*M+row]=total;
    """
    return mx.fast.metal_kernel(name="larpy_q"+str(kind),input_names=["x","packed"],output_names=["out"],source=source)

kernels={k:kernel(k) for k in types}
def mul(x,packed,kind):
    n=x.shape[-1]
    m,pitch=packed.shape
    p=types[kind][0]
    assert n%256==0 and pitch==n//256*p
    return kernels[kind](inputs=[x,packed],template=[('M',m),('N',n),('P',p)],
        grid=(32,m,x.size//n),threadgroup=(32,1,1),output_shapes=[(*x.shape[:-1],m)],output_dtypes=[x.dtype])[0]

if __name__=='__main__':
    for key in ['blk.0.attn_q.weight','blk.0.ffn_down.weight','blk.0.attn_v.weight','output.weight']:
        (m,n),kind,pos=weights[key]
        a=np.random.default_rng(5).normal(size=(4,n)).astype('f')
        ref=a@dequant(key,range(23)).T
        value=np.asarray(mul(mx.array(a),mx.array(read_rows(key,0,23)),kind))
        print(key,abs(value-ref).max(),np.max(abs(ref)),flush=True)
        np.testing.assert_allclose(value,ref,atol=0.0001,rtol=0.0001)
