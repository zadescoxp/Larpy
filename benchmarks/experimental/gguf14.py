import json,struct
from pathlib import Path
d=Path.home()/'.ollama/models'
manifest=json.loads((d/'manifests/registry.ollama.ai/library/qwen2.5-coder/14b').read_text())
file=d/'blobs'/manifest['layers'][0]['digest'].replace(':','-')
f=file.open('rb')
def unpack(fmt):
    st=struct.Struct('<'+fmt)
    return st.unpack(f.read(st.size))[0]
def string():
    return f.read(unpack('Q')).decode('utf8')
def read(t):
    if t==8: return string()
    if t==9:
        kind=unpack('I')
        return [read(kind) for _ in range(unpack('Q'))]
    return unpack('BbHhIif?xxQqd'[t])
assert f.read(4)==b'GGUF' and unpack('I')==3
n,kv=unpack('Q'),unpack('Q')
meta={string():read(unpack('I')) for _ in range(kv)}
weights={}
for _ in range(n):
    key=string()
    shape=tuple(unpack("Q") for _ in range(unpack("I")))[::-1]
    weights[key]=(shape,unpack('I'),unpack("Q"))
start=(f.tell()+31)//32*32
if __name__=='__main__':
    from collections import Counter
    print(Counter(k for s,k,o in weights.values()))
    for k,v in meta.items():print(k,str(v)[:80])
    for k in list(weights)[:19]:print(k,weights[k])
