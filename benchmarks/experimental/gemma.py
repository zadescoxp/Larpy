"""Experimental text-only Gemma 4 12B test on this Mac. Reads local Ollama tensors only."""
import json, os, statistics, sys, threading, time, datetime
from pathlib import Path
from tasks import snapshot, PROMPTS, PROBES

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from larpy import mlx_worker
from larpy.runtime import PROFILES
base=Path.home()/'.ollama/models'
manifest=json.loads((base/'manifests/registry.ollama.ai/library/gemma4/12b').read_bytes())
layers={l["name"]:base/"blobs"/l["digest"].replace(":","-") for l in manifest["layers"] if "name" in l}
cfg=json.loads(layers["config.json"].read_bytes())
assert cfg['model_type']=='gemma4_unified' and cfg['text_config']['num_hidden_layers']==48
start=time.monotonic()
history=[snapshot()]
print(history[0],flush=True)
report=dict(model="gemma4:12b",started=datetime.datetime.now().astimezone().isoformat(),
            backend="Experimental text-only MLX, 28 layers kept in memory and 20 streamed from local files with Ollama NVFP4 tensors",profiles=[],checks=[],
            before=history[0])
def save():
    report.update(last=history[-1],peak_pressure=max(s['pressure'] for s in history),
                  peak_swap_MiB=max(s['swap_MiB'] for s in history),sample_count=len(history))
    (folder/'gemma4-12b-final.json').write_text(json.dumps(report,indent=2)+'\n')

def watch():
    while True:
        try:
            s=snapshot()
            history.append(s)
            if s['pressure']!=1 or s['free_disk_GiB']<6 or s['swap_MiB']-history[0]['swap_MiB']>160:
                raise RuntimeError(str(s))
        except Exception as exc:
            print('Guard stopped run:',exc,flush=True)
            report["stopped"]=str(exc)
            save()
            os._exit(1)
        time.sleep(.35)
threading.Thread(target=watch,daemon=True).start()
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import stream_generate
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.models import gemma4
from transformers import PreTrainedTokenizerFast
mx.set_cache_limit(48*1024**2)
mx.set_memory_limit(7450*1024**2)

class Packed(nn.Module):
    def __init__(self,w,scales,global_scale):
        super().__init__()
        self.weight=w
        self.scales=scales
        self.global_scale=global_scale
    def __call__(self,x):
        z=mx.quantized_matmul(x,self.weight,scales=self.scales,mode="nvfp4")
        return z*self.global_scale.astype(z.dtype)

class Embed(Packed):
    def __call__(self,x):
        return mx.dequantize(self.weight[x],self.scales[x],mode='nvfp4',dtype=mx.bfloat16)*self.global_scale.astype(mx.bfloat16)
    def as_linear(self,x):
        return super().__call__(x)

class OnDemand(nn.Module):
    def __init__(self,source,key):
        super().__init__()
        self.source=source
        self.key=key
    def __call__(self,x):
        mx.eval(x)
        q=mx.load(self.source,format="safetensors")
        k=self.key
        op=Packed(q[k],q[k+'.scale'],q[k+'.global_scale'])
        y=op(x)
        mx.eval(y)
        return y

def load_text():
    model=gemma4.Model(gemma4.ModelArgs.from_dict(cfg))
    flat=dict(tree_flatten(model.parameters()))
    expected={k:v.shape for k,v in flat.items()}
    del flat
    packed=[]
    plain=[]
    total=0
    for key,p in layers.items():
        if not key.startswith("model.language_model."): continue
        k=key.replace("model.language_model.","language_model.model.")
        assert k in expected,k
        if ".layers." in key and int(key.split(".layers.")[1].split(".")[0])>=28 and p.stat().st_size>500000:
            expected.pop(k)
            packed.append((k.removesuffix('.weight'),OnDemand(p,key)))
            total+=p.stat().st_size
            continue
        tensors=mx.load(p,format="safetensors")
        mx.eval(tensors)
        w=tensors[key]
        shape=expected.pop(k)
        if key+'.scale' in tensors:
            cls=Embed if key.endswith("embed_tokens.weight") else Packed
            assert w.dtype==mx.uint32 and (w.shape[0],w.shape[1]*8)==shape,(key,w.shape,shape)
            packed.append((k.removesuffix('.weight'),cls(w,tensors[key+'.scale'],tensors[key+'.global_scale'])))
        else:
            assert w.shape==shape,(key,w.shape,shape)
            plain.append((k,w))
        total+=p.stat().st_size
        if (len(plain)+len(packed))%100==0:
            print(key,round(mx.get_active_memory()/1e9,3),'GB',history[-1],flush=True)
            time.sleep(.25)
    assert not expected,list(expected)[:5]
    model.update_modules(tree_unflatten(packed))
    model.load_weights(plain,strict=False)
    model.eval()
    mx.eval(model.parameters())
    print('Loaded',total,'bytes',mx.get_active_memory(),flush=True)
    report['weights_bytes']=total
    return model

raw=PreTrainedTokenizerFast(tokenizer_file=str(layers["tokenizer.json"]),bos_token='<bos>',eos_token='<eos>')
raw.chat_template="{{ bos_token }}<|turn>user\n{{ messages[0]['content'] }}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
tok=TokenizerWrapper(raw,eos_token_ids=cfg['eos_token_id'])
print('Template:',tok.apply_chat_template([{'role':'user','content':'Hello'}],tokenize=True,add_generation_prompt=True,enable_thinking=False))
model=load_text()
report['load_seconds']=round(time.monotonic()-start,3)
def run(prompt,n):
    text=[]
    stats={}
    started=time.monotonic()
    def emit(**event):
        if event.get('text'):
            stats.setdefault('first',round(time.monotonic()-started,3))
            text.append(event['text'])
        if event.get('stats'): stats.update(event['stats'])
    mlx_worker.output=emit
    mlx_worker.generate(dict(messages=[dict(role="user",content=prompt)],options=PROFILES[profile],
                             limit=n,reuse=False),model,tok,mx,stream_generate,0,{})
    stats.update(prompt=prompt,text=''.join(text),seconds=round(time.monotonic()-started,3))
    print(profile,stats['tps'],stats.get('first'),stats['peak'],repr(stats['text'][:160]),flush=True)
    return stats

for profile in ["Low memory"]:
    row=dict(measured=profile,options=PROFILES[profile],runs=[])
    report["profiles"].append(row)
    row["warmup"]=run("Count from one to ten.",8)
    save()
    if not any(w in row['warmup']['text'].lower() for w in ('1','one')): raise RuntimeError('Validate output first')
    for prompt in PROMPTS:
        row['runs'].append(run(prompt,64))
    for k in ('tps','first','prefill'):
        row[k]=statistics.median(r[k] for r in row['runs'])
    row['peak']=max(r['peak'] for r in row['runs'])
    save()
for prompt,expected in PROBES:
    check=run(prompt,256)
    if expected is not None: check.update(expected=expected,exact_match=check['text'].strip()==expected)
    report['checks'].append(check)
    save()
print('Finished',history[-1])
