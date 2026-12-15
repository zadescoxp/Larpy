import json, os, statistics, sys, threading, time, datetime
from pathlib import Path
from tasks import snapshot, PROMPTS, PROBES

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from larpy import mlx_worker
from larpy.runtime import PROFILES
start=time.monotonic()
history=[snapshot()]
print(history[0],flush=True)
report=dict(model="qwen2.5-coder:14b",started=datetime.datetime.now().astimezone().isoformat(),
            backend="Experimental MLX Metal Q4_K/Q6_K, transformer layers 0-19 kept in memory, 20-47 streamed",profiles=[],checks=[],
            before=history[0])
def save():
    report.update(last=history[-1],peak_pressure=max(s['pressure'] for s in history),
                  peak_swap_MiB=max(s['swap_MiB'] for s in history),sample_count=len(history))
    (folder/'qwen2.5-coder-14b-metal.json').write_text(json.dumps(report,indent=2)+'\n')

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
from mlx_lm.models import qwen2
from transformers import PreTrainedTokenizerFast
mx.set_cache_limit(48*1024**2)
mx.set_memory_limit(7450*1024**2)


from gguf14 import meta,weights,f,start as data_start
from metal14 import mul,read_rows,dequant
import numpy as np
from tokenizers import Tokenizer,Regex,pre_tokenizers,decoders,models
def tokenizer():
    names=meta['tokenizer.ggml.tokens']
    pairs=[tuple(v.split(' ')) for v in meta['tokenizer.ggml.merges']]
    tk=Tokenizer(models.BPE(vocab={t:i for i,t in enumerate(names)},merges=pairs))
    tk.pre_tokenizer=pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"),behavior='isolated'),
        pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
    tk.decoder=decoders.ByteLevel()
    tk.add_special_tokens(names[151643:151646])
    raw=PreTrainedTokenizerFast(tokenizer_object=tk,eos_token='<|im_end|>',pad_token='<|endoftext|>')
    raw.chat_template=meta['tokenizer.chat_template']
    return TokenizerWrapper(raw,eos_token_ids=[151643,151645])
def vec(key):
    (n,),kind,off=weights[key]
    assert kind==0
    f.seek(data_start+off)
    return mx.array(np.fromfile(f,dtype='<f4',count=n),dtype=mx.float16)
class Input(nn.Module):
    def __call__(self,tokens):
        return mx.array(dequant('token_embd.weight',tokens.reshape(-1).tolist()),dtype=mx.float16).reshape(*tokens.shape,5120)
class Projection(nn.Module):
    def __init__(self,prefix,keep):
        super().__init__()
        self.key=prefix+'.weight'
        self.kind=weights[self.key][1]
        if prefix+'.bias' in weights:
            self.bias=vec(prefix+'.bias')
        if keep:
            self.packed=mx.array(read_rows(self.key))
            mx.eval(self.packed)
    def __call__(self,x):
        if self.key=='output.weight': x=x[:,-1:,:]
        if 'packed' in self:
            y=mul(x,self.packed,self.kind)
        else:
            mx.eval(x)
            y=mul(x,mx.array(read_rows(self.key)),self.kind)
            mx.eval(y)
        if 'bias' in self: y=y+self.bias
        return y
def load():
    args=qwen2.ModelArgs(model_type='qwen2',hidden_size=5120,num_hidden_layers=48,
        intermediate_size=13824,num_attention_heads=40,num_key_value_heads=8,
        rms_norm_eps=1e-6,vocab_size=152064,tie_word_embeddings=False,rope_theta=1e6)
    model=qwen2.Model(args)
    model.model.embed_tokens=Input()
    model.model.norm.weight=vec('output_norm.weight')
    model.lm_head=Projection('output',True)
    for i,layer in enumerate(model.model.layers):
        name=f'blk.{i}.'
        layer.input_layernorm.weight=vec(name+'attn_norm.weight')
        layer.post_attention_layernorm.weight=vec(name+'ffn_norm.weight')
        for attr,key in [('q_proj','attn_q'),('k_proj','attn_k'),('v_proj','attn_v'),('o_proj','attn_output')]:
            setattr(layer.self_attn,attr,Projection(name+key,i<20))
        for attr,key in [('gate_proj','ffn_gate'),('down_proj','ffn_down'),('up_proj','ffn_up')]:
            setattr(layer.mlp,attr,Projection(name+key,i<20))
    model.eval()
    mx.eval(model.parameters())
    print('Loaded bytes',mx.get_active_memory(),flush=True)
    return model
tok=tokenizer()
print('Template length',len(tok.apply_chat_template([dict(role='user',content='Count from one to ten.')],tokenize=True,add_generation_prompt=True)))
model=load()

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
    row["warmup"]=run("Count from one to ten.",6)
    save()
    if not any(w in row['warmup']['text'].lower() for w in ('1','one','sure','here')): raise RuntimeError('Validate output first')
    for prompt in PROMPTS:
        row['runs'].append(run(prompt,12))
    for k in ('tps','first','prefill'):
        row[k]=statistics.median(r[k] for r in row['runs'])
    row['peak']=max(r['peak'] for r in row['runs'])
    save()
for prompt,expected in PROBES:
    check=run(prompt,12 if expected else 144)
    if expected is not None: check.update(expected=expected,exact_match=check['text'].strip()==expected)
    report['checks'].append(check)
    save()
print('Finished',history[-1])
