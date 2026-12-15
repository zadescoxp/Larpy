import os, sys, json, time, subprocess, statistics, re, threading, hashlib
from pathlib import Path
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from larpy.runtime import Runtime, PROFILES
os.environ["HF_HUB_OFFLINE"]="1"
def mem():
    info=subprocess.check_output(['/usr/sbin/sysctl','vm.swapusage','kern.memorystatus_vm_pressure_level'],text=True,timeout=4)
    val,unit=re.search(r'used\s*=\s*([0-9.]+)([KMGT])',info).groups()
    return int(info.split()[-1]),float(val)*1024**('KMGT'.index(unit)-1)
prompts=['Write a detailed essay on how access to electricity changed the daily lives of families and workers in cities.', 'Write a detailed essay explaining how ocean currents influence the climate of coastal communities around the world.', 'Write a detailed essay about the history of computing, starting with the earliest mechanical calculators.']
def bench(size,kind,idx):
    engine=Runtime()
    model_id=f"mlx-community/Qwen3.5-{size}B-MLX-4bit"
    caps=engine.verify(model_id)
    path=caps['mlx_path']
    if kind=='direct':
        from mlx_lm import load,stream_generate
        model,tok=load(path,tokenizer_config=dict(trust_remote_code=False,local_files_only=True),trust_remote_code=False)
    def run(prompt,cap):
        msgs=[dict(role="user",content=prompt)]
        texts=[]
        start=time.monotonic()
        if kind=='direct':
            ids=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True,enable_thinking=False)
            first=None
            for part in stream_generate(model,tok,prompt=ids,max_tokens=cap):
                if part.text and first is None: first=time.monotonic()-start
                texts.append(part.text)
            stats=dict(tps=round(part.generation_tps,2),tokens=part.generation_tokens,first=round(first,3),prompt_tokens=len(ids))
        else:
            stats=engine._generate(model_id,msgs,"Balanced",lambda e:texts.append(e["text"]),caps,cap,True)
        return dict(stats,sha256=hashlib.sha256(''.join(texts).encode()).hexdigest(),wall=round(time.monotonic()-start,4))
    try:
        run('Write about water in detail.',8)
        trials=[run(prompts[idx],128) for _ in range(2)]
        assert all(t['tokens']==128 for t in trials)
        print(json.dumps(dict(size=size,mode=kind,round=idx+1,trials=trials,mean=round(statistics.mean(t['tps'] for t in trials),3))),flush=True)
    finally: engine.close()
if len(sys.argv)>1:
    bench(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
else:
    before=mem()
    print('Before',before,flush=True)
    if before[0]!=1: sys.exit('pressure warning')
    rows=[]
    target=folder.parents[1]/'benchmarks/m4-air/qwen35-comparison.json'
    for size in (2,4):
        for idx in range(3):
            for kind in (['direct','larpy'] if idx%2==0 else ['larpy','direct']):
                p=subprocess.Popen([sys.executable,__file__,str(size),kind,str(idx)],stdout=subprocess.PIPE,text=True,start_new_session=True)
                try:
                    while p.poll() is None:
                        pressure,swap=mem()
                        if pressure!=1 or swap>before[1]+192:
                            sys.exit('Stopped at memory guard')
                        time.sleep(.45)
                    if p.returncode:sys.exit('run failed')
                    row=json.loads(p.stdout.read().strip().splitlines()[-1])
                    rows.append(row)
                    print(size,kind,idx+1,row['mean'],[t['prompt_tokens'] for t in row['trials']],flush=True)
                    target.write_text(json.dumps(dict(device="M4 MacBook Air 16 GiB",prompts=prompts,description="One discarded warmup per process, two 128-token greedy generations per round, thinking disabled. MLX-LM generation_tps. No speculative decoding.",rows=rows),indent=2)+'\n')
                finally:
                    if p.poll() is None:os.killpg(p.pid,15)
        for kind in ('direct','larpy'):
            print(size,kind,statistics.median(r['mean'] for r in rows if r['mode']==kind and r['size']==size),flush=True)
    print('After',mem())
