import datetime, http.client,json,socket,statistics,subprocess,threading,time
from pathlib import Path
from tasks import snapshot,PROMPTS,PROBES
folder=Path(__file__).resolve().parent
base=Path.home()/'.ollama/models'
manifest=json.loads((base/'manifests/registry.ollama.ai/library/qwen2.5-coder/14b').read_text())
blob=base/'blobs'/manifest['layers'][0]['digest'].replace(':','-')
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
history=[snapshot()]
print(history[0],flush=True)
if history[0]['pressure']!=1 or history[0]['free_disk_GiB']<6: raise RuntimeError("Low headroom")
stop=threading.Event()
args=['--device','none','-ngl','0','-t','4','-np','1','--no-kv-offload','--no-op-offload','-c','2048','-b','128','-ub','128','--no-repack','--load-mode','mmap','--lazy-mode','on','--no-warmup','--no-webui']
row=dict(measured='CPU llama.cpp',runs=[],args=args)
report=dict(model="qwen2.5-coder:14b",started=datetime.datetime.now().astimezone().isoformat(),
            backend="Ollama bundled llama-server with memory mapping, CPU only",profiles=[row],checks=[],
            before=history[0],temperature=0,seed=42)
def save():
    report.update(last=history[-1],peak_pressure=max(s['pressure'] for s in history),
                  peak_swap_MiB=max(s['swap_MiB'] for s in history),sample_count=len(history))
    (folder/'qwen2.5-coder-14b-direct.json').write_text(json.dumps(report,indent=2)+'\n')
def watch():
    while not stop.wait(.35):
        try:
            s=snapshot()
            history.append(s)
            if s['pressure']!=1 or s['free_disk_GiB']<6 or s['swap_MiB']-history[0]['swap_MiB']>160:
                raise RuntimeError(str(s))
        except Exception as exc:
            report['stopped']=str(exc)
            print('Guard stopped run:',exc,flush=True)
            proc.terminate()
            return
def run(prompt,n):
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=160)
    payload=dict(messages=[dict(role='user',content=prompt)],max_tokens=n,temperature=0,seed=42,stream=True,cache_prompt=False)
    started=time.monotonic()
    conn.request("POST","/v1/chat/completions",json.dumps(payload),{"Content-Type":"application/json"})
    res=conn.getresponse()
    if res.status!=200: raise RuntimeError(res.read()[:300])
    stats=dict(prompt=prompt,text='')
    for line in res:
        if not line.startswith(b'data: ') or line.strip().endswith(b'[DONE]'): continue
        event=json.loads(line[6:])
        if event.get("timings"): stats["timings"]=event["timings"]
        for choice in event.get("choices",[]):
            part=choice["delta"].get("content")
            if part:
                stats.setdefault('first',round(time.monotonic()-started,3))
                stats['text']+=part
            if choice.get("finish_reason"): stats['truncated']=choice["finish_reason"]=="length"
    conn.close()
    stats['seconds']=round(time.monotonic()-started,3)
    t=stats['timings']
    stats.update(tps=round(t['predicted_per_second'],2),tokens=t["predicted_n"],prefill=round(t['prompt_per_second'],2))
    print(stats['tps'],stats['first'],stats['tokens'],repr(stats['text'][:140]),history[-1],flush=True)
    return stats
log=(folder/'llama.log').open('w')
proc=subprocess.Popen(['/Applications/Ollama.app/Contents/Resources/llama-server','--host','127.0.0.1','--port',str(port),'-m',str(blob),*args],stdout=log,stderr=subprocess.STDOUT)
thread=threading.Thread(target=watch,daemon=True)
thread.start()
try:
    for _ in range(240):
        if proc.poll() is not None: raise RuntimeError('llama-server exited')
        try:
            conn=http.client.HTTPConnection("127.0.0.1",port,timeout=1)
            conn.request('GET','/health')
            resp=conn.getresponse()
            conn.close()
            if resp.status==200:break
        except OSError: pass
        time.sleep(.25)
    else: raise RuntimeError("llama-server failed to load")
    row['warmup']=run('Count from one to ten.',4)
    save()
    for prompt in PROMPTS:
        row['runs'].append(run(prompt,64))
        save()
    for k in ('tps','first','prefill'):
        row[k]=statistics.median(r[k] for r in row['runs'])
    save()
    for prompt,expected in PROBES:
        check=run(prompt,256)
        if expected is not None: check.update(expected=expected,exact_match=check['text'].strip()==expected)
        report['checks'].append(check)
        save()
finally:
    if proc.poll() is None: proc.terminate()
    try: proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    stop.set()
    thread.join()
    history.append(snapshot())
    report["unloaded"]=proc.poll() is not None
    save()
    print(history[-1])
