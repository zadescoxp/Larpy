"""Local, guarded macOS comparison using Larpy's exact chat transport."""
import datetime
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

from larpy.runtime import PROFILES, Runtime
from larpy.tuning import recommendation

OUT = Path(__file__).resolve().parent
MODEL = sys.argv[1]
NAME = MODEL.replace(':','-') + (sys.argv[2] if len(sys.argv)>2 else '')
PROFILES["Ollama defaults"] = {}
for gpu in [0,16]:
    PROFILES["gpu"+str(gpu)] = dict(PROFILES["Low memory"],num_gpu=gpu, use_mmap=True)
ORDER = (sys.argv[3:] or ["Low memory", "Ollama defaults", "Balanced"])
PROMPTS = ["Explain how a CPU cache works in detail with examples.",
           "Write a detailed Python tutorial on sorting a list.",
           "Summarize the trend in this workload log in detail.\n" + "\n".join(
               f"Batch {i}: {1024+i*4} tokens in {10+i} seconds." for i in range(16))]
PROBES = [
    ("Return only the integer printed by this Python snippet.\n"
     "xs = [2, 5, 4, 7, 3]\n"
     "print(sum(i * x for i, x in enumerate(xs) if x % 2))", "38"),
    ("A request starts at 10:12:45 and finishes at 10:14:15. It generated 1080 tokens. "
     "Return only its average tokens per second as an integer.", "12"),
    ("Give only Python code for an iterative function reverse(head) that reverses "
     "a singly linked list in place. Each node has a .next field. Handle an empty "
     "list and return the new head. Use O(1) extra space.", None),
]
os.environ["OLLAMA_NUM_PARALLEL"]="1"
os.environ.pop("OLLAMA_CONTEXT_LENGTH",None)
engine = Runtime()
# Force a private local server on a free port and leave the user's own runners alone.
import socket
with socket.socket() as unused:
    unused.bind(("127.0.0.1", 0))
    engine.port = unused.getsockname()[1]
done = threading.Event()
report = {"model":MODEL, "started":datetime.datetime.now().astimezone().isoformat(),
          "profiles":[], "checks":[], "temperature":0, "seed":42}
history = []

def snapshot():
    s = subprocess.check_output(['/usr/sbin/sysctl','vm.swapusage','kern.memorystatus_vm_pressure_level'],text=True,timeout=4)
    value,unit = re.search(r'used\s*=\s*([0-9.]+)([KMGT])',s).groups()
    return dict(pressure=int(s.split()[-1]), swap_MiB=round(float(value)*1024**('KMGT'.index(unit)-1),2),
                free_disk_GiB=round(shutil.disk_usage(Path.home()).free/2**30,2))

def save():
    report["peak_pressure"] = max(r["pressure"] for r in history)
    report["peak_swap_MiB"] = max(r["swap_MiB"] for r in history)
    report["last"] = history[-1]
    report["sample_count"] = len(history)
    (OUT/(NAME+'.json')).write_text(json.dumps(report,indent=2)+'\n')

def monitor():
    warnings=0
    while not done.wait(.30):
        try:
            s=snapshot()
            history.append(s)
            warnings = warnings+1 if s['pressure']>1 else 0
            if s['pressure']>=4 or warnings>=1 or s['swap_MiB']-history[0]['swap_MiB']>=160 or s['free_disk_GiB']<6:
                raise RuntimeError(str(s))
        except Exception as exc:
            report['stopped']=str(exc)
            print('Stopping on system guard:',exc,flush=True)
            engine.cancel()
            if engine.process and engine.process.poll() is None: engine.process.terminate()
            return

def unload():
    conn=http.client.HTTPConnection('127.0.0.1',engine.port,timeout=20)
    try:
        conn.request("POST","/api/generate",json.dumps(dict(model=MODEL,keep_alive=0,stream=False)),
                     {"Content-Type":"application/json"})
        res=conn.getresponse()
        body=json.loads(res.read())
        if res.status!=200: raise RuntimeError(body)
        for _ in range(60):
            if not engine._get("ps")["models"]: return
            time.sleep(.25)
        raise RuntimeError("Model still loaded")
    finally:
        conn.close()

def generate(prompt,limit):
    pieces=[]
    result=engine._generate(MODEL,[dict(role='user',content=prompt)],profile,
                            lambda event: pieces.append(event["text"]),caps,limit,True)
    if not result['tps'] or result['first'] is None: raise RuntimeError('Missing visible output')
    print(profile, result['tokens'], 'tokens',result['tps'],'tok/s',result['first'],'s first',flush=True)
    return dict(prompt=prompt,text=''.join(pieces),**result)

report['before']=snapshot()
history.append(report['before'])
print(MODEL,report['before'],flush=True)
if history[0]['pressure']!=1 or history[0]['free_disk_GiB']<6: sys.exit('Low headroom')
thread=threading.Thread(target=monitor,daemon=True)
thread.start()
try:
    caps=engine.verify(MODEL)
    assert engine.process is not None
    tag=next(m for m in engine._get('tags')['models'] if m['name']==MODEL)
    report.update(ollama=engine._get('version'),digest=tag['digest'],download_bytes=tag['size'],
                  details=tag.get('details'),capabilities=caps)
    print(tag['name'],tag.get('details'),caps,flush=True)
    for profile in ORDER:
        if engine.cancelled.is_set(): raise InterruptedError()
        row=dict(measured=profile,options=PROFILES[profile],runs=[])
        report['profiles'].append(row)
        start=len(history)
        row['warmup']=generate("Count from one to ten.",4)
        loaded=next(m for m in engine._get("ps")["models"] if m["name"]==MODEL)
        row.update({k:loaded.get(k) for k in ['size','size_vram','context_length']})
        print('Loaded',row['size'],'bytes, GPU',row['size_vram'],'context',row['context_length'],flush=True)
        for prompt in PROMPTS:
            row['runs'].append(generate(prompt,64))
        for key in ['tps','first','prefill']:
            row[key]=statistics.median(r[key] for r in row['runs'])
        row['peak_swap_MiB']=max(s['swap_MiB'] for s in history[max(0,start-1):])
        print('Median',profile,row['tps'],row['first'],history[-1],flush=True)
        save()
        if profile==ORDER[-1]:
            for prompt,expected in PROBES:
                check=generate(prompt,256)
                if expected is not None:
                    check.update(expected=expected,exact_match=check['text'].strip()==expected)
                print('Probe',check['text'][:360],flush=True)
                report['checks'].append(check)
                save()
        unload()
        time.sleep(2)
    if {'Low memory','Balanced'}<=set(ORDER):
        report['recommended']=recommendation(report['profiles'])
    report['unloaded']=not engine._get('ps')['models']
except BaseException as exc:
    report['error']=repr(exc)
    raise
finally:
    engine.close()
    done.set()
    thread.join()
    history.append(snapshot())
    save()
    print(NAME,report.get('recommended'),report['last'],flush=True)
