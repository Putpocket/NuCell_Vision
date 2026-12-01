"""Local NuCell demo API. The web process never imports torch."""
import asyncio
import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
MODELS=('classical','unet','maskrcnn','sam3')
DATASETS={'bbbc038':'stage1_train','monuseg':'monuseg_test','nuinsseg':'nuinsseg'}
LIMIT=20*1024*1024; KEEP=10; QUEUE_LIMIT=3
BASE=os.environ.get('NUCELL_BASE_PYTHON','/root/nucell-vision/.venv/bin/python')
SAM=os.environ.get('NUCELL_SAM_PYTHON',str(ROOT/'.venv-sam3/bin/python'))
CAL=Path(os.environ.get('NUCELL_SAM_CALIBRATION',str(ROOT/'results/extensions/sam3_calibration_20261130_104223/selected.json')))

class Worker:
    def __init__(self, python, role, warmup):
        self.lock=threading.Lock();self.messages=queue.Queue();self.role=role
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
        self.proc=subprocess.Popen([python,'-u',str(HERE/'worker.py'),'--role',role,'--calibration',str(CAL),'--warmup',str(warmup)],cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        def read():
            try:
                for line in self.proc.stdout:
                    if line.startswith('@@JSON@@'): self.messages.put(json.loads(line[8:]))
                    else: print(f'[{role}] {line.rstrip()}',flush=True)
            finally: self.messages.put(None)
        threading.Thread(target=read,daemon=True).start()
    def receive(self,timeout=180):
        try: result=self.messages.get(timeout=timeout)
        except queue.Empty:
            self.close();raise RuntimeError(f'{self.role}: worker timeout')
        if result is None: raise RuntimeError(f'{self.role}: worker exited')
        if not result.get('ok'):
            if result.get('fatal'): self.close()
            raise RuntimeError(result.get('error','Worker error'))
        return result
    def ready(self): return self.receive(300)['ready']
    def call(self,**req):
        with self.lock:
            if self.proc.poll() is not None: raise RuntimeError(f'{self.role}: worker not running')
            self.proc.stdin.write(json.dumps(req)+'\n');self.proc.stdin.flush()
            return self.receive()['value']
    def close(self):
        if self.proc.poll() is None:
            with contextlib.suppress(Exception): self.proc.stdin.close()
            try: self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try: self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired: self.proc.kill();self.proc.wait()


def sample_catalog():
    result={}
    for name,folder in DATASETS.items():
        base=ROOT/'data'/folder
        index=ROOT/'splits/test.txt' if name=='bbbc038' else base/'image_ids.txt'
        for id in index.read_text().splitlines():
            if not id or Path(id).name!=id or id in ('.','..'): raise ValueError('Invalid dataset ID')
            d=base/id;images=sorted((d/'images').glob('*.png'))
            if len(images)!=1: raise ValueError(f'Invalid sample {id}')
            result[f'{name}:{id}']=(name,id,images[0],d)
    return result

class Manager:
    def __init__(self):
        self.catalog=sample_catalog();self.jobs={};self.lock=threading.RLock();self.q=queue.Queue(QUEUE_LIMIT)
        self.root=Path(tempfile.mkdtemp(prefix='nucell-demo-'));self.workers={};self.stop=threading.Event();self.pool=ThreadPoolExecutor(max_workers=1);self.thread=None
    def start(self):
        id=(ROOT/'splits/val.txt').read_text().splitlines()[0];warm=next((ROOT/'data/stage1_train'/id/'images').glob('*.png'))
        try:
            for role,python in [('cpu',BASE),('base',BASE),('sam',SAM)]:
                w=Worker(python,role,warm);self.workers[role]=w;print('READY',w.ready(),flush=True)
            self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
        except BaseException: self.close();raise
    def healthy(self): return len(self.workers)==3 and all(w.proc.poll() is None for w in self.workers.values()) and not self.stop.is_set()
    def close(self):
        self.stop.set()
        # Stop workers first to release blocked calls and GPU resources.
        for w in self.workers.values(): w.close()
        if self.thread: self.thread.join(timeout=10)
        self.pool.shutdown(wait=True,cancel_futures=True)
        if not self.thread or not self.thread.is_alive(): shutil.rmtree(self.root,ignore_errors=True)
    def submit(self,models,raw=None,sample=None):
        with self.lock:
            if not self.healthy(): raise HTTPException(503,'Worker가 준비되지 않았습니다. 서버 로그를 확인하세요.')
            if self.q.full(): raise HTTPException(429,'대기열이 가득 찼습니다.')
            completed=[k for k,v in self.jobs.items() if v['state'] in ('done','partial','error')]
            while len(completed)>=KEEP:
                old=completed.pop(0);self.jobs.pop(old);shutil.rmtree(self.root/old,ignore_errors=True)
            key=uuid.uuid4().hex;d=self.root/key;d.mkdir()
            if sample:
                _,_,input_path,gt=self.catalog[sample]
            else:
                input_path=d/'upload.bin';input_path.write_bytes(raw);gt=None
            self.jobs[key]={'id':key,'state':'queued','models':{m:{'state':'queued'} for m in models},'sample':sample,'image':None,'elapsed_ms':None,'error':None}
            self.q.put_nowait((key,str(input_path),str(gt) if gt else None));return key
    def update(self,key,**fields):
        with self.lock: self.jobs[key].update(fields)
    def model_update(self,key,model,**fields):
        with self.lock: self.jobs[key]['models'][model].update(fields)
    def snapshot(self,key):
        with self.lock:
            if key not in self.jobs: raise HTTPException(404,'결과 없음 또는 만료')
            return json.loads(json.dumps(self.jobs[key]))
    def cpu_task(self,key,model,gt,info=None):
        try:
            if info is None:
                self.model_update(key,model,state='inference');info=self.workers['cpu'].call(action='infer',job=str(self.root/key),model=model)
            self.model_update(key,model,state='postprocess')
            data=self.workers['cpu'].call(action='render',job=str(self.root/key),model=model,gt=gt,inference=info)
            # Rows served from result.json rather than duplicated in every polling response.
            data.pop('instances',None);self.model_update(key,model,state='done',result=data)
        except Exception as e: self.model_update(key,model,state='error',error=str(e))
    def run(self):
        while not self.stop.is_set():
            try: key,source,gt=self.q.get(timeout=.3)
            except queue.Empty: continue
            start=time.perf_counter();self.update(key,state='running');futures=[]
            try:
                if not self.healthy(): raise RuntimeError('Worker unavailable')
                info=self.workers['cpu'].call(action='prepare',job=str(self.root/key),input=source,gt=gt)
                self.update(key,image=info);models=self.snapshot(key)['models']
                if 'classical' in models: futures.append(self.pool.submit(self.cpu_task,key,'classical',gt))
                for model in MODELS[1:]:
                    if model not in models: continue
                    if self.stop.is_set(): raise RuntimeError('Server stopping')
                    try:
                        self.model_update(key,model,state='inference')
                        data=self.workers['sam' if model=='sam3' else 'base'].call(action='infer',job=str(self.root/key),model=model)
                        self.model_update(key,model,state='postprocess')
                        futures.append(self.pool.submit(self.cpu_task,key,model,gt,data))
                    except Exception as e: self.model_update(key,model,state='error',error=str(e))
                for f in futures: f.result()
                states=[v['state'] for v in self.snapshot(key)['models'].values()]
                self.update(key,state='done' if all(s=='done' for s in states) else 'partial' if 'done' in states else 'error')
            except Exception as e:
                self.update(key,state='error',error=str(e))
                for m,v in self.snapshot(key)['models'].items():
                    if v['state'] not in ('done','error'): self.model_update(key,m,state='error',error=str(e))
            finally:
                self.update(key,elapsed_ms=round((time.perf_counter()-start)*1000,2));self.q.task_done()

@asynccontextmanager
async def lifespan(app):
    m=Manager();app.state.manager=m
    try:
        await asyncio.to_thread(m.start);yield
    finally: await asyncio.to_thread(m.close)

app=FastAPI(title='NuCell Vision',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
app.mount('/static',StaticFiles(directory=HERE/'static'),name='static')
def manager(): return app.state.manager

@app.get('/')
def home(): return FileResponse(HERE/'static/index.html')

@app.get('/api/status')
def status(): return {'ready':manager().healthy(),'queue':manager().q.qsize()}

@app.get('/api/samples')
def samples(): return [{'key':k,'dataset':v[0],'id':v[1]} for k,v in manager().catalog.items()]

@app.get('/api/sample-image')
def sample_image(key:str):
    if key not in manager().catalog: raise HTTPException(404,'Unknown sample')
    return FileResponse(manager().catalog[key][2],media_type='image/png')

@app.post('/api/jobs',status_code=202)
async def submit(request:Request,models:str='classical,unet,maskrcnn,sam3',sample:str|None=None):
    names=models.split(',')
    if not names or len(set(names))!=len(names) or any(x not in MODELS for x in names): raise HTTPException(400,'Invalid model selection')
    if sample is not None:
        if sample not in manager().catalog: raise HTTPException(404,'Unknown sample')
        raw=None
    else:
        # No multipart or path supplied by client. Bound upload bytes while streaming.
        if request.headers.get('content-type','').split(';')[0]!='application/octet-stream': raise HTTPException(415,'Expected binary image upload')
        raw=bytearray()
        async for chunk in request.stream():
            if len(raw)+len(chunk)>LIMIT: raise HTTPException(413,'Maximum upload: 20 MiB')
            raw.extend(chunk)
        if not raw: raise HTTPException(400,'Empty image')
    key=await asyncio.to_thread(manager().submit,names,raw,sample);return {'id':key}

@app.get('/api/jobs/{key}')
def get_job(key:str): return JSONResponse(manager().snapshot(key),headers={'Cache-Control':'no-store'})

@app.get('/api/jobs/{key}/files/{filename}')
def image_file(key:str,filename:str):
    s=manager().snapshot(key)
    if filename not in ('original.png','ground_truth.png') or not s['image']: raise HTTPException(404,'Not available')
    p=manager().root/key/filename
    if not p.is_file(): raise HTTPException(404,'Not available')
    return FileResponse(p,media_type='image/png')

@app.get('/api/jobs/{key}/files/{model}/{filename}')
def result_file(key:str,model:str,filename:str):
    s=manager().snapshot(key)
    if model not in s['models'] or s['models'][model]['state']!='done' or filename not in ('mask.png','overlay.png','instances.png','instances.csv','instances.npz','result.json'): raise HTTPException(404,'Not available')
    p=manager().root/key/model/filename
    if not p.is_file(): raise HTTPException(404,'Not available')
    return FileResponse(p,filename=filename if filename.endswith(('.csv','.npz')) else None)
