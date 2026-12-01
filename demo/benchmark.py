"""HTTP sequential load test; no model settings changed. Python stdlib only."""
import argparse,csv,json,statistics,time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen,Request

p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--count',type=int,default=100);p.add_argument('--dataset',default='bbbc038',choices=['bbbc038','monuseg','nuinsseg']);p.add_argument('--output',type=Path,default=Path('demo_benchmark.csv'));a=p.parse_args()
if a.count<1:p.error('count must be positive')
base=a.url.rstrip('/')
def api(path,method='GET'):
    with urlopen(Request(base+path,method=method),timeout=30) as f:return json.load(f)
if not api('/api/status')['ready']:raise SystemExit('Server is not ready')
items=[s for s in api('/api/samples') if s['dataset']==a.dataset]
if not items:raise SystemExit('No sample images')
rows=[]
with a.output.open('x',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['sample','server_ms','client_ms','classical_ms','unet_ms','maskrcnn_ms','sam3_ms']);w.writeheader()
    for i in range(a.count):
        sample=items[i%len(items)]['key'];start=time.perf_counter();key=api('/api/jobs?'+urlencode({'sample':sample}),'POST')['id'];deadline=start+300
        while time.perf_counter()<deadline:
            s=api('/api/jobs/'+key)
            if s['state'] in ('done','partial','error') and s['elapsed_ms'] is not None:break
            time.sleep(.1)
        else:raise RuntimeError('Job timed out')
        if s['state']!='done':raise RuntimeError(json.dumps(s,ensure_ascii=False))
        row={'sample':sample,'server_ms':s['elapsed_ms'],'client_ms':round((time.perf_counter()-start)*1000,2)}
        row.update({m+'_ms':v['result']['inference_ms'] for m,v in s['models'].items()});w.writerow(row);f.flush();rows.append(row);print(f'{i+1}/{a.count} {row["server_ms"]:.2f} ms',flush=True)
values=[r['server_ms'] for r in rows];print(f'PASS n={len(rows)} mean={statistics.mean(values):.2f} ms median={statistics.median(values):.2f} ms max={max(values):.2f} ms; {a.output}')
