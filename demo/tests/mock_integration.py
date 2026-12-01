import tempfile, shutil, os, sys, time, json, io
from pathlib import Path
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient
source=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);shutil.copytree(source,root/'demo',ignore=shutil.ignore_patterns('__pycache__','tests'));(root/'splits').mkdir()
 for split in ['test','val']:(root/'splits'/f'{split}.txt').write_text('sample\n')
 for dataset in ['stage1_train','monuseg_test','nuinsseg']:
  base=root/'data'/dataset;d=base/'sample';(d/'images').mkdir(parents=True);(d/'masks').mkdir();(base/'image_ids.txt').write_text('sample\n')
  a=np.zeros((48,64,3),np.uint8);a[8:19,8:20]=200;Image.fromarray(a).save(d/'images'/'sample.png');Image.fromarray((a[:,:,0]>0).astype(np.uint8)*255).save(d/'masks'/'1.png')
 (root/'evaluate_extension_baselines.py').write_text('''import numpy as np\nimport time\ndef build_predictor(name,*args):\n def predict(image):\n  time.sleep(.02)\n  m=image[:,:,0]>0\n  if name=='sam3': return np.zeros_like(m),0,None,[]\n  if name=='unet': return m,int(m.any()),None,None\n  return m,int(m.any()),None,[m] if m.any() else []\n return predict,None,None,0,{}\n''')
 os.environ['NUCELL_BASE_PYTHON']=sys.executable;os.environ['NUCELL_SAM_PYTHON']=sys.executable
 sys.path.insert(0,str(root/'demo'));from app import app
 def wait(c,key):
  for _ in range(200):
   s=c.get('/api/jobs/'+key).json()
   if s['state'] in ('done','partial','error') and s['elapsed_ms'] is not None:return s
   time.sleep(.05)
  raise RuntimeError('timeout')
 with TestClient(app) as c:
  assert c.get('/').status_code==200;assert c.get('/api/status').json()['ready'];assert len(c.get('/api/samples').json())==3
  key=c.post('/api/jobs',params={'sample':'bbbc038:sample'}).json()['id'];s=wait(c,key);assert s['state']=='done',s
  assert s['models']['unet']['result']['metrics']['dice']==1;assert s['models']['sam3']['result']['count']==0;assert s['models']['sam3']['result']['features']['area_px2'] is None
  for model in s['models']:
   for f in ['mask.png','overlay.png','instances.png','instances.csv','instances.npz','result.json']:assert c.get(f'/api/jobs/{key}/files/{model}/{f}').status_code==200
  assert c.get(f'/api/jobs/{key}/files/ground_truth.png').status_code==200
  assert c.get(f'/api/jobs/{key}/files/unet/worker.py').status_code==404
  assert c.post('/api/jobs?models=bad').status_code==400
  key2=c.post('/api/jobs',params={'models':'unet'},content=(root/'data/stage1_train/sample/images/sample.png').read_bytes(),headers={'Content-Type':'application/octet-stream'}).json()['id'];s=wait(c,key2);assert s['state']=='done' and s['models']['unet']['result']['metrics'] is None
  key3=c.post('/api/jobs',content=b'bad',headers={'Content-Type':'application/octet-stream'}).json()['id'];assert wait(c,key3)['state']=='error'
  key4=c.post('/api/jobs',params={'sample':'nuinsseg:sample'}).json()['id'];assert wait(c,key4)['state']=='done'
  print('PASS: persistent worker IPC, all four outputs, GT metrics, zero predictions, upload, invalid image recovery, repeat, downloads, path allowlist')
