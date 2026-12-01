"""Persistent inference processes; stdout is a JSON-lines protocol."""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PROTOCOL = sys.stdout
sys.stdout = sys.stderr

import numpy as np
import cv2
from PIL import Image

MAX_PIXELS = 2_000_000
MAX_SIDE = 2048
MAX_INSTANCES = 1500
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def emit(value):
    print('@@JSON@@' + json.dumps(value, allow_nan=False), file=PROTOCOL, flush=True)


def image_read(path):
    with Image.open(path) as source:
        if source.format not in ('PNG', 'JPEG', 'TIFF') or getattr(source, 'n_frames', 1) != 1:
            raise ValueError('PNG, JPEG 또는 단일 페이지 TIFF만 지원합니다.')
        w, h = source.size
        if w*h > MAX_PIXELS or max(w,h) > MAX_SIDE or min(w,h) < 16:
            raise ValueError('이미지는 16px 이상, 최대 2048px/200만 픽셀이어야 합니다.')
        mode = source.mode
        return np.array(source.convert('RGB')), mode


def save_mask(path, union):
    Image.fromarray(union.astype(np.uint8)*255).save(path, compress_level=2)


def masks_from_prediction(prediction):
    union, count, labels, masks = prediction
    if labels is None and masks is None:
        _, labels = cv2.connectedComponents(union.astype(np.uint8), connectivity=8)
    if labels is not None:
        masks = (labels == i for i in np.unique(labels) if i != 0)
    return np.asarray(union, dtype=bool), int(count), masks


def infer(predict, torch, image, output):
    if torch is not None:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = predict(image)
    if torch is not None:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter()-started)*1000
    union, count, masks = masks_from_prediction(result)
    if union.shape != image.shape[:2] or count > MAX_INSTANCES:
        raise ValueError('Unexpected output dimensions or too many instances')
    packed = []
    reconstructed = np.zeros_like(union)
    for mask in masks:
        m = np.asarray(mask, dtype=bool)
        if m.shape != union.shape or not m.any():
            raise ValueError('Invalid instance mask')
        packed.append(np.packbits(m.ravel())); reconstructed |= m
    if len(packed) != count or not np.array_equal(union,reconstructed):
        raise ValueError('Instance count/union mismatch')
    arr = np.stack(packed) if packed else np.empty((0,(union.size+7)//8),np.uint8)
    np.savez(output/'instances.npz', packed=arr, shape=np.array(union.shape))
    return dict(inference_ms=round(elapsed,2), count=count,
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,2) if torch else None,
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,2) if torch else None)


def unpack(path, shape):
    with np.load(path, allow_pickle=False) as data:
        if tuple(data['shape']) != shape:
            raise ValueError('Mask shape mismatch')
        for row in data['packed']:
            yield np.unpackbits(row,count=int(np.prod(shape))).reshape(shape).astype(bool)


def gt_objects(folder, shape):
    from morphometry import objects
    files = sorted((Path(folder)/'masks').glob('*.png'))
    if not files or len(files)>MAX_INSTANCES:
        raise ValueError('Invalid ground truth')
    def masks():
        for p in files:
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is None: raise ValueError(f'Invalid mask: {p.name}')
            yield m > 0
    return objects(masks(), shape)


def render(job, name, gt_folder, inference, prepared=None):
    from morphometry import FEATURES, objects, match
    started=time.perf_counter()
    image=prepared[0] if prepared is not None else image_read(job/'original.png')[0]; shape=image.shape[:2]; out=job/name
    pred, union=objects(unpack(out/'instances.npz',shape),shape)
    if len(pred)!=inference['count']: raise ValueError('Count mismatch')
    save_mask(out/'mask.png',union)
    overlay=image.copy(); overlay[union]=(image[union]*.55+np.array([207,226,90])*.45).astype(np.uint8)
    palette=[(220,234,115),(126,182,239),(239,107,77),(176,217,205),(201,189,242)]
    colored=image.copy(); rows=[]; picks=[]
    # Render overlap explicitly in CSV/NPZ; displayed ID view uses paint order only.
    for i,(box,mask,features) in enumerate(pred,1):
        y0,y1,x0,x1=map(int,box); crop=colored[y0:y1,x0:x1]; c=np.array(palette[(i-1)%len(palette)])
        crop[mask]=(image[y0:y1,x0:x1][mask]*.40+c*.60).astype(np.uint8)
        yy,xx=np.nonzero(mask); cx=int(round(xx.mean()))+x0; cy=int(round(yy.mean()))+y0
        # Pick an actual mask pixel nearest centroid, even for concave objects.
        k=int(np.argmin((xx+x0-cx)**2+(yy+y0-cy)**2)); cx=int(xx[k])+x0; cy=int(yy[k])+y0
        picks.append((i,cx,cy)); rows.append(dict(instance_id=i,x=cx,y=cy,**features))
    for i,cx,cy in picks:
        cv2.putText(colored,str(i),(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,.34,(0,0,0),2,cv2.LINE_AA)
        cv2.putText(colored,str(i),(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,.34,(255,255,255),1,cv2.LINE_AA)
    Image.fromarray(overlay).save(out/'overlay.png',compress_level=2)
    Image.fromarray(colored).save(out/'instances.png',compress_level=2)
    with (out/'instances.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['instance_id','x','y',*FEATURES]);writer.writeheader();writer.writerows(rows)
    result=dict(**inference, coverage_pct=100*int(union.sum())/union.size,
                density_per_mp=len(pred)*1e6/union.size,
                features={k:float(np.mean([r[k] for r in rows])) if rows else None for k in FEATURES},
                instances=rows, metrics=None)
    if gt_folder:
        gt,g=prepared[1] if prepared is not None else gt_objects(gt_folder,shape); inter=int(np.count_nonzero(union & g)); a=int(union.sum()); b=int(g.sum())
        pairs=match(gt,pred,.5); n=len(pairs)
        result['metrics']=dict(gt_count=len(gt),dice=2*inter/(a+b) if a+b else 1.,
            iou=inter/(a+b-inter) if a+b-inter else 1.,instance_f1=2*n/(len(gt)+len(pred)) if len(gt)+len(pred) else 1.,
            matched=n,fp=len(pred)-n,fn=len(gt)-n)
    result['postprocess_ms']=round((time.perf_counter()-started)*1000,2)
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--role',choices=['base','sam','cpu'],required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--warmup',type=Path,required=True);a=p.parse_args()
    cv2.setNumThreads(2)
    from evaluate_extension_baselines import build_predictor
    names={'base':['unet','maskrcnn'],'sam':['sam3'],'cpu':['classical']}[a.role]
    checkpoints={'unet':'unet_v2.pth','maskrcnn':'maskrcnn_v2.pth','sam3':'sam3.pt'}
    predictors={};torch=None
    for name in names:
        start=time.perf_counter(); predict,t,_,_,settings=build_predictor(name,ROOT/'checkpoints'/checkpoints[name] if name!='classical' else None,ROOT/'splits','cpu' if name=='classical' else 'cuda',a.calibration if name=='sam3' else None)
        predictors[name]=predict
        if t is not None: torch=t;torch.cuda.synchronize()
        print(f'{name} loaded in {time.perf_counter()-start:.3f}s',file=sys.stderr,flush=True)
    warm,_=image_read(a.warmup)
    for predict in predictors.values():
        predict(warm)
        if torch: torch.cuda.synchronize()
    emit({'ok':True,'ready':names})
    prepared=None; prepared_job=None
    for line in sys.stdin:
        try:
            req=json.loads(line); job=Path(req['job']); action=req['action']
            if action=='prepare':
                image,mode=image_read(Path(req['input']));Image.fromarray(image).save(job/'original.png',compress_level=2)
                ground=None
                if req.get('gt'):
                    ground=gt_objects(req['gt'],image.shape[:2]);save_mask(job/'ground_truth.png',ground[1])
                prepared=(image,ground);prepared_job=job
                value={'width':image.shape[1],'height':image.shape[0],'source_mode':mode}
            elif action=='infer':
                name=req['model'];image=prepared[0] if prepared_job==job else image_read(job/'original.png')[0];out=job/name;out.mkdir(exist_ok=False)
                value=infer(predictors[name],torch,image,out)
            elif action=='render': value=render(job,req['model'],req.get('gt'),req['inference'],prepared if prepared_job==job else None)
            else: raise ValueError('Invalid action')
            emit({'ok':True,'value':value})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({'ok':False,'error':str(exc),'fatal':bool(torch is not None and isinstance(exc,torch.cuda.OutOfMemoryError))})

if __name__=='__main__': main()
