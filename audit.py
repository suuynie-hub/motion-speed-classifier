"""Recheck the submitted split, motion statistics, and window-level predictions."""
from pathlib import Path
import csv
import numpy as np
from p2 import labels, dataset
rows=list(csv.DictReader(open('labels.csv')))
assert len(rows)==len({r['id'] for r in rows})==len({r['member'] for r in rows})==7
files={f"{r['member']}_{k}_{i}" for r in rows for k in labels for i,_ in enumerate(r[k].split())}
for folder in ('data','cache'):
    assert {f.stem for f in Path(folder).glob('*.npz')}==files
for tag in files:
    raw=np.load(f'data/{tag}.npz')['raw']
    assert raw.shape==(60,33,4) and np.isfinite(raw).all()
for k in labels:
    assert len({r['id'] for r in rows if r['split']=='train' and r[k].strip()})>=5
for split,n in [('train',210),('val',42),('test',35)]:
    x,y,ids=dataset('arm',split)
    assert x.shape==(n,30,36)
    print(split,np.bincount(y))
for mode in ['base','clean']:
    a=np.stack([np.load(f'cache/{f}.npz')[mode][:,15:17] for f,t in dataset(mode,'train')[2] if t==0])
    print(mode,'wrist RMS',np.sqrt(np.mean(np.diff(a,n=2,axis=1)**2)))
pred=list(csv.DictReader(open('test_predictions.csv')))
assert len(pred)==len(ids)
cm=np.zeros((3,3),int)
for (tag,t),target,row in zip(ids,y,pred):
    assert (tag,t,labels[target])==(row['source'],int(row['start']),row['truth'])
    cm[target,labels.index(row['prediction'])]+=1
assert cm.tolist()==[[5,0,2],[5,2,7],[0,0,14]]
for tag,t in ids:
    if t==0:
        group=[r for r in pred if r['source']==tag]
        print(tag,'correct',sum(r['truth']==r['prediction'] for r in group), 'of 7')
print('All checks passed')
