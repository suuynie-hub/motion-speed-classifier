import csv,numpy as np
from pathlib import Path
labels=['reach','waist','low']
def dataset(mode,split):
    members={r['member'] for r in csv.DictReader(open('labels.csv')) if r['split']==split}
    X,Y,ids=[],[],[]
    for f in sorted(Path('cache').glob('*.npz')):
        member,label,i=f.stem.split('_')
        if member not in members:continue
        a=np.load(f)[mode]
        for t in range(0,len(a)-29,5):
            X.append(a[t:t+30].reshape(30,-1))
            Y.append(labels.index(label))
            ids.append((f.stem,t))
    return np.array(X),np.array(Y),ids
if __name__=='__main__':
    for s in ['train','val','test']:
        x,y,ids=dataset('base',s)
        print(s,x.shape,np.bincount(y))
