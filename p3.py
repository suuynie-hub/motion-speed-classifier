import torch,numpy as np,copy,csv
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from p2 import dataset
torch.set_num_threads(1)
def model(mode):
    return nn.Sequential(nn.Flatten(),nn.Linear(30*(36 if mode=='arm' else 99),128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,3))
if __name__=='__main__':
    with open('history.csv','w') as fp:
        writer=csv.writer(fp)
        writer.writerow(['mode','epoch','loss','train','val','reach','waist','low'])
        candidates=[]
        for mode in ['base','clean','arm']:
            torch.manual_seed(42)
            x,y,_=dataset(mode,'train')
            v,w,_=dataset(mode,'val')
            loader=DataLoader(TensorDataset(torch.tensor(x),torch.tensor(y)),batch_size=16,shuffle=True)
            m=model(mode)
            opt=torch.optim.Adam(m.parameters(),lr=.001)
            best=-1
            for epoch in range(1,31):
                for a,b in loader:
                    loss=nn.functional.cross_entropy(m(a),b)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    logits=m(torch.tensor(x))
                    pred=m(torch.tensor(v)).argmax(1).numpy()
                    score=(pred==w).mean()
                    row=[mode,epoch,nn.functional.cross_entropy(logits,torch.tensor(y)).item(),(logits.argmax(1).numpy()==y).mean(),score,*[(pred[w==i]==i).mean() for i in range(3)]]
                    writer.writerow(row)
                    if score>best:
                        best=score
                        state=copy.deepcopy(m.state_dict())
                        record=row
            print(record)
            candidates.append((best,mode,state))
        best,mode,state=max(candidates,key=lambda c:c[0])
        torch.save(dict(mode=mode,state=state),'best.pt')
