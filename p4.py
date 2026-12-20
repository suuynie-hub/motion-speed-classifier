from p3 import model,torch,np,dataset,csv
from p2 import labels
def predict(split='test'):
    d=torch.load('best.pt',map_location='cpu',weights_only=True)
    m=model(d['mode'])
    m.load_state_dict(d['state'])
    x,y,ids=dataset(d['mode'],split)
    p=m(torch.tensor(x)).softmax(1).detach().numpy()
    cm=np.zeros((3,3),int)
    np.add.at(cm,(y,p.argmax(1)),1)
    print(d['mode'],cm,np.trace(cm)/cm.sum())
    with open(split+'_predictions.csv','w') as out:
        w=csv.writer(out)
        w.writerow(['source','start','truth','prediction','confidence'])
        for (f,t),k,r in zip(ids,y,p):
            w.writerow([f,t,labels[k],labels[r.argmax()],r.max()])
    return ids,y,p
if __name__=='__main__':predict()
