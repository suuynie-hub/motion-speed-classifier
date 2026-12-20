from ai_edge_litert.interpreter import Interpreter
import csv,cv2,numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def extract(r):
    m=Interpreter(model_path='../pose_landmark_full.tflite',num_threads=1)
    m.allocate_tensors()
    ids=[o['index'] for o in m.get_output_details()]
    cap=cv2.VideoCapture('../focus/'+r['id']+'.mp4')
    for key in ['reach','waist','low']:
        for i,t in enumerate(map(float,r[key].split())):
            seq=[]
            cap.set(1,round((t-1)*cap.get(5)))
            for _ in range(60):
                ok,b=cap.read()
                assert ok
                h,w=b.shape[:2]
                pad=(h-w)//2
                rgb=cv2.copyMakeBorder(b[:,:,::-1],0,0,pad,h-w-pad,cv2.BORDER_CONSTANT)
                x=cv2.resize(rgb,(256,256))
                m.set_tensor(m.get_input_details()[0]['index'],x[None].astype('float32')/255)
                m.invoke()
                xyz=m.get_tensor(ids[4]).reshape(-1,3)[:33]
                xyz[:,1]*=-1
                vis=1/(1+np.exp(-m.get_tensor(ids[0]).reshape(-1,5)[:33,3]))
                seq.append(np.c_[xyz,vis*m.get_tensor(ids[1]).item()])
            np.savez_compressed('data/%s_%s_%d.npz'%(r['member'],key,i),raw=seq)
    cap.release()
if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as p:list(p.map(extract,csv.DictReader(open('labels.csv'))))
