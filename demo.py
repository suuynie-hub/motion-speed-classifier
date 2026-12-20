"""Render test windows on the corresponding source. Run after p4.py."""
import cv2,numpy as np,csv,subprocess
from pathlib import Path
test=next(r for r in csv.DictReader(open('labels.csv')) if r['split']=='test')
pred=list(csv.DictReader(open('test_predictions.csv')))
cap=cv2.VideoCapture('../focus/'+test['id']+'.mp4')
assert cap.isOpened(),'Provide the M COUNTDOWN test file in ../focus/'
names={'reach':'Arm raise','waist':'Hip sway','low':'Low pose'}
proc=subprocess.Popen([__import__('imageio_ffmpeg').get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1080x854','-r','30','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','../FOCUS.mp4'],stdin=subprocess.PIPE)
def txt(s,y,size,color=(245,245,245),w=2):
    cv2.putText(out,s,(530,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,w,cv2.LINE_AA)
for key in names:
    for idx,t in enumerate(map(float,test[key].split())):
        tag=f'Juun_{key}_{idx}'
        pp=[p for p in pred if p['source']==tag]
        cap.set(1,round((t-1)*cap.get(5)))
        frames=[cap.read()[1] for _ in range(60)]
        for repeat in [1,5]:
            for i,b in enumerate(frames):
                j=max(0,min(6,round((i-15)/5)))
                p=pp[j]
                guess=p['prediction']
                ok=guess==key
                col=(184,230,90) if ok else (115,121,255)
                out=np.full((854,1080,3),(43,26,19),np.uint8)
                out[:,:480]=cv2.resize(b,(480,854))
                txt('Hearts2Hearts   /   FOCUS',84,.93)
                txt('JUUN    M COUNTDOWN    2025.10.23',131,.62,(207,193,174),1)
                txt('REFERENCE',250,.67)
                txt(names[key],318,1.45)
                txt('PREDICTION',425,.67)
                txt(names[guess],497,1.45,col,3)
                txt(('MATCH' if ok else 'ERROR')+'     %.1f%%'%(100*float(p['confidence'])),565,1,col)
                txt('Window %.2f - %.2f s'%(t-1+j/6,t+j/6),704,.79)
                txt('Normal speed' if repeat==1 else 'Replay   /   0.2x',768,.82)
                if i==30 and repeat==1:cv2.imwrite('../'+tag+'.jpg',out)
                for _ in range(repeat):proc.stdin.write(out.tobytes())
proc.stdin.close()
assert proc.wait()==0
