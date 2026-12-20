"""Render test windows on the corresponding source. Run after p4.py."""
import cv2,numpy as np,csv,subprocess
from pathlib import Path
test=next(r for r in csv.DictReader(open('labels.csv')) if r['split']=='test')
pred=list(csv.DictReader(open('test_predictions.csv')))
source=Path('../focus')/(test['id']+'.mp4')
cap=cv2.VideoCapture(str(source)) if source.exists() else None
if cap is not None and not cap.isOpened():
    raise ValueError('Cannot decode the supplied test video')
fps=cap.get(5) if cap is not None else 30
target='../FOCUS.mp4' if cap is not None else '../FOCUS_keypoints.mp4'
names={'reach':'Arm raise','waist':'Hip sway','low':'Low pose'}
proc=subprocess.Popen([__import__('imageio_ffmpeg').get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30','-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',target],stdin=subprocess.PIPE)
# All projections share an orthographic camera and a hip-height reference plane.
edges=[(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),(27,29),(29,31),(27,31),(28,30),(30,32),(28,32),(15,17),(15,19),(17,19),(15,21),(16,18),(16,20),(18,20),(16,22)]
selected=[11,12,13,14,15,16,23,24,25,26,27,28]
ink=(45,38,21); gray=(104,93,79);blue=(202,127,0);red=(42,81,222);aa=cv2.LINE_AA
def text(x,y,s,size=.7,color=ink,w=1):
    cv2.putText(out,s,(x,y),0,size,color,w,aa)
def project(xyz):
    x,y,z=xyz.T
    return np.rint(np.stack([245+339*(.985*x+.174*z),488+339*(-.985*y+.174*(.985*z-.174*x))],1)).astype(int)
def skeleton(left,xyz,color):
    view=out[100:875,left:left+490]
    joints=selected if len(xyz)==12 else list(range(33))
    p=dict(zip(joints,project(xyz)-[0,100]))
    for a,b in edges:
        if a in p and b in p:cv2.line(view,p[a],p[b],color,5 if min(a,b)>10 else 2,aa)
    for a,q in p.items():cv2.circle(view,q,7 if 11<=a<=16 or 23<=a<=28 else 3,color,-1,aa)
out=np.full((1080,1920,3),(249,250,248),np.uint8)
for k,(title,sub,color) in enumerate([('Raw','33 landmarks',gray),('Smoothed','33 landmarks',blue),('Model input','12 joints relative to hips',red)]):
    x=442+k*490
    text(x+23,51,title,1.06,color,3)
    text(x+24,88,sub,.68,gray,1)
    view=out[100:875,x:x+490]
    for i in range(-5,6):
        for a,b in [([i*.2,0,-1],[i*.2,0,1]),([-1,0,i*.2],[1,0,i*.2])]:
            u,v=project(np.array([a,b]))-[0,100]
            cv2.line(view,u,v,(226,230,225),1,aa)
    cv2.line(out,(x,0),(x,883),(217,223,216),2)
text(20,51,'FOCUS  /  JUUN',1.05,ink,3)
text(21,87,'M COUNTDOWN    2025.10.23',.67,gray)
out[886:]=(52,37,21)
for x,s in [(26,'REFERENCE'),(462,'PREDICTION'),(953,'CONFIDENCE'),(1443,'RESULT')]:
    text(x,940,s,.78,(211,202,189),2)
template=out.copy()
for key in names:
    for idx,t in enumerate(map(float,test[key].split())):
        tag=f'Juun_{key}_{idx}'
        pp=[p for p in pred if p['source']==tag]
        assert len(pp)==7 and [int(p['start']) for p in pp]==list(range(0,31,5))
        frames=[None]*60
        if cap is not None:
            cap.set(1,round((t-1)*fps))
            frames=[cap.read()[1] for _ in range(60)]
            assert all(b is not None for b in frames)
        with np.load("cache/"+tag+".npz") as z: tracks=[z[k] for k in ("base","clean","arm")]
        for repeat in [1,5]:
            for i,b in enumerate(frames):
                j=max(0,min(6,round((i-15)/5)))
                p=pp[j]
                guess=p['prediction']
                ok=guess==key
                col=(184,230,90) if ok else (115,121,255)
                out=template.copy()
                if b is not None:
                    out[109:849,12:428]=cv2.resize(b,(416,740),interpolation=cv2.INTER_AREA)
                else:
                    text(25,270,"Keypoints only",1,ink,2)
                    text(25,355,"Reference",.74,gray)
                    text(25,408,names[key],1.1,ink,2)
                    text(25,530,"7 prediction windows",.83,ink,2)
                    for q,r in enumerate(pp):
                        color=(89,135,36) if r['prediction']==key else red
                        cv2.rectangle(out,(25+54*q,565),(73+54*q,611),color,-1)
                        if q==j:cv2.rectangle(out,(25+54*q,620),(73+54*q,627),ink,-1)
                for k,color in enumerate([gray,blue,red]):
                    skeleton(442+490*k,tracks[k][i],color)
                text(21,875,("%.2f s    "%(t-1+i/fps))+("1x" if repeat==1 else "0.2x replay"),.65,gray)
                text(465,863,"Grid at hip height",.65,gray)
                text(955,863,"Frame %02d / 60"%(i+1),.65,gray)
                text(1444,863,"Window %.2f - %.2f s"%(t-1+j/6,t+j/6),.65,gray)
                text(26,1020,names[key],1.52,(255,255,255),3)
                text(462,1020,names[guess],1.52,col,3)
                text(953,1020,"%.1f%%"%(100*float(p["confidence"])),1.52,col,3)
                text(1443,1020,"MATCH" if ok else "ERROR",1.52,col,3)
                if cap is not None and i==30 and repeat==1:cv2.imwrite('../'+tag+'.jpg',out)
                for _ in range(repeat):proc.stdin.write(out.tobytes())
proc.stdin.close()
assert proc.wait()==0
