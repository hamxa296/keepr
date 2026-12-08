"""Pre-label a DEV burst set: group bursts (excluding test photos), pick a suggested best with
ranker score + eyes/smile/sharpness (OpenCV), save it as BEST_<name>. Tune only on this set.
  python scripts/prelabel_dev.py --src <photos> --dst <dev root> --exclude <test root> --ckpt <best.pt>
"""
import sys,os,glob,shutil,random,numpy as np,torch,cv2
from pathlib import Path as _P; sys.path.insert(0,str(_P(__file__).resolve().parents[1]/"src"))
from datetime import datetime
from PIL import Image,ImageOps
from keepr.models import build_model
from keepr.data import build_transform
import argparse;ap=argparse.ArgumentParser();ap.add_argument("--src");ap.add_argument("--dst");ap.add_argument("--exclude",help="test-set root; its photos are skipped");ap.add_argument("--ckpt");ap.add_argument("--n",type=int,default=40);A=ap.parse_args();SRC,OUT=A.src,A.dst
used={f.removeprefix("BEST_") for _,_,fs in os.walk(A.exclude) for f in fs} if A.exclude else set()
rows=[]
for p in sorted(glob.glob(SRC+'/**/*.jpg',recursive=True)):
    im=Image.open(p);ex=im.getexif().get_ifd(0x8769);t=ex.get(36867) or im.getexif().get(306);sub=str(ex.get(37521,'0')).strip() or '0'
    ts=datetime.strptime(t,'%Y:%m:%d %H:%M:%S').timestamp()+float('0.'+sub) if t else None
    im.draft('RGB',(64,64));v=np.asarray(im.convert('RGB').resize((8,8)),float);v=(v-v.mean((0,1)))/(v.std((0,1))+1e-6);v=v.ravel();v/=np.linalg.norm(v)
    rows.append((ts,p,v))
rows.sort(key=lambda r:(r[0] or 0,r[1]))
G=[[rows[0]]]
for r in rows[1:]:
    q=G[-1][-1]
    if r[0] and q[0] and r[0]-q[0]<=1.5 and float(r[2]@q[2])>=0.85: G[-1].append(r)
    else: G.append([r])
G=[g for g in G if len(g)>=3 and not any(os.path.basename(r[1]) in used for r in g)]
random.seed(0); G=sorted(random.sample(G,min(A.n,len(G))),key=lambda g:g[0][0])
print(len(G),"dev bursts")
ck=torch.load(A.ckpt,map_location="cpu",weights_only=False);cfg=ck["cfg"]
m=build_model({**cfg,"model":{**cfg["model"],"pretrained":False}});m.load_state_dict(ck["model"]);m.eval()
tf=build_transform(224,False,cfg["data"]["norm"])
H=cv2.data.haarcascades;FC=cv2.CascadeClassifier(H+'haarcascade_frontalface_default.xml');EC=cv2.CascadeClassifier(H+'haarcascade_eye.xml');SC=cv2.CascadeClassifier(H+'haarcascade_smile.xml')
def feats(p):
    im=ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    with torch.no_grad(): x=tf(im)[None]; s=float((m.scorer(x)+m.scorer(torch.flip(x,[-1])))/2)
    sm=im.copy(); sm.thumbnail((1024,1024)); a=np.asarray(sm)
    gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); eyes=smile=0.
    sharp=np.log1p(cv2.Laplacian(gray,cv2.CV_64F).var())
    faces=FC.detectMultiScale(gray,1.1,6,minSize=(60,60)); frontal=list(faces)
    for (x,y,w,h) in faces:
        c=gray[y:y+h,x:x+w]
        eyes+=min(len(EC.detectMultiScale(c[:h//2],1.1,8)),2)/2
        smile+=float(len(SC.detectMultiScale(c[h//2:],1.7,20))>0)
        sharp+=np.log1p(cv2.Laplacian(c,cv2.CV_64F).var())
    n=max(len(faces),1)
    return np.array([s,eyes/n,smile/n,sharp]), len(frontal)
z=lambda c:(c-c.mean())/(c.std()+1e-6)
nc=0
for i,g in enumerate(G,1):
    F=[feats(r[1]) for r in g]; X=np.array([f[0] for f in F])
    tot=sum(z(X[:,j]) for j in range(4)); best=g[int(tot.argmax())][1]
    cand=np.mean([f[1]==0 for f in F])>0.5; nc+=cand
    d=os.path.join(OUT,f"burst_{i:02d}"+("_candid" if cand else "")); os.makedirs(d,exist_ok=True)
    for r in g:
        shutil.copy2(r[1], os.path.join(d,("BEST_" if r[1]==best else "")+os.path.basename(r[1])))
print("candid",nc)
