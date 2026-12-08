"""Tune ranker + face-cue blend weights on the DEV bursts only, then report test top-1 with
coverage (abstain on small top-2 margin). Bursts: burst_XX[_candid|_allgood]/ with BEST_ picks.
  python scripts/tune_fusion.py --dev <dev root> --test <test root> --ckpt <best.pt>
"""
import sys,itertools,json,numpy as np,torch,cv2
from pathlib import Path
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from keepr.models import build_model; from keepr.data import build_transform
import argparse;ap=argparse.ArgumentParser();ap.add_argument("--dev");ap.add_argument("--test");ap.add_argument("--ckpt");A=ap.parse_args()
ck=torch.load(A.ckpt,map_location="cpu",weights_only=False);cfg=ck["cfg"]
m=build_model({**cfg,"model":{**cfg["model"],"pretrained":False}});m.load_state_dict(ck["model"]);m.eval();tf=build_transform(224,False)
H=cv2.data.haarcascades;FC=cv2.CascadeClassifier(H+'haarcascade_frontalface_default.xml');EC=cv2.CascadeClassifier(H+'haarcascade_eye.xml');SC=cv2.CascadeClassifier(H+'haarcascade_smile.xml')
def feats(p):
    im=ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    with torch.no_grad(): x=tf(im)[None]; s=float((m.scorer(x)+m.scorer(torch.flip(x,[-1])))/2)
    sm=im.copy();sm.thumbnail((1024,1024));a=np.asarray(sm);g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    e=sl=0.;sh=np.log1p(cv2.Laplacian(g,cv2.CV_64F).var());F=FC.detectMultiScale(g,1.1,6,minSize=(60,60))
    for (x0,y0,w,h) in F:
        c=g[y0:y0+h,x0:x0+w];e+=min(len(EC.detectMultiScale(c[:h//2],1.1,8)),2)/2;sl+=float(len(SC.detectMultiScale(c[h//2:],1.7,20))>0);sh+=np.log1p(cv2.Laplacian(c,cv2.CV_64F).var())
    n=max(len(F),1);return [s,e/n,sl/n,sh]
def load(root):
    B=[]
    for d in sorted(Path(root).glob("burst_*")):
        fs=[f for f in d.rglob("*.jpg")]
        pick=[f.parent!=d or f.name.upper().startswith("BEST_") for f in fs]
        allg="allgood" in d.name.lower() or all(pick)
        if not any(pick) or (all(pick) and not allg): continue
        B.append(dict(X=np.array([feats(f) for f in fs]),y=np.array(pick),c="candid" in d.name.lower() or any("candid" in s.name.lower() for s in d.iterdir() if s.is_dir()),allg=allg))
    return B
z=lambda c:(c-c.mean())/(c.std()+1e-6)
def fused(b,w): return sum(w[j]*z(b["X"][:,j]) for j in range(4))
def ev(Bs,w):
    out=[]
    for b in Bs:
        f=fused(b,w);o=np.sort(f)[::-1];out.append((bool(b["allg"] or b["y"][f.argmax()]),o[0]-o[1],b["c"]))
    return out
dev=load(A.dev); test=load(A.test)
grid=[0,.5,1,2]; best=max((w for w in itertools.product([1],grid,grid,grid)),key=lambda w:(np.mean([r[0] for r in ev(dev,w)]),-sum(w)))
def rep(Bs,w,name):
    R=ev(Bs,w);res={}
    for k,sel in [("all",lambda r:True),("posed",lambda r:not r[2]),("candid",lambda r:r[2])]:
        rr=[r for r in R if sel(r)];
        if not rr: continue
        ms=sorted(rr,key=lambda r:-r[1]);cov={}
        for c in (1.0,.8,.6):
            k2=max(1,round(c*len(ms)));cov[f"cov{int(c*100)}"]=f"{sum(r[0] for r in ms[:k2])}/{k2}"
        res[k]=cov
    print(name,json.dumps(res))
print("dev bursts",len(dev),"test bursts",len(test),"weights(rank,eyes,smile,sharp)",best)
rep(dev,(1,0,0,0),"DEV effb0-only");rep(dev,best,"DEV fused")
rep(test,(1,0,0,0),"TEST effb0-only");rep(test,best,"TEST fused")
