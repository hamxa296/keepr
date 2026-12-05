# Synthetic demo bursts for the app (D18): 4 scikit-image sample photos x 5 shots (clean, motion blur,
# dark, defocus, low contrast (hazy)) plus the real motorcycle stereo pair. Writes to /tmp/demo by default.
# Usage: pip install scikit-image; python scripts/make_demo_bursts.py [out_dir]
import os, numpy as np, skimage
from PIL import Image, ImageFilter, ImageEnhance
d=os.path.join(os.path.dirname(skimage.__file__),'data'); import sys; out=sys.argv[1] if len(sys.argv)>1 else '/tmp/demo'; os.makedirs(out, exist_ok=True)
rng=np.random.default_rng(0)
def crop(im,dx,dy,z):
    w,h=im.size; cw,ch=int(w*z),int(h*z); x=int((w-cw)/2+dx*w); y=int((h-ch)/2+dy*h)
    x=max(0,min(w-cw,x)); y=max(0,min(h-ch,y)); return im.crop((x,y,x+cw,y+ch))
def motion(im,k=9):
    a=np.asarray(im).astype(np.float32); o=np.zeros_like(a)
    for i in range(k): o+=np.roll(a,i-k//2,axis=1)
    return Image.fromarray((o/k).astype(np.uint8))
def noise(im,s):
    a=np.asarray(im).astype(np.float32)+rng.normal(0,s,np.asarray(im).shape); return Image.fromarray(a.clip(0,255).astype(np.uint8))
scenes={'astronaut':'astronaut.png','cat':'chelsea.png','coffee':'coffee.png','rocket':'rocket.jpg'}
for name,f in scenes.items():
    im=Image.open(os.path.join(d,f)).convert('RGB')
    shots=[crop(im,0,0,0.92),
           motion(crop(im,0.02,0.01,0.92),15),
           ImageEnhance.Brightness(crop(im,-0.02,0.0,0.9)).enhance(0.55),
           crop(im,0.01,-0.01,0.9).filter(ImageFilter.GaussianBlur(3)),
           ImageEnhance.Contrast(crop(im,0.03,0.02,0.88)).enhance(0.5)]
    if name=='cat': shots.append(crop(im,-0.03,0.01,0.9))  # a near-identical twin of shot 1: a real toss-up
    for i,s in enumerate(shots): s.save(f'{out}/{name}_{i+1}.jpg',quality=92)
for f in ['motorcycle_left.png','motorcycle_right.png']:
    Image.open(os.path.join(d,f)).convert('RGB').save(f"{out}/{f.replace('.png','').replace('_','-')}.jpg",quality=92)
print(sorted(os.listdir(out)))
