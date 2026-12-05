# Makes the closed-eye test fixture: paints over the astronaut's eyes (scikit-image sample, NASA, public domain)
# and checks EAR with MediaPipe in Python (open 0.312, painted 0.046; threshold 0.204, D20). Crude on purpose.
import numpy as np, cv2, skimage.data as d, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
lm=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path='/home/user/keepr/app/public/models/face_landmarker.task'),num_faces=10))
L=[33,160,158,133,153,144]; R=[362,385,387,263,373,380]
def ear(p,idx):
    q=p[idx]; return (np.linalg.norm(q[1]-q[5])+np.linalg.norm(q[2]-q[4]))/(2*np.linalg.norm(q[0]-q[3])+1e-6)
def run(rgb):
    H,W=rgb.shape[:2]; res=lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)))
    out=[]
    for m in res.face_landmarks:
        p=np.array([[q.x*W,q.y*H] for q in m]); out.append((p,(ear(p,L)+ear(p,R))/2))
    return out
img=d.astronaut(); r=run(img); p,e=r[0]; print('open EAR',round(e,3))
# close eyes: fill each eye polygon (with margin) with skin colour sampled below the eye, draw a lid line
closed=img.copy()
for idx,ring in ((L,[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7]),(R,[362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382])):
    poly=p[ring]; c=poly.mean(0); poly=(c+(poly-c)*1.5).astype(np.int32)
    y=int(c[1]+ (poly[:,1].max()-c[1])*2.2); x=int(c[0]); skin=img[y-3:y+3,x-3:x+3].reshape(-1,3).mean(0)
    cv2.fillPoly(closed,[poly],skin.tolist())
    cv2.polylines(closed,[p[[idx[0],idx[5],idx[4],idx[3]]].astype(np.int32)],False,(70,45,40),2)
    closed=cv2.GaussianBlur(closed,(1,1),0)
r2=run(closed); print('closed EAR', [round(x[1],3) for x in r2])
from PIL import Image; Image.fromarray(closed).save('/tmp/astro_closed.jpg',quality=92); Image.fromarray(img).save('/tmp/astro_open.jpg',quality=92)
