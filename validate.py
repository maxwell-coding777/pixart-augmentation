"""Compare les stats d'images augmentées à celles des vraies frames.
usage: python validate.py <dossier_videos> [dossier_images_dataset]   (sans dataset: images skimage)"""
import sys, glob, os, subprocess, json
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augmentation import CameraSim

def load_video(p):
    raw = subprocess.run(["ffmpeg","-v","error","-i",p,"-f","rawvideo","-pix_fmt","gray","-"],capture_output=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,120,160)

def esf_sigma(frames):
    from math import erf
    profs=[]
    for f in frames:
        f=f.astype(np.float32)
        gx=cv2.Sobel(f,cv2.CV_32F,1,0);gy=cv2.Sobel(f,cv2.CV_32F,0,1)
        ys,xs=np.where((np.abs(gx)>120)&(np.abs(gy)<0.3*np.abs(gx)))
        for y,x in zip(ys,xs):
            if x<7 or x>152 or abs(gx[y,x])<np.abs(gx[y,x-1:x+2]).max(): continue
            p=f[y,x-6:x+7]; p=p[::-1] if gx[y,x]<0 else p
            lo,hi=np.median(p[:2]),np.median(p[-2:])
            if hi-lo<40 or hi>245 or lo<12: continue
            profs.append((p-lo)/(hi-lo))
    if len(profs)<50: return float('nan'),len(profs)
    m=np.median(profs,0); x=np.arange(-6,7)
    ss=np.arange(0.3,2.5,0.05)
    err=[np.abs(np.array([0.5*(1+erf(xi/(s*np.sqrt(2)))) for xi in x])-m).mean() for s in ss]
    return float(ss[int(np.argmin(err))]),len(profs)

def stats(F):
    m=F.reshape(len(F),-1).astype(np.float32)
    sat=(m>=250).mean(1)
    yy,xx=np.mgrid[:120,:160]; r=np.hypot(xx-79.5,yy-59.5)/np.hypot(79.5,59.5)
    L=np.log(F.astype(np.float32)+1)-np.log(m.mean(1)+1)[:,None,None]; e=np.exp(np.median(L,0))
    s,n=esf_sigma(F[::max(1,len(F)//600)])
    return {'mean p5/50/95':np.percentile(m.mean(1),[5,50,95]).round(1).tolist(),
            'std p50':float(np.median(m.std(1)).round(1)),
            'p0.5 median':float(np.median(np.percentile(m,0.5,axis=1))),
            'p99.5 median':float(np.median(np.percentile(m,99.5,axis=1))),
            'sat>=250 p50/p90':np.percentile(sat,[50,90]).round(3).tolist(),
            'vignette coin/centre':round(float(e[r>0.9].mean()/e[r<0.15].mean()),2),
            'ESF sigma':round(s,2),'n_edges':n}

if __name__=="__main__":
    vids=sorted(glob.glob(os.path.join(sys.argv[1],"*.mp4")))
    real=np.concatenate([load_video(v) for v in vids])
    if len(sys.argv)>2:
        srcs=[cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB) for p in sorted(glob.glob(os.path.join(sys.argv[2],"*")))[:500]]
    else:
        import skimage.data as D
        srcs=[getattr(D,n)() for n in ['astronaut','camera','coffee','chelsea','rocket','cat']]
        srcs=[s[...,:3] if s.ndim==3 else s for s in srcs]
    sim=CameraSim(seed=0)
    def crop43(im):
        h,w=im.shape[:2]
        if w/h>4/3: nw=int(h*4/3); return im[:,(w-nw)//2:(w-nw)//2+nw]
        nh=int(w*3/4); return im[(h-nh)//2:(h-nh)//2+nh]
    aug=np.stack([sim(crop43(s)) for _ in range(max(1,2000//len(srcs))) for s in srcs])
    clean=np.stack([cv2.resize(cv2.cvtColor(crop43(s),cv2.COLOR_RGB2GRAY) if s.ndim==3 else crop43(s),(160,120),interpolation=cv2.INTER_AREA) for s in srcs])
    hr=np.histogram(real,bins=16,range=(0,256))[0]/real.size
    for name,F in [('augmente',aug),('source_sans_aug',clean)]:
        h=np.histogram(F,bins=16,range=(0,256))[0]/F.size
        print(f'distance L1 histogramme reel vs {name}: {np.abs(h-hr).sum():.3f}')
    R={'reel':stats(real),'augmente':stats(aug),'source_sans_aug':stats(clean)}
    # planche : ligne 1 sources nettoyées, lignes 2-3 augmentées, lignes 4-5 vraies frames
    rng=np.random.default_rng(0); n=6
    rows=[np.hstack(list(clean[:n]))]
    for k in range(2): rows.append(np.hstack([aug[k*len(srcs)+i] for i in range(n)]))
    for k in range(2): rows.append(np.hstack(list(real[rng.choice(len(real),n)])))
    sheet=cv2.resize(np.vstack(rows),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)),'comparaison.png'),sheet)
    for k,v in R.items(): print(f'{k:16s}',v)
