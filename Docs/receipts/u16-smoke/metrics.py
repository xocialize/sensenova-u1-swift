"""U1.6 smoke/A-B: per-image stats, pairwise cosine/PSNR against U1.5, contact sheets."""
import sys, glob, os, numpy as np
from PIL import Image
def load(p):
    a = np.squeeze(np.load(p).astype(np.float32))
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4): a = a.transpose(1, 2, 0)
    a = a[..., :3]
    if a.min() < -0.01: a = a * 0.5 + 0.5
    return np.clip(a, 0, 1)
def stats(x):
    lum = 0.2126*x[...,0] + 0.7152*x[...,1] + 0.0722*x[...,2]
    mx, mn = x.max(-1), x.min(-1); sat = np.where(mx > 0, (mx-mn)/np.maximum(mx,1e-6), 0)
    gx = np.diff(lum, axis=1); gy = np.diff(lum, axis=0); grad = np.sqrt(gx[:-1,:]**2 + gy[:,:-1]**2)
    return dict(lum=lum.mean(), rms_contrast=lum.std(), sat=sat.mean(), clip_lo=(lum<0.02).mean(),
                clip_hi=(lum>0.98).mean(), grad_p99=np.percentile(grad,99), finite=float(np.isfinite(x).all()))
def cos(a,b):
    a=a.ravel()-0.5; b=b.ravel()-0.5; return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
def psnr(a,b): return float(-10*np.log10(max(((a-b)**2).mean(),1e-12)))
d=sys.argv[1]; sheets=sys.argv[2]
os.makedirs(sheets, exist_ok=True)
raw={os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(os.path.join(d,"*.npy")))}
imgs={n: load(os.path.join(d,n+".npy")) for n in raw}
keys=["lum","rms_contrast","sat","clip_lo","clip_hi","grad_p99","finite"]
print("name".ljust(34)+" ".join(k.rjust(12) for k in keys)); rows={}
for n,x in imgs.items():
    s=stats(x); s["finite"]=float(np.isfinite(raw[n]).all()); rows[n]=s
    print(n.ljust(34)+" ".join(f"{s[k]:12.4f}" for k in keys))
tiers=sorted({n.split("__")[0] for n in imgs}); prompts=sorted({n.split("__")[1] for n in imgs})
def pair(a,b,label):
    print(f"\n== {label}: {b} minus {a} ==")
    acc={k:[] for k in keys[:-1]}
    for p in prompts:
        x,y=f"{a}__{p}",f"{b}__{p}"
        if x in imgs and y in imgs:
            dl={k: rows[y][k]-rows[x][k] for k in keys[:-1]}
            for k in acc: acc[k].append(dl[k])
            print(p.ljust(14)+f"cos {cos(imgs[x],imgs[y]):.3f}  psnr {psnr(imgs[x],imgs[y]):5.1f}  "+" ".join(f"d{k} {dl[k]:+.3f}" for k in acc))
    if acc["lum"]: print("MEAN".ljust(14)+" "*23+" ".join(f"d{k} {np.mean(v):+.3f}" for k,v in acc.items()))
pair("u15-8step-v2-8bit","u16-8step-8bit","U1.5 8step-v2 vs U1.6 8step")
pair("u16-8step-8bit","u16-4step-8bit","U1.6 8step vs U1.6 4step")
pair("u16-base50-8bit","u16-8step-8bit","U1.6 base-50 vs U1.6 8step")
pair("u16-base50-8bit","u16-4step-8bit","U1.6 base-50 vs U1.6 4step")
pair("u15-base50-8bit","u16-base50-8bit","U1.5 base-50 vs U1.6 base-50")
pair("edit-u15-8step","edit-u16-8step","edit: U1.5 vs U1.6")
order=["u15-8step-v2-8bit","u16-8step-8bit","u16-4step-8bit","u15-base50-8bit","u16-base50-8bit"]
for p in prompts:
    cols=[imgs[f"{t}__{p}"] for t in order+["edit-u15-8step","edit-u16-8step"] if f"{t}__{p}" in imgs]
    if not cols: continue
    cols=[np.asarray(Image.fromarray((c*255).round().astype(np.uint8)).resize((640,640), Image.LANCZOS)) for c in cols]
    Image.fromarray(np.concatenate(cols,axis=1)).save(os.path.join(sheets,f"sheet_{p}.jpg"), quality=88)
    print("sheet", p, [t for t in order+["edit-u15-8step","edit-u16-8step"] if f"{t}__{p}" in imgs])
