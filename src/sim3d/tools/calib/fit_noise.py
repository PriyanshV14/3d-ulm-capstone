import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, json, numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from render_core import noise_field, to_pixels
V = np.load(sys.argv[1]); G = np.loadtxt(sys.argv[2], delimiter=",")
F, X, Z = G[:,0].astype(int)-1, G[:,2], G[:,4]
dx = 20e-3/511
ix = np.round((X+10e-3)/dx).astype(int); iz = np.round((Z-10e-3)/dx).astype(int)

def masked_ac(img, bg, axis, lags=(1,2,3,4,6)):
    out=[]
    m=img[bg].mean(); d=img-m
    var=(d[bg]**2).mean()
    for l in lags:
        if axis==1: a,b,ma,mb=d[:,:-l],d[:,l:],bg[:,:-l],bg[:,l:]
        else:       a,b,ma,mb=d[:-l,:],d[l:,:],bg[:-l,:],bg[l:,:]
        mm=ma&mb; out.append((a[mm]*b[mm]).mean()/var)
    return np.array(out)

# real background statistics
vals=[]; acx=[]; acz=[]; tcorr=[]
prev=None
for f in range(0,500,10):
    m=F==f; occ=np.zeros((512,512),bool); occ[np.clip(iz[m],0,511),np.clip(ix[m],0,511)]=True
    bg=distance_transform_edt(~occ)>12
    img=V[f].astype(np.float32)
    vals.append(img[bg]); acx.append(masked_ac(img,bg,1)); acz.append(masked_ac(img,bg,0))
vals=np.concatenate(vals); acx=np.mean(acx,0); acz=np.mean(acz,0)
tgt=dict(mean=vals.mean(), std=vals.std(), zero=(vals==0).mean(), p50=np.percentile(vals,50), p95=np.percentile(vals,95))
print("target bg stats:",{k:round(float(v),3) for k,v in tgt.items()}); print(" target acx",np.round(acx,2)," acz",np.round(acz,2))

def sim(params, seed=0, nfr=4):
    a,b,sx,sz=params
    rng=np.random.default_rng(seed); v=[]; ax=[]; az=[]
    full=np.ones((512,512),bool)
    for _ in range(nfr):
        n=noise_field((512,512),(sz,sx),rng)           # axis0 = z, axis1 = x
        px=to_pixels(np.abs(n),a,b)
        v.append(px.ravel()); ax.append(masked_ac(px,full,1)); az.append(masked_ac(px,full,0))
    v=np.concatenate(v)
    return dict(mean=v.mean(),std=v.std(),zero=(v==0).mean(),p50=np.percentile(v,50),p95=np.percentile(v,95)), np.mean(ax,0), np.mean(az,0)

def loss(p):
    if p[2]<0.3 or p[3]<0.3 or p[0]<5: return 1e3
    s,ax_,az_=sim(p)
    l=((s['mean']-tgt['mean'])/10)**2+((s['std']-tgt['std'])/10)**2+((s['zero']-tgt['zero'])/0.05)**2
    l+=((s['p50']-tgt['p50'])/10)**2+((s['p95']-tgt['p95'])/10)**2
    l+=(((ax_-acx)/0.05)**2).sum()+(((az_-acz)/0.05)**2).sum()
    return l
best=None
for a0 in (20,30,45):
    for b0 in (60,90,120):
        r=minimize(loss,[a0,b0,2.0,2.5],method="Nelder-Mead",options=dict(xatol=0.05,fatol=1e-2,maxiter=300))
        if best is None or r.fun<best.fun: best=r
p=best.x; s,ax_,az_=sim(p,seed=5,nfr=8)
print("FIT a=%.2f b=%.2f sigma_noise_x=%.2f px sigma_noise_z=%.2f px  loss %.2f"%(*p,best.fun))
print("sim bg stats:",{k:round(float(v),3) for k,v in s.items()}); print(" sim acx",np.round(ax_,2)," acz",np.round(az_,2))
json.dump(dict(a=float(p[0]),b=float(p[1]),noise_sigma_x_px=float(p[2]),noise_sigma_z_px=float(p[3]),target={k:float(v) for k,v in tgt.items()}),open("noise_fit.json","w"),indent=1)
