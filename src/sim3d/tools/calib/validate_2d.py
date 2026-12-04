"""Render the REAL 2D ground truth with the calibrated model and compare with the real video:
   pixel statistics, and the outcome of the user's own SVD + radial-symmetry localisation (edit.py logic)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import convolve2d
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from render_core import noise_field, render_complex, to_pixels

V = np.load(sys.argv[1]).astype(np.float32); G = np.loadtxt(sys.argv[2], delimiter=",")
C = json.load(open("calib.json"))
NF = int(sys.argv[3]) if len(sys.argv) > 3 else 60
F, X, Z = G[:,0].astype(int)-1, G[:,2], G[:,4]
dx = 20e-3/511
PX = (X+10e-3)/dx; PZ = (Z-10e-3)/dx
axes = [np.arange(512.0), np.arange(512.0)]
rng = np.random.default_rng(7)
S = np.zeros((NF,512,512), np.float32)
for f in range(NF):
    m = np.where(F==f)[0]
    amp = C["amp_median"]*np.exp(C["amp_logspread"]*rng.standard_normal(len(m)))
    ph = rng.uniform(0,2*np.pi,len(m))
    cx = render_complex(np.column_stack([PZ[m],PX[m]]), amp, ph, axes, (C["psf_sigma_z_px"],C["psf_sigma_x_px"]), None)
    cx = cx + noise_field((512,512),(C["noise_sigma_z_px"],C["noise_sigma_x_px"]),rng)
    S[f] = to_pixels(np.abs(cx), C["a"], C["b"])
R = V[:NF]

def desc(A):
    return dict(mean=A.mean(), p50=np.percentile(A,50), p90=np.percentile(A,90), p99=np.percentile(A,99), zero=(A==0).mean(), maxv=A.max())
print("PIXEL STATISTICS (first %d frames)"%NF)
for k,(r,s) in enumerate(zip(desc(R).items(),desc(S).items())):
    print("  %-5s real %8.3f   synthetic %8.3f"%(r[0],r[1],s[1]))

# ---- user's localisation (copied from edit.py: global threshold, 5x5 maxima, Parthasarathy RSC) ----
def process_single_frame(f, filt_img, H, W, patch_r):
    fits=[]; thr=np.mean(filt_img)+2.0*np.std(filt_img)
    t=np.copy(filt_img); t[t<thr]=0
    peaks=(t>0)&(t==maximum_filter(t,size=5))
    for z,x in np.argwhere(peaks):
        if z-patch_r<0 or z+patch_r+1>H or x-patch_r<0 or x+patch_r+1>W: continue
        patch=filt_img[z-patch_r:z+patch_r+1, x-patch_r:x+patch_r+1]
        dIdu=patch[:-1,1:]-patch[1:,:-1]; dIdv=patch[:-1,:-1]-patch[1:,1:]
        k=np.ones((3,3))/9.0
        fdu=convolve2d(dIdu,k,mode="same"); fdv=convolve2d(dIdv,k,mode="same")
        gx=(fdu-fdv).ravel(); gz=(-(fdu+fdv)).ravel()
        zg,xg=np.mgrid[-patch_r:patch_r+1,-patch_r:patch_r+1]
        xk=(xg[:-1,:-1]+0.5).ravel(); zk=(zg[:-1,:-1]+0.5).ravel()
        m2=gx**2+gz**2; mk=m2>1e-6
        if not mk.any(): continue
        gx,gz,xk,zk,m2=gx[mk],gz[mk],xk[mk],zk[mk],m2[mk]
        xcg=(m2*xk).sum()/m2.sum(); zcg=(m2*zk).sum()/m2.sum()
        om=1.0/np.maximum(np.sqrt((xk-xcg)**2+(zk-zcg)**2),1e-12)
        u=-gz; v=gx; ck=u*xk+v*zk
        A=np.array([[ (om*u*u).sum(), (om*u*v).sum()],[(om*u*v).sum(), (om*v*v).sum()]])
        bb=np.array([(om*u*ck).sum(), (om*v*ck).sum()])
        try: c=np.linalg.solve(A,bb)
        except np.linalg.LinAlgError: continue
        if abs(c[0])>2 or abs(c[1])>2: continue
        fits.append((z+c[1], x+c[0], f))
    return fits

def run_pipeline(A):
    T=A.shape[0]; H,W=512,512
    cas=A.transpose(1,2,0).reshape(H*W,T)
    U,s,Vh=np.linalg.svd(cas,full_matrices=False); s[:2]=0
    filt=(U*s)@Vh; filt=filt.reshape(H,W,T); filt[filt<0]=0
    pts=[]
    for f in range(T): pts+=process_single_frame(f,filt[:,:,f],H,W,3)
    pts=np.array(pts)
    # dedupe as in edit.py
    key=np.round(pts[:,[2,0,1]],1); _,ix=np.unique(key,axis=0,return_index=True); pts=pts[np.sort(ix)]
    pz=pts[:,0]*dx*1e3+10; px=pts[:,1]*dx*1e3-10; pf=pts[:,2].astype(int)
    tp=fp=fn=0; err=[]
    for f in range(T):
        m=F==f; gt=np.column_stack([X[m]*1e3,Z[m]*1e3]); pm=pf==f
        pr=np.column_stack([px[pm],pz[pm]])
        if len(pr)==0: fn+=len(gt); continue
        cost=cdist(pr,gt); cost[cost>0.106]=1e9
        r,c=linear_sum_assignment(cost); ok=cost[r,c]<=0.106
        t=ok.sum(); tp+=t; fp+=len(pr)-t; fn+=len(gt)-t; err+=list(cost[r,c][ok])
    return dict(n_loc=len(pts),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),aed_um=np.mean(err)*1e3)
print("\nUSER'S SVD + RADIAL-SYMMETRY LOCALISATION (0.106 mm tolerance), first %d frames"%NF)
rr=run_pipeline(R); ss=run_pipeline(S)
for k in rr: print("  %-9s real %10.3f   synthetic %10.3f"%(k,rr[k],ss[k]))

# ---- figure ----
fig,ax=plt.subplots(1,3,figsize=(17,6))
f0=NF//2
ax[0].imshow(R[f0][150:400,150:400],cmap="gray",vmin=0,vmax=255); ax[0].set_title("REAL net_003, frame %d (crop)"%f0)
ax[1].imshow(S[f0][150:400,150:400],cmap="gray",vmin=0,vmax=255); ax[1].set_title("SYNTHETIC, same bubble positions")
ax[2].hist(R.ravel(),bins=64,range=(0,256),alpha=.5,label="real",log=True); ax[2].hist(S.ravel(),bins=64,range=(0,256),alpha=.5,label="synthetic",log=True); ax[2].legend(); ax[2].set_title("pixel histogram")
plt.tight_layout(); plt.savefig("validate_2d.png",dpi=100)
np.save("synth_first60.npy",S.astype(np.uint8))
