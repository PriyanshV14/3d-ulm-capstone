import sys, numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter
V = np.load(sys.argv[1]).astype(np.float32)            # (500,512,512) rows=z, cols=x, pixel 0..255
G = np.loadtxt(sys.argv[2], delimiter=",")
F, X, Z = G[:,0].astype(int)-1, G[:,2], G[:,4]
dx = 20e-3/511                                          # 39.1 um (mapX linspace(-10,10 mm, 512))
ix = np.round((X+10e-3)/dx).astype(int); iz = np.round((Z-10e-3)/dx).astype(int)
nF = V.shape[0]
print("pixel stats overall: mean %.1f median %.0f p99 %.0f; frac==0 %.3f frac==255 %.4f"%(V.mean(),np.median(V),np.percentile(V,99),(V==0).mean(),(V==255).mean()))

# background mask per frame: farther than 12 px from any GT bubble in that frame
bgvals=[]; row_mean=np.zeros(512); row_n=np.zeros(512)
sel=range(0,nF,5)
for f in sel:
    m=F==f
    occ=np.zeros((512,512),bool); occ[np.clip(iz[m],0,511),np.clip(ix[m],0,511)]=True
    d=distance_transform_edt(~occ)
    bg=d>12
    bgvals.append(V[f][bg])
    row_mean+= (V[f]*bg).sum(1); row_n+=bg.sum(1)
bgv=np.concatenate(bgvals)
print("BACKGROUND (>12 px from any bubble): mean %.2f std %.2f  p5 %.0f p50 %.0f p95 %.0f p99 %.0f ; frac==0 %.3f"%(bgv.mean(),bgv.std(),*np.percentile(bgv,[5,50,95,99]),(bgv==0).mean()))
rm=row_mean/np.maximum(row_n,1)
print("background mean by depth (rows 0,64,...,448, 511):",np.round(rm[[0,64,128,192,256,320,384,448,511]],1))

# background spatial autocorrelation and temporal correlation (use a bubble-free-ish central crop)
f0=V[100]-V[100].mean()
def acorr(img,axis,maxlag=8):
    out=[]
    for l in range(maxlag):
        a=img if l==0 else (img[:, :-l] if axis==1 else img[:-l,:])
        b=img if l==0 else (img[:, l:] if axis==1 else img[l:,:])
        out.append((a*b).mean())
    return np.array(out)/out[0] if False else None
def ac(img,axis,maxlag=8):
    r=[]
    for l in range(maxlag):
        if l==0: r.append((img*img).mean()); continue
        a,b=(img[:,:-l],img[:,l:]) if axis==1 else (img[:-l,:],img[l:,:])
        r.append((a*b).mean())
    r=np.array(r); return r/r[0]
sub=np.stack([V[f][300:500,20:490] for f in range(0,nF,10)])
sub=sub-sub.mean(axis=0,keepdims=True)*0 - sub.mean()
print("spatial autocorr along x (lags 0..7 px):",np.round(np.mean([ac(s,1) for s in sub],0),2))
print("spatial autocorr along z (lags 0..7 px):",np.round(np.mean([ac(s,0) for s in sub],0),2))
a=V[:-1,300:500,20:490]-V[:-1,300:500,20:490].mean(); b=V[1:,300:500,20:490]-V[1:,300:500,20:490].mean()
print("temporal lag-1 correlation of raw video (includes bubbles): %.3f"%((a*b).mean()/np.sqrt((a*a).mean()*(b*b).mean())))

# isolated bubbles: no other GT bubble within 14 px in that frame
peaks=[]; patches=[]; locbg=[]
for f in range(0,nF,2):
    m=np.where(F==f)[0]
    if len(m)==0: continue
    pts=np.column_stack([iz[m],ix[m]])
    for k,(r,c) in enumerate(pts):
        if r<10 or r>501 or c<10 or c>501: continue
        d=np.sqrt(((pts-pts[k])**2).sum(1)); d[k]=1e9
        if d.min()<14: continue
        p=V[f][r-7:r+8,c-7:c+8]
        pk=p[5:10,5:10].max()
        peaks.append(pk); patches.append(p)
        locbg.append(V[f][max(r-30,0):r+31,max(c-30,0):c+31].mean())
peaks=np.array(peaks); locbg=np.array(locbg)
print("isolated bubbles: n=%d  peak px: p10 %.0f p50 %.0f p90 %.0f mean %.0f;  saturated(>=250) %.2f"%(len(peaks),*np.percentile(peaks,[10,50,90]),peaks.mean(),(peaks>=250).mean()))
print("  peak minus local-mean background: median %.0f"%np.median(peaks-locbg))
# mean patch aligned on the local maximum
P=np.array(patches); 
al=[]
for p in P:
    q=p[3:12,3:12]; r,c=np.unravel_index(q.argmax(),q.shape)
    if 4<=r+3<=10 and 4<=c+3<=10: al.append(p[r+3-4:r+3+5, c+3-4:c+3+5]) if False else None
mp=P.mean(0)
cx=mp[7,:]; cz=mp[:,7]
def fwhm(prof):
    bg=np.percentile(prof,10); pk=prof.max(); half=bg+(pk-bg)/2
    i=prof.argmax(); l=i
    while l>0 and prof[l]>half: l-=1
    r=i
    while r<len(prof)-1 and prof[r]>half: r+=1
    return r-l
print("mean isolated-bubble patch, central row (x profile):",np.round(cx,0))
print("mean isolated-bubble patch, central col (z profile):",np.round(cz,0))
print("approx FWHM (pixels) x: %d  z: %d  -> um: %.0f, %.0f"%(fwhm(cx),fwhm(cz),fwhm(cx)*39.1,fwhm(cz)*39.1))
np.save("mean_patch.npy",mp)
