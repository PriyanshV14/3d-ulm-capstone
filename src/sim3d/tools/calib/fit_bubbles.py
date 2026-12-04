import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from render_core import noise_field, render_complex, to_pixels
V = np.load(sys.argv[1]); G = np.loadtxt(sys.argv[2], delimiter=",")
nf = json.load(open("noise_fit.json")); a, b = nf["a"], nf["b"]; sxn, szn = nf["noise_sigma_x_px"], nf["noise_sigma_z_px"]
F, X, Z = G[:,0].astype(int)-1, G[:,2], G[:,4]
dx = 20e-3/511
PX = (X+10e-3)/dx; PZ = (Z-10e-3)/dx          # subpixel positions, index units (col, row)
frames = list(range(0, 500, 17))                # ~30 frames
axes = [np.arange(512.0), np.arange(512.0)]     # axis0 = z rows, axis1 = x cols (index units)

def iso_patches(img_of, frames):
    pk=[]; P=[]
    for f in frames:
        m=np.where(F==f)[0]; pts=np.column_stack([PZ[m],PX[m]]); r0=np.round(pts).astype(int)
        img=img_of(f)
        for k,(r,c) in enumerate(r0):
            if r<10 or r>501 or c<10 or c>501: continue
            d=np.sqrt(((pts-pts[k])**2).sum(1)); d[k]=1e9
            if d.min()<14: continue
            p=img[r-7:r+8,c-7:c+8]; P.append(p); pk.append(p[5:10,5:10].max())
    P=np.array(P); return P.mean(0), np.percentile(pk,[10,50,90]), len(pk)

real_mp, real_pk, nreal = iso_patches(lambda f: V[f].astype(np.float32), frames)
print("real: n=%d peaks p10/50/90 %s ; centre row %s"%(nreal,real_pk,np.round(real_mp[7],0)))

rng0 = np.random.default_rng(1)
base_randn = {f: rng0.standard_normal(int((F==f).sum())) for f in frames}
base_phase = {f: rng0.uniform(0,2*np.pi,int((F==f).sum())) for f in frames}
noise_cache = {f: noise_field((512,512),(szn,sxn),np.random.default_rng(1000+f)) for f in frames}

def make_img(params):
    sx,sz,A0,s = params
    def img_of(f):
        m=np.where(F==f)[0]
        pos=np.column_stack([PZ[m],PX[m]])
        amp=A0*np.exp(s*base_randn[f])
        C=render_complex(pos,amp,base_phase[f],axes,(sz,sx),None)+noise_cache[f]
        return to_pixels(np.abs(C),a,b).astype(np.float32)
    return img_of

def loss(p):
    if p[0]<0.8 or p[1]<0.8 or p[2]<0.5 or p[3]<0.01: return 1e3
    mp,pk,n=iso_patches(make_img(p),frames)
    l=(((mp[7,:]-real_mp[7,:])/8)**2).sum()+(((mp[:,7]-real_mp[:,7])/8)**2).sum()+(((pk-real_pk)/4)**2).sum()
    return l
x0=[2.6,3.9,4.6,0.5]
r=minimize(loss,x0,method="Nelder-Mead",options=dict(xatol=0.03,fatol=0.05,maxiter=120,initial_simplex=np.array([x0,[3.2,3.9,4.6,0.5],[2.6,4.6,4.6,0.5],[2.6,3.9,5.6,0.5],[2.6,3.9,4.6,0.7]])))
p=r.x; mp,pk,n=iso_patches(make_img(p),frames)
print("FIT sigma_x=%.2f px (%.0f um) sigma_z=%.2f px (%.0f um) A0=%.2f spread=%.2f  loss %.1f"%(p[0],p[0]*39.14,p[1],p[1]*39.14,p[2],p[3],r.fun))
print("sim peaks p10/50/90",np.round(pk,0),"real",real_pk)
print("sim  centre row",np.round(mp[7],0)); print("real centre row",np.round(real_mp[7],0))
print("sim  centre col",np.round(mp[:,7],0)); print("real centre col",np.round(real_mp[:,7],0))
out=json.load(open("noise_fit.json")); out.update(dict(psf_sigma_x_px=float(p[0]),psf_sigma_z_px=float(p[1]),amp_median=float(p[2]),amp_logspread=float(p[3]),pixel_um=39.139))
json.dump(out,open("calib.json","w"),indent=1)
