import numpy as np, csv, sys
D=sys.argv[1]
f=np.load(D+'/10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz'); U=f['U']
m=np.load(D+'/10_jolt_cleaned_orthogonal/olift_fits/factors/mean.npz'); mus=[str(x) for x in m['muscles']]
rows=list(csv.DictReader(open(D+'/12_rank5/covariates/scores_olift_orthogonal.csv')))
sub=np.array([int(r['substudy']) for r in rows]); print('runners',len(rows),'substudies',np.bincount(sub))
# check runner-mean scores vs U
rm=U.reshape(117,60,5).mean(1); csvm=np.array([[float(r[k]) for k in list(rows[0].keys())[6:11]] for r in rows])
print('max diff runner means vs csv', np.abs(rm-csvm).max())
names=['WA','prop','ham','TA','SO']
for s in range(5):
    u=U[:,s].reshape(117,2,30)
    rmean=u.mean((1,2)); tmean=u.mean(2)
    # remove substudy means from runner level
    smean=np.array([rmean[sub==g].mean() for g in sub])
    G=len(set(sub)); R=117
    ss_g=60*((smean-u.mean())**2).sum()
    ss_r=60*((rmean-smean)**2).sum(); ss_t=30*((tmean-rmean[:,None])**2).sum(); ss_c=((u-tmean[:,:,None])**2).sum()
    ms_r=ss_r/(R-G); ms_t=ss_t/R; ms_c=ss_c/(R*2*29)
    s2c=ms_c; s2t=max((ms_t-ms_c)/30,0); s2r=max((ms_r-ms_t)/60,0); tv=s2r+s2t+s2c
    tot=((u-u.mean())**2).sum()
    print(f'{names[s]}: substudy SS share {ss_g/tot:.2f}; within-substudy VC shares runner {s2r/tv:.2f} trial {s2t/tv:.2f} stride {s2c/tv:.2f}')
# score methods vs targets
t=np.load(D+'/9_jolt_cleaned/nmf/targets.npz'); W=t['modules']; W=W/np.linalg.norm(W,axis=1,keepdims=True); cls=list(t['classes'])
def load(p):
    r=list(csv.reader(open(p))); hdr=r[0][1:]; M=np.array([[float(x) for x in row[1:]] for row in r[1:]]); mm=[row[0] for row in r[1:]]
    idx=[mm.index(x) for x in mus]; M=M[idx]; return M/np.linalg.norm(M,axis=0), hdr
meth={'OLIFT':D+'/12_rank5/comparison/weights_olift_orthogonal.csv','PCA classic':D+'/12_rank5/comparison/weights_pca_classic.csv',
'pooled NMF':D+'/12_rank5/comparison/weights_nmf_pooled.csv','ICA':D+'/20_ica/weights_ica.csv','CP':D+'/21_cp/weights_cp.csv','MFPCA':D+'/24_follow_ups/mfpca_modules.csv'}
for k,p in meth.items():
    M,h=load(p); C=np.abs(W@M)  # classes x comps
    best=C.max(1); arg=C.argmax(1)
    print(f'{k:12s}', ' '.join(f'{cls[i][:6]}:{best[i]:.2f}(c{arg[i]+1})' for i in range(4)))
# varimax on classic PCA loadings (standard Kaiser varimax, raw)
def varimax(Phi, gamma=1.0, q=100, tol=1e-8):
    p,k=Phi.shape; R=np.eye(k); d=0
    for i in range(q):
        d_old=d; L=Phi@R
        u,s,vh=np.linalg.svd(Phi.T@(L**3-(gamma/p)*L@np.diag(np.diag(L.T@L))))
        R=u@vh; d=s.sum()
        if d_old!=0 and d/d_old<1+tol: break
    return Phi@R
M,h=load(meth['PCA classic']); Vm=varimax(M); Vm=Vm/np.linalg.norm(Vm,axis=0)
for c in range(5):
    o=np.argsort(-np.abs(Vm[:,c]))[:4]; print('varimax c',c+1,' '.join(f'{mus[j]} {Vm[j,c]:+.2f}' for j in o))
C=np.abs(W@Vm); print('varimax     ', ' '.join(f'{cls[i][:6]}:{C[i].max():.2f}' for i in range(4)))
