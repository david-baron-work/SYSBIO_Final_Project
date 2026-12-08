import numpy as np, csv, sys
D=sys.argv[1]
f=np.load(D+'/10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz')
m=np.load(D+'/10_jolt_cleaned_orthogonal/olift_fits/factors/mean.npz')
U,V,phi=f['U'],f['V'],f['phi']; Yb=m['Ybar']; mus=[str(x) for x in m['muscles']]
print('keep all:', bool(f['keep'].all()), 'VtV-I max', np.abs(V.T@V-np.eye(5)).max())
names=['WA','prop','ham','TA','SO']
# variance components of u_s: runner, trial-within-runner, cycle-within-trial (balanced nested ANOVA)
N=U.shape[0]; R=N//60
for s in range(5):
    u=U[:,s].reshape(R,2,30)
    gm=u.mean()
    rm=u.mean(axis=(1,2)); tm=u.mean(axis=2)
    ss_r=60*((rm-gm)**2).sum(); ss_t=30*((tm-rm[:,None])**2).sum(); ss_c=((u-tm[:,:,None])**2).sum()
    tot=((u-gm)**2).sum()
    # method-of-moments variance components
    ms_r=ss_r/(R-1); ms_t=ss_t/(R*(2-1)); ms_c=ss_c/(R*2*29)
    s2c=ms_c; s2t=max((ms_t-ms_c)/30,0); s2r=max((ms_r-ms_t)/60,0)
    tv=s2r+s2t+s2c
    print(f'{names[s]:5s} SS shares runner {ss_r/tot:.2f} trial {ss_t/tot:.2f} cycle {ss_c/tot:.2f} | VC shares runner {s2r/tv:.2f} trial {s2t/tv:.2f} cycle {s2c/tv:.2f}')
# projection of mean onto span V
P=V@V.T
num=((P@Yb)**2).sum(axis=1); den=(Yb**2).sum(axis=1)
print('overall ||VV^T Ybar||^2/||Ybar||^2 = %.3f'%(num.sum()/den.sum()))
print(' '.join(f'{mus[j]}:{num[j]/den[j]:.2f}' for j in range(13)))
# FTSVD loadings vs OLIFT
rows=list(csv.DictReader(open(D+'/29_tempted_ftsvd_mefisto/fdm_loadings.csv')))
methods=sorted(set((r['method'],r['sample'],r['R']) for r in rows))
for key in methods:
    comps=sorted(set(int(r['component']) for r in rows if (r['method'],r['sample'],r['R'])==key))
    L=np.zeros((13,len(comps)))
    for r in rows:
        if (r['method'],r['sample'],r['R'])==key:
            L[mus.index(r['muscle']),comps.index(int(r['component']))]=float(r['loading'])
    L=L/np.linalg.norm(L,axis=0)
    C=np.abs(V.T@L)
    best=C.max(axis=1)
    print(key, ' '.join(f'{names[s]}:{best[s]:.2f}(c{comps[C[s].argmax()]})' for s in range(5)))
