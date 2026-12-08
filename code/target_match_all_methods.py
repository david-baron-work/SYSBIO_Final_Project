import numpy as np, csv, sys
D=sys.argv[1]
mus='ME MA FL RF VM VL ST BF TA PL GM GL SO'.split()
t=np.load(D+'/9_jolt_cleaned/nmf/targets.npz'); W=t['modules']; W=W/np.linalg.norm(W,axis=1,keepdims=True); cls=list(t['classes'])
f=np.load(D+'/10_jolt_cleaned_orthogonal/olift_fits/factors/centred_R5.npz'); V=f['V']
groups={}
for fn,mcol,scol in [(D+'/23_splithalf_methods/weights.csv','method','sample'),(D+'/14_splithalf_next/weights.csv','matrix',None)]:
    for r in csv.DictReader(open(fn)):
        key=(r[mcol], r[scol]) if scol else (r[mcol],'')
        if scol and not r[scol].startswith('full'): continue
        if not scol and 'split' in r[mcol]: continue
        groups.setdefault(key,[]).append([float(r[m]) for m in mus])
for k,v in groups.items():
    M=np.array(v).T; M=M/np.linalg.norm(M,axis=0)
    C=np.abs(W@M); O=np.abs(V.T@M)
    print(f'{str(k):45s} targets', ' '.join(f'{cls[i][:5]}:{C[i].max():.2f}' for i in range(4)), '| SO-alone best |cos| w OLIFT soleus %.2f'%O[4].max())
rows=list(csv.DictReader(open(D+'/29_tempted_ftsvd_mefisto/fdm_loadings.csv')))
for key in sorted(set((r['method'],r['sample'],r['R']) for r in rows)):
    comps=sorted(set(int(r['component']) for r in rows if (r['method'],r['sample'],r['R'])==key))
    L=np.zeros((13,len(comps)))
    for r in rows:
        if (r['method'],r['sample'],r['R'])==key: L[mus.index(r['muscle']),comps.index(int(r['component']))]=float(r['loading'])
    L=L/np.linalg.norm(L,axis=0); C=np.abs(W@L)
    print(key,'targets',' '.join(f'{cls[i][:5]}:{C[i].max():.2f}' for i in range(4)))
