"""Model-free directed 1-NN semantic agreement. ROOT REPORT LABEL_ZIP MAPPING OUTPUT."""
from pathlib import Path
import json, sys, zipfile
import numpy as np
from scipy.spatial import cKDTree
import yaml
from pose08 import load

root,report,archive,mapping,out = map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
z=zipfile.ZipFile(archive)
suma=out/'suma.txt'
suma.write_bytes(z.read('dataset/sequences/08/poses.txt'))
poses,pairs=load(root,report,suma)
lut=np.full(65536,-2)
for k,v in yaml.safe_load(mapping.read_text())['learning_map'].items():
    lut[k]=v
cache={}
rows=[]
valid=0
for t in range(200):
    x=np.fromfile(root/f'velodyne/{t:06d}.bin','<f4').reshape(-1,4)[:,:3].astype(float)
    g=lut[np.frombuffer(z.read(f'dataset/sequences/08/labels/{t:06d}.label'),'<u4')&65535]
    assert len(g)==len(x) and g.min()>=-1
    valid+=int((g>=0).sum())
    r=np.linalg.norm(x,axis=1)
    cache[t]=(x[r<20],g[r<20])
    cache.pop(t-46,None)
    if t not in pairs: continue
    s=pairs[t]
    src,labels=cache[s]
    far=(r>25)&(g>=0)
    y=g[far]
    matches=[]
    for p in poses.values():
        a=np.linalg.inv(p[t])@p[s]
        tree=cKDTree(src@a[:3,:3].T+a[:3,3])
        d,i=tree.query(x[far],distance_upper_bound=.30,workers=2)
        matches.append(np.r_[labels,-1][i])
    m=np.array(matches)
    common=(m>=0).all(0)
    row=[s,t,len(y),int(common.sum())]
    for pred in m:
        row.extend([int((pred>=0).sum()),int((pred==y).sum()),int(((pred==y)&common).sum())])
    rows.append(row)
    if t%25==0: print(t,flush=True)
assert valid==23358158
header='s,t,valid_far,common,'+','.join(k+'_'+m for k in poses for m in ['valid','agree','common_agree'])
np.savetxt(out/'semantic.csv',rows,fmt='%d',delimiter=',',header=header,comments='')
print(valid,dict(zip(header.split(','),np.sum(rows,axis=0).tolist())))
