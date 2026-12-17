"""Additive counts. Pool points before taking ratios."""
import numpy as np


def counts(y,c,g,mask,tau):
    use=mask & (g>=0)
    y,c,g=y[use],c[use].astype(float),g[use]
    if not np.isfinite(c).all() or np.any((c<0)|(c>1.00001)):
        raise ValueError('Invalid confidence')
    b=np.minimum((c*15).astype(int),14)
    correct=y==g
    accept=c>=tau
    return np.concatenate([np.bincount(g*7+y,minlength=49),
        *[np.bincount(b,weights=w,minlength=15) for w in (None,c,correct)],
        [len(g),accept.sum(),(correct&accept).sum(),c.sum()]]).tolist()


def summary(a):
    cm=a[:49].reshape(7,7)
    n,accepted,correct,conf=a[-4:]
    if n==0:
        return {'points':0}
    union=cm.sum(0)+cm.sum(1)-cm.diagonal()
    iou=[float(x/y) if y else None for x,y in zip(cm.diagonal(),union)]
    return dict(points=int(n),miou=float(np.mean([x for x in iou if x is not None])),
        iou=iou,accuracy=cm.trace()/n,coverage=accepted/n,mean_confidence=conf/n,
        pseudo_accuracy=correct/accepted if accepted else None,
        ece15=np.abs(a[64:79]-a[79:94]).sum()/n)


def collect(probs,masks,g,far,tau):
    pred={}
    for name,p in probs.items():
        c,y=p.max(dim=1)
        pred[name]=(y.cpu().numpy(),c.cpu().numpy())
    out={}
    def add(name,region,mask):
        out[name+'/'+region]=counts(*pred[name],g,mask,tau)
    for name in pred:
        add(name,'all',np.ones(len(g),bool))
        add(name,'far',far)
    common=np.logical_and.reduce(list(masks.values()))
    for name,mask in masks.items():
        base='tta' if name.startswith('gcra') else 'source'
        for suffix,m in [('',mask),('_far',mask&far)]:
            add(name,'transferred'+suffix,m)
            add(base,'before_'+name+suffix,m)
    for name in list(masks)+['source','tta']:
        add(name,'common',common)
        add(name,'common_far',common&far)
    for prefix,base in [('gcra','tta'),('propagation','source')]:
        names=[n for n in masks if n.startswith(prefix)]
        m=np.logical_and.reduce([masks[n] for n in names])
        for name in names+[base]:
            add(name,'common_pose',m)
            add(name,'common_pose_far',m&far)
    return out
