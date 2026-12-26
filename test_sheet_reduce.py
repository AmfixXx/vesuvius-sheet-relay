"""Invariant, boundary, counterexample and exhaustive optimality checks."""
import numpy as np
from itertools import product
import sheet_reduce as sr
import sheet_audit as audit

def validate(x,v,p,tol,mode):
    z,meta=sr.plan(x,v,tol,p,mode)
    cells=sr.complete(v)
    e=audit.compare(z,x,cells,p,tol)
    audit.check_expansion(z,cells)
    assert e['faces']==meta['faces']
    if mode!='outline':assert e['maximum']<=tol and not e['exceed']
    return z,meta

def exact_pair(x,t):
    v=np.ones((3,3),bool)
    z,h=sr.plan(x,v,t)
    best=8
    for i,j in product((i for i in sr.FACES if i<32),repeat=2):
        if i&2!=j&2:continue
        n=len(sr.FACES[i])+len(sr.FACES[j])
        if n>=best:continue
        a=np.array([[[i,j]]],np.uint8)
        if audit.deviations(a,x,t)[0]['maximum']<=t:best=n
    assert h['lower']<=best<=h['faces']
    if h['faces']!=best:
        print('nonoptimal example',x.tolist(),'tolerance',t,'optimal',best,'plan',h,z.tolist())
    return best,h['faces']

def test():
    # A saddle over two mandatory midpoints, third exactly interpolated.
    v=np.ones((3,3),bool)
    x=np.zeros((3,3,3),np.float32)
    x[:,:,2]=100
    x[0,1,2]=98
    x[1,0,2]=102
    z,h=sr.plan(x,v,1.)
    assert z[0,0,0]==7
    for k in (5,21):
        a=np.array([[[k,0]]],np.uint8)
        result,_=audit.deviations(a,x,1.)
        assert result['maximum']==2 and result['nodes_exceed']==0
    rng=np.random.default_rng(945)
    # Exhaust all 3 x 3 validity masks with both possible protection states.
    for i in range(512):
        v=((i>>np.arange(9))&1).astype(bool).reshape(3,3)
        p=sr.complete(v)
        for mask in (p,np.zeros_like(p)):
            validate(x,v,mask,.5,'select')
    n=0
    for H,W in product((2,3,4,5,8,11,26,27),repeat=2):
        y,q=np.indices((H,W))
        a=np.stack([q,y,q*0+27],2).astype('f')
        a+=rng.normal(0,.27,a.shape)
        v=rng.random((H,W))>.04
        p=sr.complete(v)
        r=np.zeros_like(p)
        if p.any():r.ravel()[np.flatnonzero(p)[-1]]=True
        for method in ('block','outline','red','force','select'):
            validate(a,v,r,.5,method)
            n+=1
    s=[exact_pair(rng.integers(-4,5,(3,3,3)).astype('f')*.125,.5)for _ in range(64)]
    print('patterns',len(sr.FACES),'masks',512*2,'other',n,'optimal bounds',len(s),'ties',sum(a==b for a,b in s))

if __name__=='__main__':test()
