"""Audit indexed templates via a second construction of their planar overlay."""
import numpy as np
from itertools import product
from fractions import Fraction as F
from collections import Counter
import sheet_reduce as sr

# Independent XY ordering of the source triangle and three edge midpoints.
XY=((0,0),(2,0),(0,2),(1,0),(1,1),(0,1))
REF=((5,0,3),(4,3,1),(2,5,4),(5,3,4))

def det(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def edges(sub):
    for tri in sub:
        for i,j in zip(tri,tri[1:]+tri[:1]):
            yield XY[i],XY[j]

def boundary(sub):
    count=Counter()
    for a,b in edges(sub):
        h=max(abs(b[0]-a[0]),abs(b[1]-a[1]))
        points=[a,b]
        if h==2 and all((a[i]+b[i])%2==0 for i in [0,1]):
            points.insert(1,tuple((a[i]+b[i])//2 for i in [0,1]))
        for p,q in zip(points,points[1:]):
            if count[q,p]:
                count[q,p]-=1
            else:
                count[p,q]+=1
    return +count

def weights(sub,p):
    hit=set()
    for tri in sub:
        a,b,c=(XY[k]for k in tri)
        area=det(a,b,c)
        assert area>0
        w=det(p,b,c),det(a,p,c),det(a,b,p)
        if min(w)>=0:
            row=[F(0)]*6
            for k,v in zip(tri,w):
                row[k]=F(v,area)
            hit.add(tuple(row))
    assert len(hit)==1
    return hit.pop()

def check_geometry():
    assert np.array_equal(sr.LOCAL[:,::-1],XY)
    res={}
    for code,sub in sr.FACES.items():
        ref=REF if code<32 else tuple(t for j,t in enumerate(REF)if code&(1<<j))
        assert boundary(sub)==boundary(ref)
        assert len(sub)==sr.COUNT[code] and all(tuple(sr.TRI[code,j])==t for j,t in enumerate(sub))
        assert all(det(*(XY[k] for k in tri))>0 for tri in sub)
        if code>=32 or code==7:
            assert {tuple(sorted(t))for t in sub}=={tuple(sorted(t))for t in ref}
            continue
        assert sum(1<<(i-3)for i in {v for t in sub for v in t}if i>=3)==code&7
        pts=set(XY)
        for (a,b),(c,d) in product(edges(sub),edges(ref)):
            if det(a,b,c)*det(a,b,d)<0 and det(c,d,a)*det(c,d,b)<0:
                t=F(det(c,d,a),det(c,d,a)-det(c,d,b))
                pts.add(tuple(a[k]+t*(b[k]-a[k]) for k in range(2)))
        diff=[]
        for p in sorted(pts):
            coeff=[u-v for u,v in zip(weights(sub,p),weights(ref,p))]
            if any(coeff):
                diff.append((tuple(map(float,p)),list(map(float,coeff))))
        res[code]=diff
    return res

OVERLAY=check_geometry()

def audit_domain(z,cells,protect):
    assert z.dtype==np.uint8 and z.shape==((cells.shape[0]+1)//2,(cells.shape[1]+1)//2,2)
    assert np.isin(z,list(sr.FACES)).all()
    partial=z>=32
    assert np.array_equal(partial[...,0],partial[...,1])
    decoded=np.where(partial,z-32,15)
    reconstruct=np.zeros((z.shape[0]*2,z.shape[1]*2,2),np.uint8)
    for i,tri in enumerate(REF):
        for d in (0,1):
            t=np.array([XY[k] for k in tri])
            if d:t=2-t
            x,y=t.sum(0)//3
            k=int(t.sum()>3*(x+y+1))
            reconstruct[y::2,x::2,k]=(decoded[...,d]>>i)&1
    for side in range(2):
        part=reconstruct[...,side]
        assert int(part.sum())==int(cells.sum())
        assert np.array_equal(part[:len(cells),:cells.shape[1]],cells)
    a,b=z[...,0],z[...,1]
    for l,r,k in [(a,b,2),(a[1:],b[:-1],1),(a[:,1:],b[:,:-1],4)]:
        def long(x):
            return (x<32)&((x&k)==0)
        def ends(x):
            return ((x<32)&((x&k)!=0))|((x>32)&((x&{1:3,2:6,4:5}[k])!=0))
        assert not np.any((long(l)&ends(r))|(long(r)&ends(l)))
    y,x=np.where(protect)
    for i,j in product((-1,0,1),repeat=2):
        yy,xx=y+i,x+j
        keep=(yy>=0)&(xx>=0)&(yy<len(cells))&(xx<cells.shape[1])
        q=z[yy[keep]//2,xx[keep]//2]
        assert ((q==7)|(q>=32)).all()
    return int(reconstruct.sum())

def deviations(z,xyz,tol,track=False):
    """Compute each supremum with the independent overlay, no optimizer tables."""
    hi=0.
    who=None
    ntot=point=count=hidden=0
    sup=np.zeros(z.size,np.float64) if track else None
    w=xyz.shape[1]
    pos=xyz.reshape(-1,3)
    for code,info in OVERLAY.items():
        uv,coeff=zip(*info)
        b=np.array(coeff)
        node=[p in XY for p in uv]
        ids=np.flatnonzero(z==code)
        ntot+=len(ids)
        for k in range(0,len(ids),32768):
            j=ids[k:k+32768]
            y,x,d=np.unravel_index(j,z.shape)
            dx,dy=np.array(XY).T
            u,v=2*x[:,None]+dx,2*y[:,None]+dy
            odd=d==1
            u[odd]+=2-2*dx
            v[odd]+=2-2*dy
            g=pos[u+w*v].astype(np.float64)
            a=b@g
            e=np.einsum('ijk,ijk->ij',a,a)
            assert np.isfinite(e).all()
            r=e.max(1)
            p=e[:,node].max(1)
            count+=int((r>tol*tol).sum())
            point+=int((p>tol*tol).sum())
            hidden+=int((r>p).sum())
            if track:sup[j]=np.sqrt(r)
            i=int(r.argmax())
            if hi<r[i]:
                top=int(e[i].argmax())
                hi=float(r[i])
                who=[int(y[i]),int(x[i]),int(d[i]),int(code),list(uv[top]),float(p[i]**.5)]
    return dict(maximum=hi**.5,at=who,exceed=count,nodes_exceed=point,
                interior_larger=hidden,reduced=ntot),sup

def compare(z,xyz,cells,protect,tol):
    fine=audit_domain(z,cells,protect)
    err,_=deviations(z,xyz,tol)
    freq=np.bincount(z.ravel(),minlength=48)
    count=sum(int(freq[i])*len(t) for i,t in sr.FACES.items())
    return dict(reference=fine,faces=count,hist=freq.tolist(),**err)

def check_expansion(z,cells):
    w=cells.shape[1]+1
    emitted=0
    for t,parent in sr.triangles(z,w):
        assert np.min(t)>=0 and np.max(t)<(len(cells)+1)*w
        y,x=np.divmod(t,w)
        dx,dy=x[:,1:]-x[:,:1],y[:,1:]-y[:,:1]
        areas=dx[:,0]*dy[:,1]-dx[:,1]*dy[:,0]
        assert np.all(areas>0)
        emitted+=int(areas.sum())
        i,j,d=np.unravel_index(parent,z.shape)
        xx=x-2*j[:,None]
        yy=y-2*i[:,None]
        assert np.all((xx>=0)&(xx<=2)&(yy>=0)&(yy<=2))
        assert np.all(np.where(d[:,None],xx+yy>=2,xx+yy<=2))
    assert emitted==2*cells.sum()
