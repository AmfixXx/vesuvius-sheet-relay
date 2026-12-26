"""Verify the actual faces and supported vertices of a trusted Sheet Relay file.

This checker does not use the encoder, decoder or template tables. Run without -O.
Use the same original float32 coordinates and scale. The reference diagonal is TR-BL.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
import tifffile


def read(folder,zero_missing=False):
    folder=Path(folder)
    sides=[tifffile.imread(folder/(k+'.tif')) for k in 'xyz']
    assert all(t.dtype==np.float32 and t.ndim==2 for t in sides)
    xyz=np.stack(sides,-1)
    v=(np.isfinite(xyz)&(xyz>=0)).all(axis=2)
    if zero_missing:
        v &= np.any(xyz!=0,axis=2)
    if (folder/'mask.tif').exists():
        m=tifffile.imread(folder/'mask.tif')
        assert m.shape==v.shape
        v &= m!=0
    scale=json.loads((folder/'meta.json').read_bytes())['scale']
    return xyz,v,np.asarray(scale,float)


def cells(v):
    return v[:-1,:-1]&v[:-1,1:]&v[1:,:-1]&v[1:,1:]


def exact_threshold(values,orig,ends,tol):
    # Recheck scores close to the tolerance as dyadic rationals.
    # All endpoint arrays contain nonnegative finite float32 values.
    limit=Fraction(float(tol))**2
    for row in np.column_stack([p[values] for p in ends]):
        vector=[[Fraction(float(t)) for t in orig[i]] for i in row]
        assert sum(((x+y-u-v)/2)**2 for x,y,u,v in zip(*vector))<=limit


def verify(source,obj,restored,tol=.5,zero_missing=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert np.isfinite(tol) and tol>=0
    m,valid,scale=read(source,zero_missing)
    back,v,s=read(restored)
    assert np.array_equal(scale,s) and valid.shape==v.shape
    h,w=valid.shape
    q=cells(valid)
    assert np.array_equal(q,cells(v))
    support=np.zeros_like(valid)
    for i,j in np.ndindex(2,2):
        support[i:i+h-1,j:j+w-1] |= q
    assert np.array_equal(v,support)
    v=v.ravel()
    orig=m.reshape(-1,3)
    copy=back.reshape(-1,3)
    # A directed edge cancelled by its reverse disappears. In a conforming
    # complex the only uncancelled edges form the outer and hole boundaries.
    # Split the surviving length-two edges into unit edges for that comparison.
    with Path(obj).open('rb') as f:
        f.seek(max(0,f.seek(0,2)-2048))
        tail=f.read().splitlines()[-1]
        assert tail.startswith(b'# sheet-relay-1 ')
        info=json.loads(tail.split(b' ',2)[2])
        nv,nf=info['vertices'],info['faces']
        assert 0<nv<=v.sum() and 0<nf<=2*q.sum()
        assert info['shape']==[h,w] and np.array_equal(info['scale'],scale)
        f.seek(0)
        ids=np.empty(nv,np.int64)
        for start in range(0,nv,16384):
            n=min(16384,nv-start)
            raw=[f.readline()for _ in range(n*3)]
            for j,label in enumerate((b'v ',b'vt ',b'vn ')):
                assert all(row.startswith(label) for row in raw[j::3])
            coords=np.fromstring(b' '.join(row[2:] for row in raw[::3]),sep=' ').reshape(n,3)
            tex=np.fromstring(b' '.join(row[3:] for row in raw[1::3]),sep=' ').reshape(n,2)
            uv=tex*scale
            assert np.max(abs(uv-np.rint(uv)))<1.e-6
            x,y=np.rint(uv).astype(np.int64).T
            assert min(x.min(),y.min())>=0 and x.max()<w and y.max()<h
            assert np.array_equal(tex,np.column_stack((x,y))/scale)
            idx=y*w+x
            assert v[idx].all() and np.array_equal(coords,orig[idx]) and np.array_equal(coords,copy[idx])
            ids[start:start+n]=idx
        assert (np.diff(ids)>0).all()
        explicit=np.zeros_like(v)
        explicit[ids]=True
        found=np.zeros_like(v)
        # Each key encodes a pair of flattened addresses, smaller first.
        edges=np.empty(nf*3,np.int64)
        eps=64*np.finfo(float).eps*max(1.,float(orig[v].max()),tol)
        area=0
        high=0.
        grid_high=0.
        raster_high=0.
        for start in range(0,nf,16384):
            n=min(16384,nf-start)
            raw=[f.readline()for _ in range(n)]
            assert all(row.startswith(b'f ')for row in raw)
            tri=np.fromstring(b' '.join(row[2:] for row in raw).replace(b'/',b' '),dtype=np.int64,sep=' ').reshape(n,3,3)
            assert np.array_equal(tri[:,:,0],tri[:,:,1]) and np.array_equal(tri[:,:,0],tri[:,:,2])
            assert tri.min()>=1 and tri.max()<=nv
            a=ids[tri[:,:,0]-1]
            found[a]=True
            y,x=np.divmod(a,w)
            twice=(x[:,1]-x[:,0])*(y[:,2]-y[:,0])-(x[:,2]-x[:,0])*(y[:,1]-y[:,0])
            assert (twice>0).all()
            area+=int(twice.sum())
            b=np.roll(a,-1,axis=1)
            yy,xx=np.divmod(b,w)
            assert max(abs(x-xx).max(),abs(y-yy).max(),abs((x+y)-(xx+yy)).max())<=2
            key=np.minimum(a,b)*v.size+np.maximum(a,b)
            edges[3*start:3*(start+n)]=np.where(a<b,key,-key).ravel()
            # Dense grid lines are x=k, y=k and x+y=k. Any proper crossing
            # has parameter 1/2 by the span check. Integer reference vertices
            # in a triangle are endpoints or lie halfway along an edge.
            # Exclude an interior lattice point via Pick's formula.
            long=((y+yy)%2==0)&((x+xx)%2==0)
            assert np.array_equal(twice,1+long.sum(1))
            xa,ya=(x+xx)//2,(y+yy)//2
            xb,yb=(x+xx+1)//2,(y+yy+1)//2
            l=ya*w+xb
            r=yb*w+xa
            assert v[l].all() and v[r].all()
            delta=((orig[a].astype(float)+orig[b])-(orig[l].astype(float)+orig[r]))*.5
            err=np.linalg.norm(delta,axis=2)
            if tol>0 and (err>=tol-eps).any():
                exact_threshold(err>=tol-eps,orig,(a,b,l,r),tol)
            if tol==0:
                # A nonnegative binary32 midpoint is exact iff both differences match
                # with an exact addition. TwoSum recovers the rounding residual.
                def two_sum(i,j):
                    p,q=orig[i].astype(float),orig[j].astype(float)
                    s=p+q
                    t=s-p
                    return s,(p-(s-t))+(q-t)
                assert all(np.array_equal(i,j) for i,j in zip(two_sum(a,b),two_sum(l,r)))
            high=max(high,float(err.max()))
            grid_high=max(grid_high,float(err[long].max(initial=0)))
            addr=l[long]
            assert not explicit[addr].any()
            found[addr]=True
            mid=(orig[a[long]].astype(float)+orig[b[long]])*.5
            assert np.array_equal(copy[addr],mid.astype(np.float32))
            offsets=np.linalg.norm(copy[addr].astype(float)-orig[addr],axis=1)
            if tol>0:
                for k in addr[offsets>=tol-eps]:
                    assert sum((Fraction(float(u))-Fraction(float(t)))**2
                               for u,t in zip(copy[k],orig[k]))<=Fraction(float(tol))**2
            raster_high=max(raster_high,float(offsets.max(initial=0)))
        assert f.read()==tail+b'\n' and area==2*q.sum()
        assert np.array_equal(v,found)
        assert max(high,raster_high)<=tol
    # No repeated oriented edge. Matched opposite edges have the exact same endpoints.
    edges.sort()
    assert (np.diff(edges)>0).all()
    cut=np.searchsorted(edges,0)
    neg=-edges[:cut][::-1]
    pos=edges[cut:]
    alone=np.setxor1d(neg,pos,assume_unique=True)
    lo,hi=np.divmod(alone,v.size)
    goes_up=np.isin(alone,pos,assume_unique=True)
    i,j=np.where(goes_up,lo,hi),np.where(goes_up,hi,lo)
    y,x=np.divmod(i,w)
    yy,xx=np.divmod(j,w)
    assert ((x==xx)|(y==yy)).all()
    two=(abs(yy-y)+abs(xx-x)==2)
    starts=np.r_[i,(i[two]+j[two])//2]
    stride=np.sign(j-i)*np.where(y==yy,1,w)
    steps=np.r_[stride,stride[two]]
    actual=starts*v.size+starts+steps
    pad=np.pad(q,1)
    expected=[]
    for dy,dx,off,step in [(-1,0,0,1),(0,1,1,w),(1,0,w+1,-1),(0,-1,w,-w)]:
        rows,cols=np.nonzero(q&~pad[1+dy:h+dy,1+dx:w+dx])
        src=rows*w+cols+off
        expected.append(src*v.size+src+step)
    assert np.array_equal(np.sort(actual),np.sort(np.concatenate(expected)))
    return dict(cells=int(q.sum()),faces=nf,supported=int(v.sum()),boundary_steps=len(actual),
                continuous=high,lattice=grid_high,restored=raster_high)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','obj','restored'):
        p.add_argument(key,type=Path)
    p.add_argument('--tolerance',type=float,required=True)
    p.add_argument('--zero-missing',action='store_true')
    a=p.parse_args()
    print(json.dumps(verify(a.source,a.obj,a.restored,a.tolerance,a.zero_missing)))
