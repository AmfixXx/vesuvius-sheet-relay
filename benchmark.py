"""Optional benchmark on user-supplied copies. Never modify the source directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from relay import pack,restore,so,sr,vertices,require
import sheet_audit as sa

def checksum(file):
    with Path(file).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def edge_control(xyz,valid,tol,budget):
    """Split longest-error midpoints first, respecting the same boundary.
    At two splits choose the better of the two interior medians. No repair pass.
    """
    cells=sr.complete(valid)
    present=sr.cover(cells)
    full=np.repeat((present.sum(2)==30)[...,None],2,axis=2)
    m=np.zeros_like(present)
    m[(~full)&(present!=0)]=7
    sr.union_edges(m)
    e2,d2,_=sr.metrics(xyz,full,tol)
    base=int(sr.POP[present[~full]].sum())+int(full.sum())+int(sr.POP[m[full]].sum())
    room=budget-base
    require(room>=0,'insufficient budget for fixed domain')
    yy,xx,tt=np.nonzero(full)
    # Opposite halves have the same ordering of top/bottom, diagonal, left/right.
    left=[];cost=[]
    for i,(dy,dx) in enumerate(((1,0),(0,0),(0,1))):
        y1=yy+dy*(2*tt-1)
        x1=xx+dx*(2*tt-1)
        beside=(y1>=0)&(x1>=0)&(y1<full.shape[0])&(x1<full.shape[1])
        j=np.where(beside)[0]
        beside[j]=full[y1[j],x1[j],1-tt[j]]
        use=((tt==0)|~beside)&((m[yy,xx,tt]&(1<<i))==0)
        left.append(((yy[use]*full.shape[1]+xx[use])*2+tt[use])*3+i)
        cost.append(1+beside[use].astype('i4'))
    del yy,xx,tt
    idx=np.concatenate(left)
    price=np.concatenate(cost)
    order=np.argsort(-e2.ravel()[idx],kind='stable')
    cumulative=np.cumsum(price[order])
    end=int(np.searchsorted(cumulative,room,side='right'))
    u=order[:end]
    if end and cumulative[end-1]!=room or not end and room:
        rest=np.flatnonzero(price[order[end:]]==1)
        if rest.size:u=np.append(u,order[end+rest[0]])
    take=idx[u]
    np.bitwise_or.at(m.ravel(),take//3,sr.BITS[take%3])
    sr.union_edges(m)
    z,_=sr.choose(m,full,d2,tol)
    z=sr.join(z,full,present)
    require(budget-1<=int(sr.COUNT[z].sum())<=budget,'budget mismatch')
    return z

def stats(xyz,v,back,b):
    qa=sr.complete(v)
    qb=sr.complete(b)
    expected=vertices(qa)
    common=expected&b
    d=np.linalg.norm(xyz[common].astype('d')-back[common],axis=1)
    return dict(cells=int(qb.sum()),missing=int((qa&~qb).sum()),invented=int((qb&~qa).sum()),
                lost_vertices=int((expected&~b).sum()),new_vertices=int((b&~expected).sum()),
                shared=int(common.sum()),maximum=float(d.max(initial=0)),over_half=int((d>.5).sum()))

def readback(folder,xyz,v,scale):
    back,mask,sc=so.read_grid(folder)
    require(mask.shape==v.shape and np.array_equal(scale,sc),'frame mismatch')
    return stats(xyz,v,back,mask)

def native_grid(folder,obj,xyz,v,scale):
    back,b,s=so.read_grid(folder)
    require(np.array_equal(s,scale),'scale mismatch')
    count=0
    bounds=np.array([np.inf,np.inf,-np.inf,-np.inf])
    with obj.open('rb',buffering=2**20)as f:
        while packet:=f.read(4<<20):
            packet+=f.readline()
            lines=packet.splitlines()
            count+=sum(x.startswith(b'f ')for x in lines)
            raw=b' '.join(x[3:]for x in lines if x.startswith(b'vt '))
            if raw:
                u=np.fromstring(raw,sep=' ').reshape(-1,2)*scale
                require(np.max(np.abs(u-u.round()))<1e-4,'UV off lattice')
                bounds[:2]=np.minimum(bounds[:2],u.min(0))
                bounds[2:]=np.maximum(bounds[2:],u.max(0))
    x0,y0,x1,y1=bounds.round().astype(int)
    require(0<=x0<x1<v.shape[1] and 0<=y0<y1<v.shape[0] and b.shape==(1+y1-y0,1+x1-x0),'crop mismatch')
    padded=np.full_like(xyz,-1)
    observed=np.zeros_like(v)
    sl=np.s_[y0:y1+1,x0:x1+1]
    padded[sl]=back
    observed[sl]=b
    return dict(**stats(xyz,v,padded,observed),triangles=count,uv_box=bounds.tolist())

def measure(source,work,arm,execute=None,tol=.5):
    m,v,scale=so.read_grid(source)
    q=sr.complete(v)
    obj=work/'plate.obj'
    imported=work/'native'
    native=arm in ('dense','step2')
    t=time.perf_counter()
    if native:
        require(execute is not None,'provide VC3D executable paths')
        execute('vc_tifxyz2obj',source,obj,'--no-inpaint','--keep='+('100'if arm=='dense'else'25'))
        extra={}
    else:
        extra,codes=pack(source,obj,tol,force=arm=='force')
    export_time=time.perf_counter()-t
    record=dict(arm=arm,source_cells=int(q.sum()),source_valid=int(v.sum()),source_supported=int(vertices(q).sum()),
                bytes=obj.stat().st_size,sha256=checksum(obj),export_s=export_time,details=extra)
    if execute is not None:
        t=time.perf_counter()
        execute('vc_obj2tifxyz',obj,imported,'--tifxyz-source='+str(source))
        record['import_s']=time.perf_counter()-t
        record['native_import']=native_grid(imported,obj,m,v,scale)
    if not native:
        closed=work/'closed'
        t=time.perf_counter()
        record['restore']=restore(obj,closed,imported if execute else None)
        record['restore_s']=time.perf_counter()-t
        record['closed']=readback(closed,m,v,scale)
        for label,z in [('output',codes),('ranked',edge_control(m,v,tol,extra['triangles']))]:
            info=sa.compare(z,m,q,np.zeros_like(q),tol)
            sa.check_expansion(z,q)
            record[label]=info
        require(record['output']['faces']==extra['triangles'],'face mismatch')
    return record

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--bin',type=Path,help='trusted VC3D CLI tools directory, optional')
    a=p.parse_args()
    if not __debug__:raise SystemExit('run without -O so that the audit assertions are active')
    def execute(tool,*args):
        import os
        exe=(a.bin/(tool+('.exe' if os.name=='nt' else ''))).resolve(strict=True)
        subprocess.run([exe,*args],check=True,cwd=exe.parent,stdout=subprocess.DEVNULL)
    for arm in (['dense','step2'] if a.bin else [])+['select','force']:
        with tempfile.TemporaryDirectory()as d:
            print(json.dumps(measure(a.source.resolve(),Path(d),arm,execute if a.bin else None)),flush=True)
