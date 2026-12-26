"""Reduce a float32 TIFXYZ sheet and write a Wavefront OBJ at original metric UVs.

Run with Python 3, NumPy and tifffile, with sheet_reduce.py beside this file.
The optional protection mask marks *cells*, not vertices. Coordinates are in the
source XYZ units. No infill, reorientation, smoothing or change of scale.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile
import sheet_reduce as sr


def read_grid(folder):
    folder=Path(folder)
    meta=json.loads((folder/'meta.json').read_bytes())
    scale=np.array(meta['scale'],dtype=np.float64)
    if scale.shape!=(2,) or not np.isfinite(scale).all() or scale.min()<=0:
        raise ValueError('meta.json needs positive finite [sx,sy]')
    axes=[tifffile.imread(folder/(k+'.tif')) for k in 'xyz']
    if any(t.ndim!=2 or t.dtype!=np.float32 for t in axes):
        raise ValueError('expected three 2D float32 rasters')
    xyz=np.stack(axes,axis=2)
    valid=np.isfinite(xyz).all(2)
    sentinel=xyz==-1
    if (valid & sentinel.any(2) & ~sentinel.all(2)).any():
        raise ValueError('partial sentinel, resolve the vertex mask first')
    valid &= ~sentinel.any(2)
    mask=folder/'mask.tif'
    if mask.exists():
        a=tifffile.imread(mask)
        if a.shape!=valid.shape or a.dtype.kind not in 'bu':
            raise ValueError('invalid mask.tif, expected 2D unsigned or binary vertex mask')
        valid &= a!=0
    return xyz,valid,scale


def plan_for_import(xyz,valid,tolerance,protect=None,force=False):
    """Also bound the error from storing skipped midpoints on a float32 raster.

    Applies to metric UVs aligned to the original grid, same resolution, no
    additional resampling. Does not restore vertices discarded by raster rules.
    """
    t=float(tolerance)
    if not np.isfinite(t) or t<0 or xyz.dtype!=np.float32:
        raise ValueError('require finite, nonnegative tolerance and float32 XYZ')
    params=sr.prepare(xyz,valid,t,protect)
    _,full,_,_,hard,_=params
    pos=xyz.reshape(-1,3)
    extra=0
    for j in sr.batches(full):
        z=pos[sr.six(j,xyz.shape[1],full.shape[1])]
        mid=z[:,:3]*np.float32(.5)+z[:,[1,2,0]]*np.float32(.5)
        err=mid.astype(np.float64)-z[:,3:]
        if not np.isfinite(err).all():
            raise ValueError('nonfinite midpoint in float32')
        bits=(np.einsum('ijk,ijk->ij',err,err)>t*t)@sr.BITS
        extra+=int(sr.POP[bits&~hard.ravel()[j]].sum())
        hard.ravel()[j] |= bits
    z,d=sr._solve(params,'force' if force else 'select')
    d['extra_edge_incidences']=extra
    return z,d


def surface_normals(xyz,codes):
    """Area weighted normal, with an explicit count of zero vectors."""
    w=xyz.shape[1]
    pos=xyz.reshape(-1,3)
    accum=np.zeros((len(pos),3),np.float64)
    used=np.zeros(len(pos),bool)
    degenerate=0
    for t,_ in sr.triangles(codes,w):
        p=pos[t].astype(np.float64)
        n=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        degenerate+=int((np.einsum('ij,ij->i',n,n)<=1e-20).sum())
        used[t]=True
        for k in range(3):
            np.add.at(accum,t[:,k],n)
    ids=np.flatnonzero(used)
    if not len(ids):
        raise ValueError('no complete four-corner cell')
    n=accum[ids]
    lengths=np.linalg.norm(n,axis=1)
    if not np.isfinite(lengths).all():
        raise ValueError('invalid normal')
    bad=lengths<=1e-10
    n[bad]=[0.,0.,1.]
    n/=np.where(bad,1.,lengths)[:,None]
    return ids,n,dict(fallback_normals=int(bad.sum()),degenerate_faces=degenerate)


def write_obj(file,xyz,scale,codes):
    """Use one-based matched v/vt/vn indices. Never overwrite an existing file."""
    file=Path(file)
    h,w=xyz.shape[:2]
    ids,n,stats=surface_normals(xyz,codes)
    index=np.zeros(h*w,np.int32)
    index[ids]=np.arange(1,len(ids)+1,dtype=np.int32)
    pos=xyz.reshape(-1,3)
    faces=0
    with file.open('xb',buffering=2**20) as fp:
        for i in range(0,len(ids),16384):
            v=ids[i:i+16384]
            y,x=np.divmod(v,w)
            a=np.column_stack((pos[v],x/scale[0],y/scale[1],n[i:i+len(v)]))
            # Seventeen significant digits preserve the promoted coordinates in binary64.
            fp.write(''.join('v %.17g %.17g %.17g\nvt %.17g %.17g\nvn %.9g %.9g %.9g\n'%q
                             for q in map(tuple,a.tolist())).encode('ascii'))
        for t,_ in sr.triangles(codes,w,8192):
            f=index[t]
            if not f.min():
                raise ValueError('unindexed vertex')
            fp.write(''.join(f'f {i}/{i}/{i} {j}/{j}/{j} {k}/{k}/{k}\n'
                             for i,j,k in f.tolist()).encode('ascii'))
            faces+=len(t)
    return dict(**stats,vertices=len(ids),triangles=faces,bytes=file.stat().st_size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--tolerance',type=float,required=True,help='XYZ error in source coordinate units')
    parser.add_argument('--protect',type=Path,help='optional H-1 by W-1 TIFF, nonzero marks a full cell')
    a=parser.parse_args()
    xyz,v,s=read_grid(a.source)
    protected=None if a.protect is None else tifffile.imread(a.protect)!=0
    z,meta=plan_for_import(xyz,v,a.tolerance,protected)
    r=write_obj(a.output,xyz,s,z)
    print(json.dumps(dict(**meta,**r,dense=2*int(sr.complete(v).sum()),tolerance=a.tolerance)))


if __name__=='__main__':
    main()
