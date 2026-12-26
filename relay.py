"""Sheet Relay. Compact a TIFXYZ sheet or restore its supported grid from an
unchanged Relay OBJ. Only the original, trusted output of pack() is supported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import uuid
import numpy as np
import tifffile
import sheet_reduce as sr
import sheet_obj as so

MARK=b'# sheet-relay-1 '
def require(test,reason):
    if not test:
        raise ValueError(reason)
def canonical(info):
    return json.dumps(info,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')
def mask_hash(mask):
    return hashlib.sha256(canonical(list(mask.shape))+np.packbits(mask).tobytes()).hexdigest()
def vertices(q):
    h,w=q.shape
    v=np.zeros((h+1,w+1),bool)
    for i,j in np.ndindex(2,2):
        v[i:i+h,j:j+w]|=q
    return v
def pack(source,obj,tol,protect=None,force=False,zero_missing=False):
    """Emit a normal OBJ. One trailing comment records the original raster frame."""
    xyz,valid,scale=so.read_grid(source)
    if zero_missing:
        valid &= (xyz!=0).any(2)
    require(not (xyz[valid]<0).any(),'require nonnegative XYZ or -1 triplet')
    require(valid.size<2**31,'grid too large for 32-bit vertex indices')
    require(np.isfinite(tol) and 0<=tol<=1.e9,'invalid tolerance')
    cells=sr.complete(valid)
    require(cells.any(),'no complete cells')
    codes,plan=so.plan_for_import(xyz,valid,tol,protect,force)
    desc=so.write_obj(obj,xyz,scale,codes)
    with Path(obj).open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    info=dict(shape=list(valid.shape),scale=scale.tolist(),vertices=desc['vertices'],
              faces=desc['triangles'],cells=mask_hash(cells),payload=digest,tolerance=tol)
    info['check']=hashlib.sha256(canonical(info)).hexdigest()
    with Path(obj).open('ab') as f:
        f.write(MARK+canonical(info)+b'\n')
    return dict(**desc,**plan,bytes_total=Path(obj).stat().st_size,
                dense=2*int(cells.sum()),unsupported=int((valid&~vertices(cells)).sum()),
                shape=info['shape'],tolerance=tol,force=bool(force)),codes

def footer(f):
    f.seek(0,2)
    size=f.tell()
    f.seek(max(0,size-2048))
    meta=f.read().splitlines()[-1]
    require(meta.startswith(MARK),'expected a Sheet Relay OBJ with footer intact')
    info=json.loads(meta[len(MARK):])
    check=info.pop('check',None)
    require(hashlib.sha256(canonical(info)).hexdigest()==check,'modified Relay footer')
    f.seek(0)
    return info,meta+b'\n'
def decode(obj,check_normals=True):
    """Read the actual face list without the planner or its triangulation tables.

    All triangles are contained in a right triangle of leg length two.
    Its six grid points lie on the boundary. The only possible omitted
    grid addresses on an emitted triangle are integer edge midpoints.
    """
    with Path(obj).open('rb',buffering=2**20) as f:
        info,last=footer(f)
        h,w=info['shape']
        scale=np.asarray(info['scale'],float)
        n=info['vertices']
        nf=info['faces']
        require(min(h,w)>=2 and 3<=n<=h*w<2**31 and 1<=nf<=2*h*w,'invalid dimensions')
        require(scale.shape==(2,) and np.isfinite(scale).all() and (scale>0).all(),'invalid scale')
        sha=hashlib.sha256()
        grid=np.full((h*w,3),-1,np.float32)
        ids=np.empty(n,np.int32)
        seen=np.zeros(n,bool)
        if check_normals:
            normal=np.zeros((n,3),np.float64)
            given=np.empty_like(normal)
        for start in range(0,n,32768):
            count=min(n-start,32768)
            b=b''.join(f.readline() for _ in range(3*count))
            sha.update(b)
            d=np.fromstring(b.replace(b'vn ',b' ').replace(b'vt ',b' ').replace(b'v ',b' '),sep=' ').reshape(count,8)
            require(np.isfinite(d).all()and (d[:,:3]>=0).all(),'invalid coordinates')
            pos=d[:,3:5]*scale
            require(np.abs(pos-np.rint(pos)).max()<1.e-5,'UV is not aligned to source pixels')
            x,y=np.rint(pos).astype('i8').T
            require(x.min()>=0 and x.max()<w and y.min()>=0 and y.max()<h,'address outside frame')
            addr=y*w+x
            require((np.diff(addr)>0).all()and (start==0 or ids[start-1]<addr[0]),'UV collision or reordering')
            ids[start:start+count]=addr
            grid[addr]=d[:,:3]
            require(np.array_equal(grid[addr],d[:,:3]),'loss of XYZ precision')
            if check_normals:given[start:start+count]=d[:,5:]
        area=0
        for start in range(0,nf,32768):
            count=min(nf-start,32768)
            b=b''.join(f.readline() for _ in range(count))
            sha.update(b)
            p=np.fromstring(b.replace(b'f ',b' ').replace(b'/',b' '),dtype=np.int32,sep=' ').reshape(count,3,3)
            require(p.min()>=1 and p.max()<=n and (p==p[:,:,:1]).all(),'bad indices')
            tri=p[:,:,0]-1
            seen[tri]=True
            ij=ids[tri]
            y,x=np.divmod(ij,w)
            a=(x[:,1]-x[:,0])*(y[:,2]-y[:,0])-(x[:,2]-x[:,0])*(y[:,1]-y[:,0])
            require((a>0).all() and (np.ptp(x,axis=1)<=2).all() and (np.ptp(y,axis=1)<=2).all(),'bad oriented UV span')
            area+=int(a.sum())
            if check_normals:
                pt=grid[ij].astype(float)
                cn=np.cross(pt[:,1]-pt[:,0],pt[:,2]-pt[:,0])
                for i in range(3):np.add.at(normal,tri[:,i],cn)
            for i,j in ((0,1),(1,2),(2,0)):
                mid=((x[:,i]^x[:,j])&1 | (y[:,i]^y[:,j])&1)==0
                u,v=ij[mid,i],ij[mid,j]
                address=u+(v-u)//2
                value=grid[u]*np.float32(.5)+grid[v]*np.float32(.5)
                known=grid[address,0]>=0
                require(np.array_equal(grid[address[known]],value[known]),'inconsistent shared edge')
                grid[address]=value
        require(f.read()==last and sha.hexdigest()==info['payload'],'modified OBJ payload')
        require(seen.all(),'isolated OBJ vertex')
        if check_normals:
            lengths=np.linalg.norm(normal,axis=1)
            bad=lengths<=1.e-10
            normal[~bad]/=lengths[~bad,None]
            normal[bad]=[0.,0.,1.]
            require(np.max(np.abs(given-normal))<2.e-8,'normal does not agree with indexed faces')
    grid=grid.reshape(h,w,3)
    v=grid[:,:,0]>=0
    q=sr.complete(v)
    require(np.isfinite(grid).all()and mask_hash(q)==info['cells'] and area==2*int(q.sum()),'cell mask or area mismatch')
    require(np.array_equal(vertices(q),v),'unreferenced vertex')
    return grid,v,scale,info

def restore(obj,destination,via=None):
    """Optionally audit a native import before closing its boundary. No source XYZ."""
    grid,v,scale,info=decode(obj)
    n=0
    if via is not None:
        a,b,s=so.read_grid(via)
        require(np.array_equal(scale,s),'different import scales')
        yy,xx=np.where(v)
        sl=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
        expect=np.zeros_like(v)
        expect[1:,:-1]=sr.complete(v)
        require(np.array_equal(expect[sl],b),'unexpected raster rule or crop')
        require(np.array_equal(a[b],grid[sl][b]),'imported XYZ differ at shared addresses')
        n=int(v.sum()-b.sum())
    dest=Path(destination)
    dest.mkdir(exist_ok=False)
    for i,k in enumerate('xyz'):
        tifffile.imwrite(dest/(k+'.tif'),grid[:,:,i],metadata=None)
    box=[grid[v].min(0).tolist(),grid[v].max(0).tolist()]
    meta=dict(format='tifxyz',type='seg',scale=scale.tolist(),bbox=box,uuid=str(uuid.uuid4()))
    with (dest/'meta.json').open('x',encoding='utf8') as f:
        json.dump(meta,f,indent=2)
    return dict(vertices=int(v.sum()),cells=int(sr.complete(v).sum()),closed=n if via else None)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='mode',required=True)
    packer=cmd.add_parser('pack',help='create a new OBJ')
    packer.add_argument('source',type=Path)
    packer.add_argument('obj',type=Path)
    packer.add_argument('--tolerance',type=float,required=True)
    packer.add_argument('--force',action='store_true',help='fully refine parents failing the interior test')
    packer.add_argument('--zero-missing',action='store_true',help='treat XYZ (0,0,0) as missing')
    packer.add_argument('--protect',type=Path,help='optional H-1 by W-1 TIFF of protected cells')
    restorer=cmd.add_parser('restore',help='recover supported grid nodes from an unchanged Relay OBJ')
    restorer.add_argument('obj',type=Path)
    restorer.add_argument('destination',type=Path)
    restorer.add_argument('--via',type=Path,help='also verify a native source-scale import before closing its boundary')
    a=parser.parse_args()
    if a.mode=='pack':
        mask=None if a.protect is None else tifffile.imread(a.protect)!=0
        stats,_=pack(a.source,a.obj,a.tolerance,mask,a.force,a.zero_missing)
    else:
        stats=restore(a.obj,a.destination,a.via)
    print(json.dumps(stats))
if __name__=='__main__':main()
