"""Deterministic checks. No external data or network access."""
from pathlib import Path
import tempfile
import numpy as np
import tifffile
import json
from relay import pack,restore,so,sr,vertices,decode
import sheet_audit as sa

def example(folder,xyz,scale,mask=None):
    folder.mkdir()
    for i,k in enumerate("xyz"):
        tifffile.imwrite(folder/(k+".tif"),xyz[:,:,i],metadata=None)
    if mask is not None:tifffile.imwrite(folder/"mask.tif",mask.astype('u1'),metadata=None)
    (folder/"meta.json").write_text(json.dumps(dict(scale=scale,format='tifxyz',type='seg')),encoding='utf8')
def reject(fn):
    try:fn()
    except (ValueError,FileExistsError):return
    raise AssertionError('missing refusal')
def test():
    sa.check_geometry()
    rng=np.random.default_rng(1283)
    count=0
    with tempfile.TemporaryDirectory()as name:
        d=Path(name)
        for h,w in ((7,7),(8,9),(22,18),(33,29),(2,2),(4,17)):
            for mode in range(4):
                y,x=np.indices((h,w))
                xyz=np.stack([x*4+10,y*8+9,7000+x*.4+y*.2],-1).astype('f')
                valid=np.ones((h,w),bool)
                if h>2:
                    if mode==0:valid[h//2,w//2]=False
                    if mode==1:
                        valid[:1]=False
                        valid[:,:2]=False
                        valid[0,0]=True
                    if mode==2:valid[1:-1:2,2:-2:3]=False
                    if mode==3:valid[1:-1,2:-2]=rng.random((h-2,w-4))>.15
                if mode>=2:xyz+=rng.normal(0,.35,xyz.shape).astype('f')
                orig=d/str(count)
                grid=xyz.copy()
                if mode in (0,1):grid[~valid]=-1
                if mode==3:grid[~valid]=0
                scale=[.25,.25] if mode==0 else [.1,.41]
                example(orig,grid,scale,valid if mode==2 else None)
                cells=sr.complete(valid)
                for forced in (False,True):
                    obj=d/(str(count)+'.obj')
                    dest=d/(str(count)+'.tifxyz')
                    protection=np.zeros_like(cells)
                    if mode==3:protection[len(cells)//2]=cells[len(cells)//2]
                    info,z=pack(orig,obj,.5,protection,forced,mode==3)
                    assert sa.compare(z,xyz,cells,protection,.5)['exceed']==0
                    a,m,s,meta=decode(obj)
                    assert np.array_equal(vertices(cells),m) and np.array_equal(sr.complete(m),cells)
                    assert np.array_equal(scale,s) and np.linalg.norm(xyz[m].astype(float)-a[m],axis=1).max()<=.5
                    yy,xx=np.where(m)
                    sl=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
                    half=np.zeros_like(m)
                    half[1:,:-1]=cells
                    fp=d/(str(count)+'.native')
                    example(fp,np.where(half[...,None],a,-1)[sl],scale)
                    restore(obj,dest,fp)
                    b,written,ss=so.read_grid(dest)
                    assert np.array_equal(b,a)and np.array_equal(m,written)and np.array_equal(ss,s)
                    reject(lambda:restore(obj,dest))
                    reject(lambda:pack(orig,obj,.5))
                    changed=d/(str(count)+'.altered.obj')
                    changed.write_bytes(obj.read_bytes().replace(b'vn ',b'vn  ',1))
                    reject(lambda:decode(changed))
                    header=d/(str(count)+'.framed.obj')
                    header.write_bytes(obj.read_bytes().replace(b'"tolerance":0.5',b'"tolerance":0.6'))
                    reject(lambda:decode(header))
                    if protection.any():
                        critical=vertices(protection)
                        assert np.array_equal(a[critical],xyz[critical])
                    count+=1
        print('Round trips checked:',count)
if __name__=='__main__':test()
