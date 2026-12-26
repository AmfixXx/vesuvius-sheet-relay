"""A small synthetic sheet with an interior hole and an open boundary.
No downloads. Output goes in a new directory. See README for the real data test.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from test_relay import example
from relay import pack,restore
from verify_obj import verify,cells

def run(root):
    root.mkdir(exist_ok=False)
    y,x=np.indices((65,81))
    z=350+2*np.sin(x*.31)*np.cos(y*.14)+3*np.exp(-((x-y)**2)/3)
    xyz=np.stack([20+x*4,80+y*4,z],-1).astype('f')
    valid=((x-42)**2+(y-28)**2>47)&~((x<12)&(y<23))&~((x==66)&(y<45))
    valid[50,25]=False
    xyz[~valid]=-1
    src=root/'source'
    example(src,xyz,[.25,.25])
    f=src/'meta.json'
    meta=json.loads(f.read_bytes())
    meta.update(uuid='84c798af-9d6a-4b88-af8c-a7ca8e3915bd',
                bbox=[xyz[valid].min(0).tolist(),xyz[valid].max(0).tolist()])
    f.write_text(json.dumps(meta),encoding='utf8')
    path=root/'sheet.obj'
    dest=root/'restored'
    stats,_=pack(src,path,.5)
    recovered=restore(path,dest)
    checked=verify(src,path,dest,.5)
    q=cells(valid)
    half=np.zeros_like(valid)
    half[1:,:-1]=q
    print(json.dumps(dict(input_cells=int(q.sum()),dense_faces=int(q.sum())*2,
                     missing_after_half_open_raster=int((q&~cells(half)).sum()),
                     relay_bytes=stats['bytes_total'],recovered=recovered,checked=checked),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('new_directory',type=Path)
    run(p.parse_args().new_directory)
