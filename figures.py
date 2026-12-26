"""Optional figures from aggregate results and the synthetic demo. Requires Pillow."""
from pathlib import Path
import csv
import argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from verify_obj import cells,read
from demo import run
from tempfile import TemporaryDirectory

ink='#152f40'
blue='#426996'
light='#e1e9ed'
warm='#b75125'
teal='#007367'
muted='#465e6b'
white='#ffffff'
def render(folder,regular,bold):
    folder=Path(folder)
    folder.mkdir(exist_ok=False)
    def t(x,y,s,n=20,color=ink,strong=False):
        font=ImageFont.truetype(bold if strong else regular,n)
        draw.text((x,y),s,font=font,fill=color)
    image=Image.new('RGB',(1400,832),white)
    draw=ImageDraw.Draw(image)
    t(40,25,'PHerc.1667    /    Four original sheets',38,ink,True)
    t(42,86,'File size vs. complete cells lost or added on return   •   8,999,001 source cells',24,muted)
    with Path(__file__).with_name('results.csv').open()as f:rows=list(csv.DictReader(f))
    for x,label in [(42,'Patch'),(157,'Route'),(355,'OBJ size, decimal MB'),(796,'Missing cells'),(1195,'Extra cells')]:
        t(x,148,label,21,ink,True)
    for i in range(4):
        y=193+i*135
        draw.line((42,y-7,1356,y-7),fill=light,width=2)
        t(52,y+32,str(i+2),34,ink,True)
        for j,(choice,tag,color) in enumerate([('dense','VC3D dense',blue),('step2','VC3D step 2',warm),('select','Relay + restore',teal)]):
            r=next(x for x in rows if x['patch']=='patch_'+str(i+2) and x['method']==choice)
            yy=y+40*j
            t(157,yy+1,tag,20,color,True)
            size=int(r['obj_bytes'])/1e6
            loss=int(r['closed_missing'] or r['native_missing_cells'])
            extra=int(r['closed_extra'] or r['native_extra_cells'])
            draw.rectangle((355,yy+8,355+size*.39,yy+24),fill=color)
            t(681,yy,f'{size:.1f}',20,color,True)
            if loss:draw.rectangle((796,yy+8,796+loss/350,yy+24),fill=color)
            t(1080,yy,f'{loss:,}',20,color,True)
            t(1215,yy,f'{extra:,}',20,color,True)
    t(42,745,'VC3D 54e1f07  •  no inpainting  •  same input scale  •  Relay tolerance 0.5 voxel',20,muted)
    t(42,782,'Relay needs its own restore step. A plain VC3D import of the Relay OBJ has the same boundary loss as dense.',20,ink,True)
    image.save(folder/'comparison.png')
    with TemporaryDirectory()as tmp:
        path=Path(tmp)/'demo'
        run(path)
        q=cells(read(path/'source')[1])
        back=cells(read(path/'restored')[1])
    half=np.zeros((q.shape[0]+1,q.shape[1]+1),bool)
    half[1:,:-1]=q
    native=cells(half)
    image=Image.new('RGB',(1390,622),white)
    draw=ImageDraw.Draw(image)
    t(40,20,'Why the edge needs a second look',36,ink,True)
    t(40,80,'Synthetic example   /   Each square represents one full cell. One missing vertex near the bottom removes four cells.',19,muted)
    for j,(label,flag)in enumerate([('Input',q),('Half-open raster model',native),('Relay file read back',back)]):
        x=40+j*454
        t(x,136,label,23,ink,True)
        for y,u in np.ndindex(q.shape):
            a=x+5*u
            b=190+5*y
            color=teal if flag[y,u] else (warm if q[y,u] else light)
            draw.rectangle((a,b,a+4,b+4),fill=color)
        t(x,528,f'{int(flag.sum()):,} cells   /   {int((q&~flag).sum())} lost',21,ink,True)
    t(40,578,'Teal = present     •     Orange = lost on return     •     Grey = absent at input     •     Orientation follows raster rows',19,muted)
    image.save(folder/'example.png')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder')
    p.add_argument('regular_font')
    p.add_argument('bold_font')
    a=p.parse_args()
    render(a.folder,a.regular_font,a.bold_font)
