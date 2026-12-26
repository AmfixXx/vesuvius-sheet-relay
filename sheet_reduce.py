"""Conforming one-level simplification of an indexed sheet (TR--BL diagonal).

The reference contains two triangles per complete four-corner cell. Array
positions are (row, column), output indices refer to xyz.reshape(-1, 3).
Positions are never optimized or inferred. The tolerance is in XYZ units.
No collision, injectivity or sheet-identity guarantee is implied.
"""
import numpy as np

POP = np.asarray([i.bit_count() for i in range(16)], np.uint8)
DENSE = ((0,3,5),(3,1,4),(5,4,2),(3,4,5))
LOCAL = np.asarray(((0,0),(0,2),(2,0),(0,1),(1,1),(1,0)),np.int32)
BITS = np.asarray([1,2,4],np.uint8)

def patterns():
    """0..7 are edge bits. Bits 3 and 4 select a diagonal. 32..47 are fine subsets."""
    t = {0:((0,1,2),), 7:DENSE}
    for i in range(3):
        a,b,c = i,(i+1)%3,(i+2)%3
        m,n,p = a+3,b+3,c+3
        for other in (0,1<<b,1<<c):
            left = ((a,m,p),(p,m,c)) if other==1<<c else ((a,m,c),)
            right = ((m,b,n),(m,n,c)) if other==1<<b else ((m,b,c),)
            t[(i<<3)|(1<<i)|other] = left+right
    for hit in range(16):
        t[32+hit] = tuple(face for i,face in enumerate(DENSE) if hit>>i&1)
    return t

FACES = patterns()
COUNT = np.zeros(48,np.uint8)
TRI = np.zeros((48,4,3),np.int32)
for code, sub in FACES.items():
    COUNT[code] = len(sub)
    if sub:
        TRI[code,:len(sub)] = sub

def complete(valid):
    return valid[:-1,:-1]&valid[1:,:-1]&valid[:-1,1:]&valid[1:,1:]

def neighborhoods(cells, protect=None):
    """Select all fine cells with at least one corner shared with a protected cell."""
    if protect is None:
        return np.zeros_like(cells)
    p = np.asarray(protect,bool)
    if p.shape!=cells.shape or np.any(p&~cells):
        raise ValueError('each protected cell must exist in the source')
    v = np.zeros((cells.shape[0]+1,cells.shape[1]+1),bool)
    for i,j in np.ndindex(2,2):
        v[i:i+p.shape[0],j:j+p.shape[1]] |= p
    return cells & (v[:-1,:-1]|v[1:,:-1]|v[:-1,1:]|v[1:,1:])

def blocks(mask):
    h,w = mask.shape
    out = np.zeros(((h+1)//2,(w+1)//2),np.uint8)
    for i,j in np.ndindex(2,2):
        s = mask[i::2,j::2]
        out[:s.shape[0],:s.shape[1]] |= s.astype(np.uint8)<<(2*i+j)
    return out

def cover(cells):
    b = blocks(cells)
    # Addresses of the four fine faces at A, B, C and the middle.
    table = np.array([[sum(((k>>z)&1)<<i for i,z in enumerate(ids))
                         for ids in ((0,1,2,0),(3,2,1,3))]for k in range(16)],np.uint8)
    return table[b]

def union_edges(m):
    """Share one subdivision per horizontal, diagonal and vertical edge."""
    a,b = m[...,0],m[...,1]
    d = (a|b)&2
    a |= d
    b |= d
    u = (a[1:]|b[:-1])&1
    a[1:] |= u
    b[:-1] |= u
    u = (a[:,1:]|b[:,:-1])&4
    a[:,1:] |= u
    b[:,:-1] |= u
    return m

def six(indices, w, cols):
    """Global zero-based indices for A,B,C,M(AB),N(BC),P(CA). May go out of
    bounds on an odd final strip. Only indices of emitted faces are used there."""
    y,x = np.divmod(indices//2, cols)
    down = indices&1
    base = 2*((y+down)*w+x+down)
    delta = LOCAL[:,0]*w+LOCAL[:,1]
    return base[:,None]+(1-2*down[:,None])*delta

def batches(sel, size=32768):
    ii = np.flatnonzero(sel)
    for k in range(0,len(ii),size):
        yield ii[k:k+size]

def triangles(codes, width, size=32768):
    """Yield index arrays and matching flat parent IDs. Handles ragged borders."""
    c = codes.ravel()
    for pos in batches(c!=32,size):
        inds = six(pos,width,codes.shape[1])
        typ = c[pos]
        who,where = np.nonzero(np.arange(4)<COUNT[typ,None])
        yield inds[who[:,None],TRI[typ[who],where]],pos[who]

def metrics(xyz, full, tol):
    flat = xyz.reshape(-1,3)
    w = xyz.shape[1]
    e2 = np.zeros((full.size,3),np.float64)
    d2 = np.zeros_like(e2)
    for j in batches(full):
        z = flat[six(j,w,full.shape[1])].astype(np.float64)
        if not np.isfinite(z).all():
            raise ValueError('nonfinite position on a complete block')
        v = (z[:,:3]+z[:,[1,2,0]])*.5-z[:,3:]
        # Every possible interior median cuts one fine edge at its midpoint.
        u = .5*v.sum(1,keepdims=True)-v
        e2[j] = np.einsum('ijk,ijk->ij',v,v)
        d2[j] = np.einsum('ijk,ijk->ij',u,u)
    mandatory = ((e2>tol*tol)@BITS).astype(np.uint8).reshape(full.shape)
    return e2,d2,mandatory

def join(codes, full, present):
    codes[~full] = 32+present[~full]
    return codes

def choose(m,full,d2,tol):
    # Every mixed pattern must use a median going to one of the chosen splits.
    z = m.ravel().copy()
    fail = np.zeros(len(z),bool)
    for j in batches(full.ravel()&(z!=0)&(z!=7)):
        cand = np.where((z[j,None]&BITS)!=0,d2[j],np.inf)
        index = cand.argmin(1)
        z[j] |= index.astype(np.uint8)<<3
        fail[j] = cand[np.arange(len(j)),index]>tol*tol
    return z.reshape(m.shape),fail.reshape(m.shape)

def plan(xyz, valid, tolerance, protect=None, mode='select'):
    """Return one byte per parent, plus counts and a lower bound for this family.
    mode='outline' only protects the original UV domain and protected faces.
    mode='block' fully refines both parents of a square on any violation.
    mode='red' fully refines a failing triangle, conforming its neighbors.
    mode='force' splits mandatory edges then fully refines residual failures.
    mode='select' inserts one feasible median or all three if none is feasible.
    """
    if mode not in ('outline','block','red','force','select'):
        raise ValueError('unknown refinement policy')
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('invalid tolerance')
    tolerance = float(tolerance)
    return _solve(prepare(xyz,valid,tolerance,protect),mode)

def _solve(inputs,mode):
    present, full, required, d2, hard, tolerance = inputs
    m = required.copy()
    lower = int(POP[present[~full]].sum())+int(full.sum())
    if mode in ('force','select'):
        m |= hard
    union_edges(m)
    loops = []
    min_faces = lower+int(POP[m[full]].sum())
    while True:
        z,bad = choose(m,full,d2,tolerance)
        if mode=='outline':
            break
        bad |= (hard & ~m)!=0
        if not bad.any():
            break
        if mode=='block':
            m[bad.any(2)] = 7
        elif mode=='select':
            for j in batches(bad):
                i = d2[j].argmin(1)
                ok = d2[j,i]<=tolerance*tolerance
                if not loops:
                    min_faces += int(ok.sum())+int((3-POP[m.ravel()[j[~ok]]]).sum())
                m.ravel()[j] |= np.where(ok,BITS[i],np.uint8(7))
        else:
            m[bad] = 7
        loops.append(int(bad.sum()))
        union_edges(m)
    z = join(z,full,present)
    count = int(COUNT[z].sum())
    if mode in ('force','select') and count<min_faces:
        raise ArithmeticError('lower bound violated')
    return z, dict(faces=count,passes=loops,lower=min_faces if mode in ('force','select')else None)

def prepare(xyz,valid,tol,protect=None):
    if xyz.ndim!=3 or xyz.shape[2]!=3 or valid.shape!=xyz.shape[:2] or min(valid.shape)<2:
        raise ValueError('expected XYZ of shape (H,W,3) and matching mask')
    if valid.dtype!=np.bool_ or not np.isfinite(xyz[valid]).all():
        raise ValueError('invalid mask or positions')
    cells = complete(valid)
    present = cover(cells)
    full = np.repeat((present.sum(2)==30)[...,None],2,axis=2)
    required = np.zeros(present.shape,np.uint8)
    required[(~full)&(present!=0)] = 7
    required[blocks(neighborhoods(cells,protect))!=0] = 7
    e2,d2,hard = metrics(xyz,full,tol)
    return present,full,required,d2,hard,float(tol)
