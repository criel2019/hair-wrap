"""Small mesh helpers shared by the stages: vertex welding, boundary loops, ray casting, barycentric points,
face normals, crease edges and a similarity (Umeyama) fit."""
import numpy as np
def merge(P,F,dec=6):
    u,inv=np.unique(np.round(P,dec),axis=0,return_inverse=True); inv=inv.ravel(); F2=inv[F]
    keep=(F2[:,0]!=F2[:,1])&(F2[:,1]!=F2[:,2])&(F2[:,0]!=F2[:,2]); return u,F2[keep],inv
def boundary_loops(F):
    e=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1)
    u,c=np.unique(e,axis=0,return_counts=True); b=u[c==1]
    adj={}
    for a,bb in b: adj.setdefault(int(a),[]).append(int(bb)); adj.setdefault(int(bb),[]).append(int(a))
    seen=set(); loops=[]
    for s in adj:
        if s in seen: continue
        loop=[s]; seen.add(s); prev=None; cur=s
        while True:
            nxt=[x for x in adj[cur] if x!=prev and x not in seen]
            if not nxt: break
            prev,cur=cur,nxt[0]; loop.append(cur); seen.add(cur)
        loops.append(np.array(loop))
    return loops

def raycast(P, F, origins, dirs, chunk=96, tmin=1e-7):
    """First hit along each ray: returns t (inf if none), face, bary (w0,w1,w2), point."""
    A=P[F[:,0]]; E1=P[F[:,1]]-A; E2=P[F[:,2]]-A
    origins=np.atleast_2d(origins).astype(float); dirs=np.atleast_2d(dirs).astype(float)
    if len(origins)==1 and len(dirs)>1: origins=np.repeat(origins,len(dirs),0)
    n=len(dirs); T=np.full(n,np.inf); FI=np.full(n,-1); U=np.zeros(n); V=np.zeros(n)
    for s in range(0,n,chunk):
        o=origins[s:s+chunk,None,:]; d=dirs[s:s+chunk,None,:]
        pv=np.cross(d,E2[None]); det=np.einsum('rfk,fk->rf',pv,E1)
        ok=np.abs(det)>1e-14; inv=np.where(ok,1/np.where(ok,det,1),0)
        tv=o-A[None]; u=np.einsum('rfk,rfk->rf',tv,pv)*inv
        qv=np.cross(tv,E1[None]); v=np.einsum('rk,rfk->rf',d[:,0],qv)*inv
        t=np.einsum('fk,rfk->rf',E2,qv)*inv
        hit=ok&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>tmin)
        t=np.where(hit,t,np.inf); j=np.argmin(t,1); r=np.arange(len(j))
        T[s:s+chunk]=t[r,j]; FI[s:s+chunk]=np.where(np.isfinite(t[r,j]),j,-1)
        U[s:s+chunk]=u[r,j]; V[s:s+chunk]=v[r,j]
    B=np.c_[1-U-V,U,V]; pts=origins+dirs*np.where(np.isfinite(T),T,0)[:,None]
    return T,FI,B,pts

def bary_point(P,F,face,b): return np.einsum('ij,ijk->ik',np.atleast_2d(b),P[F[np.atleast_1d(face)]])

def face_normals(P,F):
    n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)

def umeyama(src,dst,scale=True):
    ms,md=src.mean(0),dst.mean(0); a,b=src-ms,dst-md
    U,S,Vt=np.linalg.svd(b.T@a/len(src)); D=np.eye(3)
    if np.linalg.det(U@Vt)<0: D[2,2]=-1
    R=U@D@Vt; s=(S*np.diag(D)).sum()/((a**2).sum()/len(src)) if scale else 1.0
    t=md-s*R@ms; return s,R,t


def crease_edges(P, F, min_angle=25.):
    """Concave edges whose two faces meet at more than min_angle degrees (lid lines, folds): (midpoints, vertex pairs)."""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20
    fc = P[F].mean(1)
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1); fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort(E.T[::-1]); E, fi = E[o], fi[o]
    same = (E[1:] == E[:-1]).all(1); a, b, e = fi[:-1][same], fi[1:][same], E[:-1][same]
    ang = np.degrees(np.arccos(np.clip((fn[a]*fn[b]).sum(1), -1, 1)))
    m = (((fc[b] - fc[a])*fn[a]).sum(1) > 0) & (ang > min_angle)
    return P[e[m]].mean(1), e[m]
