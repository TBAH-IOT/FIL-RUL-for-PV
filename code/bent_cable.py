"""Retrospective robust bent-cable teacher."""
import numpy as np
from scipy.optimize import minimize

def robust(X,y,delta,penalty):
    ok=np.isfinite(y)
    A=X[ok]; b=y[ok]; w=np.ones(len(b))
    for i in range(50):
        coef=np.linalg.solve(A.T@(w[:,None]*A)+penalty+1e-8*np.eye(A.shape[1]), A.T@(w*b))
        r=abs(b-A@coef)
        updated=np.minimum(1,delta/np.maximum(r,1e-12))
        if max(abs(updated-w))<.001: break
        w=updated
    loss=np.where(r<delta,.5*r*r,delta*(r-.5*delta)).sum()+.5*coef@penalty@coef
    return coef,loss

def piecewise(y,S,P):
    t=np.arange(len(y))
    def fit(knots):
        B=np.column_stack([np.ones(len(t)),t/52,*[np.maximum(0,t-k)/52 for k in knots]])
        penalty=np.zeros((B.shape[1]+S.shape[1],)*2)
        penalty[B.shape[1]:,B.shape[1]:]=P
        c,loss=robust(np.c_[B,S],y,1.,penalty)
        return loss,B@c[:B.shape[1]]
    knots=[]; loss,h=fit(knots)
    # Greedy insertion on a 4-week grid, then profile each knot locally.
    while len(knots)<10:
        candidates=[k for k in range(52,len(t)-52,4) if all(abs(k-j)>=52 for j in knots)]
        if not candidates: break
        score,k,min_h=min((fit(knots+[k])[0],k,None) for k in candidates)
        if loss-score < 2*np.log(len(t)): break
        knots.append(k)
        for j in range(len(knots)):
            others=knots[:j]+knots[j+1:]
            k=knots[j]
            grid=[s for s in range(max(52,k-24),min(len(t)-51,k+25)) if all(abs(s-u)>=52 for u in others)]
            knots[j]=min(grid,key=lambda s:fit(others+[s])[0])
        loss,h=fit(knots)
    return h,sorted(knots)

def fit_bent(y,p):
    S=p['S']@p['N']; P=p['penalty'][-S.shape[1]:,-S.shape[1]:]*np.isfinite(y).sum()
    pl,knots=piecewise(y,S,P)
    t=np.arange(len(y))
    def bent(params):
        cols=[np.ones(len(t)),t/52]
        for center,width in zip(params[::2],params[1::2]):
            u=t-center+width/2
            cols.append(np.where(u<=0,0,np.where(u<width,u*u/(2*width),u-width/2))/52)
        B=np.column_stack(cols);pen=np.zeros((len(cols)+len(P),)*2);pen[len(cols):,len(cols):]=P
        c,loss=robust(np.c_[B,S],y,1.,pen)
        return B@c[:len(cols)],loss
    params=np.array([[k,20.] for k in knots]).flatten()
    if knots:
        opt=minimize(lambda v:bent(v)[1],params,method='L-BFGS-B',bounds=[b for k in knots for b in [(k-16,k+16),(4,52)]])
        if not opt.success:
            opt=minimize(lambda v:bent(v)[1],opt.x,method='Powell',bounds=[b for k in knots for b in [(k-16,k+16),(4,52)]])
            if not opt.success: raise RuntimeError(opt.message)
        params=opt.x
    return bent(params)[0],params
