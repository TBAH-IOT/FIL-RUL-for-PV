"""Causal alarm evidence and GMB median readout."""
import numpy as np
import pandas as pd
import recent
import kalman as K
import gmb_distribution as G
GATES=["all","coherent","level_like","slow_level"]

def evidence(obs,base,cfg,times,factor):
    """Use innovations from the shadow Q1 filter, through alarm week only."""
    F,Q,_=K.mats(K.theta_from_cfg(cfg))
    direction=F.T@K.Z
    y=obs['y']
    p=base['P'][:-1,0]
    variance=np.einsum('i,tij,j->t',direction,p,direction)+K.Z@Q@K.Z+cfg['sigma_obs']**2
    z=np.r_[np.nan,(y[1:]-base['x'][:-1,0]@direction)/np.sqrt(variance)]
    z[~recent.clean_mask(obs)]=np.nan
    rows=[]
    for t in times:
        alarm=t-1
        v=z[max(0,t-13):t]
        valid=v[np.isfinite(v)]
        a=v[:6];b=v[6:]
        level=float(np.median(valid)) if len(valid)>=8 else np.nan
        coherent=float(np.mean(np.sign(valid)==np.sign(level))) if len(valid)>=8 else 0.
        shift=abs(np.nanmedian(b)-np.nanmedian(a)) if np.isfinite(a).sum()>=3 and np.isfinite(b).sum()>=3 else np.inf
        rate=-5200*K.DT*factor*base['x'][alarm,0,1]
        persistent=abs(level)>=.35 and coherent>=.70
        level_like=persistent and shift<=abs(level)+.25
        rows.append(dict(C=t,valid=len(valid),level=level,coherence=coherent,half_shift=shift,rate=rate,
                         all=True,coherent=persistent,level_like=level_like,
                         slow_level=level_like and abs(rate)<=1.25))
    return pd.DataFrame(rows,columns=['C','valid','level','coherence','half_shift','rate',*GATES])

def median(frame, params):
    # The GMB CDF depends on time only through nu*time. Evaluate one
    # different integer week per row with the project's original quadrature.
    d = frame.d.to_numpy()
    nu = frame.nu.to_numpy()
    def cdf_at(weeks):
        values = np.zeros(len(frame))
        use = weeks > 0
        if use.any():
            values[use] = G.cdf(d[use], nu[use]*weeks[use], params, np.array([0.,1.]))[:,1]
        return values
    lo = np.zeros(len(frame),int)
    hi = np.full(len(frame),1560)
    for _ in range(11):
        mid = (lo+hi)//2
        below = cdf_at(mid)<.5
        lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
    a,b = cdf_at(lo),cdf_at(hi)
    return lo+(hi-lo)*np.clip((.5-a)/np.maximum(b-a,1e-14),0,1)
