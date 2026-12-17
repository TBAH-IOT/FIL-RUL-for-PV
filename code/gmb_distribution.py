"""Portable old Gmb: Gamma/normal first-passage CDF and source CRPS calibration.

Numerical formula follows gmb_validation_core.py / recent_gamma_stable.py.
Distances=milli-HI, rate=milli-HI/week, time=weeks. No project-runner imports.
"""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import gammaincc,ndtr
from scipy.optimize import minimize

BOUNDS=[(-5.,5.3),(-5.,4.6),(-1.1,1.1),(-20.,20.)]
FIT_GRID=np.unique(np.r_[0.,np.geomspace(.25,1560.,65)])
SCORE_GRID=np.arange(1561,dtype=float)

@lru_cache(None)
def quadrature(n):return np.polynomial.legendre.leggauss(n)

def cdf(d,nu,p,grid=FIT_GRID,nodes=64):
    lb,ls,m,b=np.asarray(p);d=(np.asarray(d,float)+b)[:,None];nu=np.asarray(nu,float)[:,None]*np.exp(m);beta=np.exp(lb);sd=np.exp(ls)
    mean=nu*np.asarray(grid)[None,1:];shape=mean/beta;var=mean*beta;eps=.001
    low=np.maximum(eps,mean-np.sqrt(56*var));high=mean+np.sqrt(56*var)+28*beta
    a=np.maximum(low,d-8*sd);z=np.maximum(a,np.minimum(high,d+8*sd));half=(z-a)/2;mid=(a+z)/2
    q0=ndtr((eps-d)/sd);value=q0*gammaincc(shape,eps/beta)+np.maximum(ndtr((low-d)/sd)-q0,0)
    # Integrals with zero width contribute exactly zero. Compressing them out
    # avoids repeated special-function calls without changing quadrature.
    active=half>0;hh=half[active];mm=mid[active];ss=shape[active];dd=np.broadcast_to(d,half.shape)[active];vv=value[active].copy()
    xx,ww=quadrature(nodes)
    for x,w in zip(xx,ww):
        gap=mm+hh*x;vv+=hh*w*gammaincc(ss,gap/beta)*np.exp(-.5*((gap-dd)/sd)**2)/(np.sqrt(2*np.pi)*sd)
    value[active]=vv
    result=np.zeros((len(d),len(grid)));result[:,1:]=value
    return np.maximum.accumulate(np.clip(result,0,1),axis=1)

def crps(F,times,grid):return np.trapezoid((F-(grid[None,:]>=np.asarray(times)[:,None]))**2,grid,axis=1)

def weights(frame):
    w=1/frame.groupby(['site','threshold']).T_value.transform('size').to_numpy();return w/w.sum()

def fit(frame,mb,base=None):
    w=weights(frame);active=[0,1,2,3] if mb else [0,1];template=np.array([0.,-5.,0.,0.])
    def unpack(x):
        p=template.copy();p[active]=x;return p
    def objective(x):return float(w@crps(cdf(frame.d,frame.nu,unpack(x),nodes=16),frame.T_value.to_numpy(),FIT_GRID))
    starts=[template.copy() if base is None else np.asarray(base).copy(),np.array([np.log(3),np.log(2),0.,0.])];candidates=[];runs=[]
    for start in starts:
        x=start[active];candidates.append((objective(x),unpack(x),'initial'))
        opt=minimize(objective,x,method='L-BFGS-B',bounds=[BOUNDS[j] for j in active],options=dict(maxiter=90,maxfun=650,ftol=1e-8));candidates.append((float(opt.fun),unpack(opt.x),'optimized'));runs.append(dict(success=bool(opt.success),message=str(opt.message),nfev=int(opt.nfev),iterations=int(opt.nit)))
    loss,p,selected=min(candidates,key=lambda x:x[0]);fine=float(w@crps(cdf(frame.d,frame.nu,p,nodes=64),frame.T_value.to_numpy(),FIT_GRID))
    return p,dict(parameters=p.tolist(),source_CRPS_fitgrid16=loss,source_CRPS_fitgrid64=fine,source_numerical_loss_difference=fine-loss,selected=selected,runs=runs,at_bound=[j for j in active if min(abs(p[j]-BOUNDS[j][0]),abs(p[j]-BOUNDS[j][1]))<.01])

def score(frame,p):
    rows=[];numerics=[]
    for start in range(0,len(frame),96):
        z=frame.iloc[start:start+96];F=cdf(z.d,z.nu,p,SCORE_GRID,64);assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-12).all()
        qs=np.array([[np.interp(t,f,SCORE_GRID,right=1560) for t in [.05,.5,.95]] for f in F]);events=z.event.to_numpy(bool);T=z.duration.to_numpy(float);event_crps=crps(F,T,SCORE_GRID);known156=events|(T>=156);truth156=(SCORE_GRID[None,:157]>=T[:,None])&events[:,None];restricted=np.trapezoid((F[:,:157]-truth156)**2,SCORE_GRID[:157],axis=1)
        out=z.copy();out['q05']=qs[:,0];out['pred']=qs[:,1];out['q95']=qs[:,2];out['AE']=np.where(events,abs(qs[:,1]-T),np.nan);out['CRPS']=np.where(events,event_crps,np.nan);out['restricted156_CRPS']=np.where(known156,restricted,np.nan)
        out['coverage90']=np.where(events,(qs[:,0]<=T)&(T<=qs[:,2]),np.nan);out['width90']=qs[:,2]-qs[:,0];out['interval_score90']=np.where(events,qs[:,2]-qs[:,0]+20*np.maximum(qs[:,0]-T,0)+20*np.maximum(T-qs[:,2],0),np.nan);out['cdf1560']=F[:,-1];out['median_saturated']=F[:,-1]<.5;out['q95_saturated']=F[:,-1]<.95
        for h in [13,26,52,156]:
            known=events|(T>=h);out[f'F_{h}']=F[:,h];out[f'Brier_{h}']=np.where(known,(F[:,h]-(events&(T<=h)))**2,np.nan)
        rows.append(out)
    sample=np.unique(np.round(np.linspace(0,len(frame)-1,min(24,len(frame)))).astype(int));z=frame.iloc[sample];a=cdf(z.d,z.nu,p,nodes=64);b=cdf(z.d,z.nu,p,nodes=128);numeric=dict(sample_n=len(z),max_CDF64_vs128=float(abs(a-b).max()),mean_CRPS64_vs128=float(abs(crps(a,z.duration.to_numpy(),FIT_GRID)-crps(b,z.duration.to_numpy(),FIT_GRID)).mean()))
    return pd.concat(rows,ignore_index=True),numeric

def point_score(frame):
    z=frame.copy();pred=np.clip(z.d/z.nu,1,1560).to_numpy();T=z.duration.to_numpy(float);event=z.event.to_numpy(bool);known156=event|(T>=156)
    z['pred']=pred;z['q05']=pred;z['q95']=pred;z['AE']=np.where(event,abs(pred-T),np.nan);z['CRPS']=z.AE;z['restricted156_CRPS']=np.where(known156,abs(np.minimum(pred,156)-np.minimum(T,156)),np.nan);z['coverage90']=np.where(event,pred==T,np.nan);z['width90']=0.;z['interval_score90']=np.where(event,20*abs(pred-T),np.nan);z['cdf1560']=1.;z['median_saturated']=pred>=1560;z['q95_saturated']=pred>=1560
    for h in [13,26,52,156]:
        F=pred<=h;known=event|(T>=h);z[f'F_{h}']=F.astype(float);z[f'Brier_{h}']=np.where(known,(F-(event&(T<=h)).astype(float))**2,np.nan)
    return z
