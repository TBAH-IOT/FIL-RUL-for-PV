"""Causal shared scan reproducing old alarms and isolating rate change from level change."""
import numpy as np
import causal_changepoint as CP

COLS=['total_gain','phase_gain','before','after','delta','level','z_rate','z_level','lag','coverage_pre','coverage_post','noise_ratio','valid']


def scan(y,old_cfg):
    y=np.asarray(y,float);W=old_cfg['window'];u=np.arange(W)/52.1775;x=u-u[-1];base=np.column_stack([np.ones(W),x,np.sin(2*np.pi*u),np.cos(2*np.pi*u),np.sin(4*np.pi*u),np.cos(4*np.pi*u)]);designs=[]
    for lag in old_cfg['lags']:
        k=W-1-lag;step=(np.arange(W)>=k).astype(float);designs.append((lag,np.column_stack([base,step]),np.column_stack([base,step,np.maximum(0,u-u[k])]),k))
    old=np.zeros((len(y),len(COLS)));phase=old.copy()
    for t in range(W-1,len(y)):
        v=y[t-W+1:t+1];mask=np.isfinite(v)
        if mask.sum()<old_cfg['min_valid']:continue
        a=np.where(mask,v,0.);_,e,sigma,_=CP.robust_fit(base,a,mask,old_cfg['sigma_floor']);L0=CP.huber(e[mask]/sigma).sum();candidates=[];joint_losses=[];level_losses=[]
        for lag,level,joint,k in designs:
            beta,res,_,cov=CP.robust_fit(joint,a,mask,old_cfg['sigma_floor']);_,el,_,_=CP.robust_fit(level,a,mask,old_cfg['sigma_floor']);L1=CP.huber(res[mask]/sigma).sum();Ll=CP.huber(el[mask]/sigma).sum();before=-beta[1];after=-(beta[1]+beta[7]);post=np.arange(W)>=k;rmse=np.sqrt(np.mean(res[mask&post]**2)) if (mask&post).any() else np.inf
            joint_losses.append(L1);level_losses.append(Ll);candidates.append([max(0.,2*(L0-L1)),max(0.,2*(Ll-L1)),before,after,after-before,beta[6],-beta[7]/max(np.sqrt(max(cov[7,7],0)),1e-8),beta[6]/max(np.sqrt(max(cov[6,6],0)),1e-8),lag,mask[~post].mean(),mask[post].mean(),rmse/sigma,mask.sum()])
        old[t]=max(candidates,key=lambda a:a[0])
        # The level-only null must choose its OWN best breakpoint. Otherwise a
        # wrong-lag level null lets a rate hinge explain an ordinary level step.
        best_level=min(level_losses)
        adjusted=[]
        for c,loss in zip(candidates,joint_losses):
            v=c.copy();v[1]=max(0.,2*(best_level-loss));adjusted.append(v)
        phase[t]=max(adjusted,key=lambda a:a[1])
    return old,phase


def is_rate(c,cfg):
    relative=abs(c[4])/max(abs(c[2]),abs(c[3]),.001)
    return abs(c[4])>=cfg['absolute_rate_change'] and relative>=cfg['relative_rate_change'] and abs(c[6])>=cfg['z_rate']


def alarms(candidates,old_cfg,phase_cfg,kind,cut):
    result=[];last_detection=-1;last_estimate=-10000;last_sign=0;armed=True;quiet=0;streak=0;pending=-10000
    for t,c in enumerate(np.asarray(candidates)):
        if c[12]<old_cfg['min_valid']:streak=0;continue
        gain=c[0] if kind=='old_any' else c[1];estimate=t-int(c[8])
        if kind=='old_any':strong=gain>=cut and ((abs(c[4])>=old_cfg['rate_floor'] and abs(c[6])>=old_cfg['z_threshold']) or (abs(c[5])>=old_cfg['level_floor'] and abs(c[7])>=old_cfg['z_threshold']))
        else:strong=gain>=cut and is_rate(c,phase_cfg) and min(c[9],c[10])>=phase_cfg['minimum_segment_coverage'] and c[11]<=phase_cfg['maximum_post_noise_ratio']
        quiet=quiet+1 if gain<cut/2 else 0
        if not armed and (quiet>=old_cfg['quiet_weeks'] or (last_detection>=0 and t-last_detection>=old_cfg['refractory'] and np.sign(c[4])!=last_sign and estimate>last_estimate+13)):armed=True
        if strong and armed:streak=streak+1 if abs(estimate-pending)<=old_cfg['candidate_tolerance'] else 1;pending=estimate
        else:streak=0
        if streak>=old_cfg['confirmation'] and estimate>last_estimate+13:
            last_detection=t;last_estimate=estimate;last_sign=np.sign(c[4]);armed=False;streak=0;result.append(dict(detected=t,estimated=estimate,lag=int(c[8]),gain=float(gain),rate_change=float(c[4]),level_change=float(c[5]),rate_before=float(c[2]),rate_after=float(c[3]),z_rate=float(c[6]),relative_rate_change=float(abs(c[4])/max(abs(c[2]),abs(c[3]),.001))))
    return result


def all_alarms(old,phase,old_cfg,cfg,cut):
    any_events=alarms(old,old_cfg,cfg['phase'],'old_any',old_cfg['gain_threshold']);typed=[]
    for e in any_events:
        if is_rate(old[e['detected']],cfg['phase']):typed.append(dict(e))
    return dict(old_any=any_events,old_rate_typed=typed,phase_nested=alarms(phase,old_cfg,cfg['phase'],'phase_nested',cut))
