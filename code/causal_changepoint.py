"""Fixed past-only robust level/rate break summaries; events timestamped on detection."""
import numpy as np

STREAM_NAMES=['gain','rate_before_pp52','rate_after_pp52','rate_change_pp52','level_change_pp','z_rate','z_level','candidate_lag_years','valid_fraction','age_since_detection_years','ever_detected','confirmation_fraction','post_rmse_pp','rate_sign_persistence13','post_rate_change13_pp52']
NAMES=[s+'_'+n for s in ['raw','clean'] for n in STREAM_NAMES]+['raw_minus_clean_rate_change','raw_minus_clean_gain','raw_only_recent_alarm','joint_recent_alarm','candidate_agreement']


def robust_fit(X,y,valid,floor):
    w=valid.astype(float);ridge=np.eye(X.shape[1])*1e-7;ridge[0,0]=1e-10
    for _ in range(2):
        gram=X.T@(w[:,None]*X)+ridge;beta=np.linalg.solve(gram,X.T@(w*y));res=y-X@beta;r=res[valid];sigma=max(floor,1.4826*np.median(abs(r-np.median(r))));w=valid*np.minimum(1.,1.5*sigma/np.maximum(abs(res),1e-12))
    covariance=np.linalg.inv(gram)*sigma**2
    return beta,res,sigma,covariance


def huber(r):
    a=abs(r);return np.where(a<=1.5,.5*r*r,1.5*(a-.75))


def stream(y,cfg):
    y=np.asarray(y,float);n=len(y);W=cfg['window'];u=np.arange(W)/52.1775;x=u-u[-1];base=np.column_stack([np.ones(W),x,np.sin(2*np.pi*u),np.cos(2*np.pi*u),np.sin(4*np.pi*u),np.cos(4*np.pi*u)]);designs=[]
    for lag in cfg['lags']:
        k=W-1-lag;step=(np.arange(W)>=k).astype(float);designs.append((lag,np.column_stack([base,step,np.maximum(0,u-u[k])])))
    out=np.zeros((n,len(STREAM_NAMES)));out[:,9]=3.;last=np.full(n,-1,int);events=[];last_detection=-1;last_estimate=-10000;last_sign=0;armed=True;quiet=0;streak=0;pending=-10000;deltas=[];postrates=[]
    for t in range(n):
        last[t]=last_detection;valid=np.isfinite(y[max(0,t-W+1):t+1]);out[t,8]=valid.mean();out[t,9]=min(156,t-last_detection)/52 if last_detection>=0 else 3.;out[t,10]=last_detection>=0
        if t<W-1 or valid.sum()<cfg['min_valid']:streak=0;deltas.append(0.);postrates.append(0.);continue
        v=y[t-W+1:t+1];mask=np.isfinite(v);filled=np.where(mask,v,0.);b,e,sigma,_=robust_fit(base,filled,mask,cfg['sigma_floor']);L0=huber(e[mask]/sigma).sum();candidates=[]
        for lag,X in designs:
            beta,res,_,cov=robust_fit(X,filled,mask,cfg['sigma_floor']);gain=max(0.,2*(L0-huber(res[mask]/sigma).sum()));zr=-beta[7]/max(np.sqrt(max(cov[7,7],0)),1e-8);zl=beta[6]/max(np.sqrt(max(cov[6,6],0)),1e-8);rate=-beta[1];after=-(beta[1]+beta[7]);jump=beta[6];post=np.arange(W)>=W-1-lag;rmse=np.sqrt(np.mean(res[mask&post]**2)) if (mask&post).any() else 0
            candidates.append(dict(lag=lag,gain=gain,before=rate,after=after,delta=after-rate,jump=jump,zr=zr,zl=zl,rmse=rmse))
        c=max(candidates,key=lambda a:a['gain']);estimate=t-c['lag'];strong=c['gain']>=cfg['gain_threshold'] and ((abs(c['delta'])>=cfg['rate_floor'] and abs(c['zr'])>=cfg['z_threshold']) or (abs(c['jump'])>=cfg['level_floor'] and abs(c['zl'])>=cfg['z_threshold']))
        quiet=quiet+1 if c['gain']<cfg['gain_threshold']/2 else 0
        if not armed and (quiet>=cfg['quiet_weeks'] or (last_detection>=0 and t-last_detection>=cfg['refractory'] and np.sign(c['delta'])!=last_sign and estimate>last_estimate+13)):armed=True
        if strong and armed:
            streak=streak+1 if abs(estimate-pending)<=cfg['candidate_tolerance'] else 1;pending=estimate
        else:streak=0
        if streak>=cfg['confirmation'] and estimate>last_estimate+13:
            last_detection=t;last_estimate=estimate;last_sign=np.sign(c['delta']);armed=False;events.append(dict(detected=t,estimated=estimate,lag=c['lag'],rate_change=c['delta'],level_change=c['jump'],gain=c['gain']));streak=0
        deltas.append(c['delta']);postrates.append(c['after']);history=np.asarray(deltas[max(0,t-12):t+1]);agree=float((np.sign(history)==np.sign(c['delta'])).mean());change=c['after']-postrates[t-13] if t>=13 else 0.
        out[t]=[min(c['gain'],100)/20,100*c['before'],100*c['after'],100*c['delta'],100*c['jump'],np.clip(c['zr'],-10,10),np.clip(c['zl'],-10,10),c['lag']/52,mask.mean(),min(156,t-last_detection)/52 if last_detection>=0 else 3.,float(last_detection>=0),min(streak/cfg['confirmation'],1),100*c['rmse'],agree,100*change];last[t]=last_detection
    return out,last,events


def features(raw,clean,cfg):
    a,ra,ea=stream(raw,cfg);b,rb,eb=stream(clean,cfg);t=np.arange(len(a));rrecent=(ra>=0)&(t-ra<=26);crecent=(rb>=0)&(t-rb<=26);agreement=(abs(a[:,7]-b[:,7])<=6/52)&(a[:,0]>0)&(b[:,0]>0)
    X=np.column_stack([a,b,a[:,3]-b[:,3],a[:,0]-b[:,0],rrecent&~crecent,rrecent&crecent,agreement]);assert X.shape[1]==len(NAMES)
    return X,ra,rb,[dict(stream='raw',**e) for e in ea]+[dict(stream='clean',**e) for e in eb]


def age_bin(c,last):
    if last<0:return 'no_confirmed_change'
    age=int(c-last)
    if age<=13:return 'detected_0_13'
    if age<=26:return 'detected_14_26'
    if age<=52:return 'detected_27_52'
    return 'detected_gt52'
