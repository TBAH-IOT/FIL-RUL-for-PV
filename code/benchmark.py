"""Nested held-site benchmark for event-conditioned slope covariance contraction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gmb_distribution as gmb
import kalman as K
import phase_detector
from prepare import KALMAN, META, ROOT
from readout import GATES, evidence, median
import recent
import sys as _sys
_sys.path.insert(0,str(Path(__file__).resolve().parent/'phase2'))
import glr

THRESHOLDS = (.90,.875,.85,.80)
GRID = np.array([0.,.01,.02,.05,.10,.15,.21,.25,.33,.50,.75,1.])
KEY = ["site","threshold","C"]
CP = json.loads((ROOT/"config/gate_changepoint.json").read_text())["detector"]
PHASE = json.loads((ROOT/"config/phase_detector_validation.json").read_text())
GLR_ARMS = {}
PRIMARY = sorted(s for s,c in META["sites"].items() if c["cohort"]=="primary")


def state_frame(site,x,factor,threshold,c,t):
    h = x[c,0]*factor
    rate = -52*K.DT*x[c,1]
    return pd.DataFrame(dict(site=site,C=c,threshold=threshold,T_value=t,
                             d=np.maximum(1000*(h-threshold),.001),
                             nu=1000*factor*np.maximum(rate,1e-4)/52))


def origins(teacher):
    centers = np.flatnonzero(abs(np.diff(100*teacher,n=2))>1e-8)+1
    bends = [a for a in np.split(centers,np.flatnonzero(np.diff(centers)>1)+1) if len(a)]
    for threshold in THRESHOLDS:
        hit = np.flatnonzero(teacher<=threshold)
        if not len(hit):continue
        end = int(hit[0])
        c = np.arange(max(156,end-52),end,4)
        yield threshold,end,np.array([i for i in c if not any(a[0]<end and a[-1]>i for a in bends)],dtype=int)


def prepare_site(task):
    site,path = task
    a = np.load(path/f"{site}.npz")
    obs = dict(y=a["y_clean"],repair13=a["repair13"],rs=np.ones(len(a["y_clean"])))
    base = recent.replay_bank(obs,KALMAN,multipliers=[1])
    native = base["x"][:,0]
    train=[]
    for th in THRESHOLDS[:3]:
        run = np.convolve((a["spline"]<=th).astype(int),np.ones(13,dtype=int),mode="valid")
        hits = np.flatnonzero(run==13)
        if len(hits) and hits[0]>156:
            end = hits[0]
            c = np.arange(156,end,4)
            if len(c)>26:c=c[np.unique(np.round(np.linspace(0,len(c)-1,26)).astype(int))]
            train.append(state_frame(site,native,float(a["source_factor"]),th,c,end-c))
    factor=float(a["eval_factor"])
    h=native[:,0].copy()
    h[~np.isfinite(obs["y"])]=np.nan
    scan,_=phase_detector.scan(h,CP)
    detected=phase_detector.alarms(scan,CP,PHASE["phase"],"old_any",CP["gain_threshold"])
    times=np.array([e["detected"]+1 for e in detected if e["detected"]>=156 and e["detected"]+1<len(h)
                    and phase_detector.is_rate(scan[e["detected"]],PHASE["phase"])],dtype=int)
    events=evidence(obs,base,KALMAN,times,factor)
    query=[(th,end,c) for th,end,c in origins(a["bent"]) if len(c)]
    if not query:return site,train,[],events
    stop=max(int(c.max()) for _,_,c in query)
    policies=[("off",1.,native)]
    for gate in GATES:
        shape=(len(h),len(GRID))
        level=np.zeros(shape)
        scale=np.ones(shape)
        activate=events.loc[events[gate].astype(bool),"C"].to_numpy(int)
        level[activate,:]=(.5/(100*factor))**2
        scale[activate,:]=np.sqrt(GRID)
        x=recent.replay_bank(obs,KALMAN,stop=stop,multipliers=np.ones(len(GRID)),
                             level_jump_var=level,slope_sd_scale=scale)["x"]
        policies.extend((gate,rho,x[:,j]) for j,rho in enumerate(GRID))
    for name,cfg in GLR_ARMS.items():
        g=glr.run(obs["y"],KALMAN,cfg)
        policies.append((name,0.,g["xsoft"] if name.endswith("soft") else g["x"]))
    frames=[]
    for gate,rho,x in policies:
        for th,end,c in query:
            z=state_frame(site,x,factor,th,c,end-c)
            frames.append(z.assign(gate=gate,rho=rho,issue_date=a["dates"][c],endpoint_date=a["dates"][end]))
    return site,train,frames,events


def source_fingerprint(train):
    columns=["site","threshold","C","T_value","d","nu"]
    canonical=train.sort_values(KEY)[columns]
    return hashlib.sha256(canonical.to_csv(index=False,float_format="%.9f").encode()).hexdigest()


def fit_head(task):
    sources,train,out,reference=task
    if reference is not None:
        entry=reference.get(source_fingerprint(train))
        if entry is None or tuple(entry["source_sites"])!=sources:
            raise ValueError("Weekly calibration data differ from the reference heads. Run without --reference-heads.")
        return sources,entry["parameters"]
    key=hashlib.sha256(train.to_csv(index=False).encode()+Path(gmb.__file__).read_bytes()).hexdigest()
    path=out/f"{key}.json"
    if path.exists():
        return sources,json.loads(path.read_text())["parameters"]
    p0,_=gmb.fit(train,False)
    p,diagnostics=gmb.fit(train,True,p0)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(source_sites=sources,**diagnostics),indent=2))
    tmp.replace(path)
    print("Fit GMB on",len(sources),"sites",flush=True)
    return sources,p.tolist()


def evaluate(frame,params):
    out=frame.copy()
    out["pred"]=median(out,params)
    out["AE"]=abs(out.pred-out.T_value)
    return out


def run(weekly,out,workers,reference=None):
    out.mkdir(parents=True,exist_ok=True)
    heads=out/"heads"
    heads.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        prepared=list(pool.map(prepare_site,[(site,weekly) for site in PRIMARY]))
    train=pd.concat([v for _,a,_,_ in prepared for v in a],ignore_index=True)
    q=pd.concat([v for _,_,a,_ in prepared for v in a],ignore_index=True)
    events=pd.concat([e.assign(site=s) for s,_,_,e in prepared],ignore_index=True)
    events.to_csv(out/"alarms.csv",index=False)
    folds={}
    groups=set()
    for held in PRIMARY:
        source=tuple(s for s in PRIMARY if s!=held)
        sets=[(source[k::3],tuple(s for s in source if s not in source[k::3])) for k in range(3)]
        folds[held]=(source,sets)
        groups.update([source,*[x[1] for x in sets]])
    tasks=[(s,train[train.site.isin(s)],heads,reference) for s in sorted(groups)]
    with ProcessPoolExecutor(workers) as pool:
        fitted=dict(pool.map(fit_head,tasks))
    pred=[]; selections=[]
    for held,(source,sets) in folds.items():
        qq=q[q.gate.isin(["off",*GATES])]
        cv=pd.concat([evaluate(qq[qq.site.isin(val)],fitted[part]) for val,part in sets])
        assert not cv.duplicated(KEY+["gate","rho"]).any()
        assert held not in set(cv.site) and set(cv.site)<=set(source)
        cells=cv.groupby(["site","threshold","gate","rho"]).AE.mean().reset_index()
        grid=cells.groupby(["threshold","gate","rho"]).AE.mean().groupby(["gate","rho"]).mean()
        ranked=grid.rename("source_MAE").reset_index().sort_values(["source_MAE","rho","gate"],ascending=[True,False,True])
        best=ranked.iloc[0]
        selections.append(ranked.assign(held=held,selected=ranked.index==best.name))
        test=q[q.site==held]
        chosen=test[(test.gate==best.gate)&(test.rho==best.rho)]
        pred.extend([evaluate(test[test.gate=="off"],fitted[source]).assign(arm="Q1"),
                     evaluate(chosen,fitted[source]).assign(arm="main")])
        for name in GLR_ARMS:
            pred.append(evaluate(test[test.gate==name],fitted[source]).assign(arm=name))
    p=pd.concat(pred,ignore_index=True)
    assert not p.duplicated(KEY+["arm"]).any()
    p.to_csv(out/"predictions.csv",index=False)
    pd.concat(selections).to_csv(out/"selection.csv",index=False)
    site=p.groupby(["site","threshold","arm"]).AE.agg(MAE="mean",origins="size").reset_index()
    site.to_csv(out/"by_site.csv",index=False)
    case=(site.site=="DKA_site_16A")&(site.threshold==.8)
    tabs=[]
    for name,subset in [("full",site),("without_16A_at_80",site[~case]),("16A_at_80",site[case])]:
        tab=subset.groupby(["threshold","arm"]).agg(MAE=("MAE","mean"),sites=("site","size"),origins=("origins","sum"))
        tabs.append(tab.reset_index().assign(cohort=name))
    pd.concat(tabs).to_csv(out/"summary.csv",index=False)
    print(pd.concat(tabs).to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weekly",type=Path,default=ROOT/"runs/weekly")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/benchmark")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--reference-heads",action="store_true",
                        help="Reuse published heads only when the source calibration fingerprint matches.")
    args=parser.parse_args()
    missing=[s for s in PRIMARY if not (args.weekly/f"{s}.npz").is_file()]
    if missing:parser.error("Run prepare.py for missing sites: "+", ".join(missing))
    reference=json.loads((ROOT/"reference/gmb_heads.json").read_text()) if args.reference_heads else None
    run(args.weekly,args.out,args.workers,reference)


if __name__=="__main__":
    main()
