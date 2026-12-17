"""PVGIS/POA/Ross and raw WCPR preprocessing used by the benchmark."""
import numpy as np
import pandas as pd
import pvlib
from power_filter import CausalPowerFilter, PowerFilterConfig

def effective_poa(frame, facility, config):
    """Use sky and ground exactly once; angular-average IAM for diffuse light."""
    loc=pvlib.location.Location(facility['latitude'],facility['longitude'],facility['timezone'],facility['altitude_m'])
    solar=loc.get_solarposition(frame.index)
    dni=pvlib.irradiance.dni(frame.ghi,frame.dhi,solar.apparent_zenith).fillna(0).clip(lower=0)
    poa=pvlib.irradiance.get_total_irradiance(config['tilt'],config['azimuth'],solar.apparent_zenith,solar.azimuth,dni,frame.ghi,frame.dhi,dni_extra=pvlib.irradiance.get_extra_radiation(frame.index),model='perez')
    aoi=pvlib.irradiance.aoi(config['tilt'],config['azimuth'],solar.apparent_zenith,solar.azimuth)
    iam=pvlib.iam.martin_ruiz(aoi,a_r=.16)
    diffuse=pvlib.iam.martin_ruiz_diffuse(config['tilt'],a_r=.16)
    return (poa.poa_direct*iam+poa.poa_sky_diffuse*diffuse['sky']+poa.poa_ground_diffuse*diffuse['ground']).clip(lower=0).fillna(0),loc

def ross_temperature(g,ta,cfg):
    return ta+(cfg['noct_c']-20)*g/800

def tmy_reference(path,configuration):
    tmy=pd.read_csv(path,index_col=0,parse_dates=True)
    tmy.index=pd.DatetimeIndex(tmy.index).tz_convert(configuration['facility']['timezone'])
    frame=pd.DataFrame(dict(ghi=tmy.ghi,dhi=tmy.dhi,temp=tmy.temp_air),index=tmy.index)
    refs={};rows=[]
    for site,cfg in configuration['sites'].items():
        # Recompute DNI from GHI/DHI for both actual and TMY, using the same
        # corrected optical pipeline. Do not mix legacy double-counted optics.
        g,_=effective_poa(frame,configuration['facility'],cfg);ok=g.gt(0)&np.isfinite(frame.temp)
        refs[site]={}
        for name,temperature in [('ross',ross_temperature)]:
            tc=temperature(g,frame.temp,cfg);ref=float(np.average(tc[ok],weights=g[ok]))
            refs[site][name]=ref
            rows.append(dict(site=site,thermal=name,tref_tmy_c=ref,annual_mean_air_c=frame.temp.mean(),noct_c=cfg['noct_c'],ross_k_Km2_per_W=(cfg['noct_c']-20)/800,deltaT_at_STC_c=(cfg['noct_c']-20)*1000/800,gamma_pdc_per_C=cfg['gamma_pdc']))
    return refs,pd.DataFrame(rows)

def weekly_v3(daily,end):
    model=CausalPowerFilter(PowerFilterConfig.bootstrap_safe())
    f=pd.DataFrame([model.step(v) for v in daily.ratio.to_numpy()],index=daily.index)
    z=daily.copy();z['filtered_measured']=f.ratio_filtered*z.expected;z['repaired']=f.repaired.astype(int)
    w=z.resample('W-SUN').sum(min_count=1);w['available_at']=w.index+pd.DateOffset(days=1);w=w[w.available_at<=pd.Timestamp(end)]
    valid=w.n.ge(80)&w.expected.gt(0)
    incomplete=(z.expected.notna()&f.ratio_filtered.isna()).resample('W-SUN').max().reindex(w.index).fillna(True)
    w['raw']=(w.measured/w.expected).where(valid);w['clean']=(w.filtered_measured/w.expected).where(valid&~incomplete)
    assert w.raw.iloc[:52].notna().sum()>=40
    norm=float(w.raw.iloc[:52].median());assert norm>0
    w['y_raw']=w.raw/norm;w['y_clean']=w.clean/norm;w.iloc[:52,w.columns.get_indexer(['y_raw','y_clean'])]=np.nan
    w['repair13']=w.repaired.rolling(13,min_periods=1).sum()/91
    return w,norm,f

def selected_actual(path,cfg,facility,cutoff):
    """Same corrected physical selection as R.selected_actual, with exact
    daily clipping counts returned, requiring no older dataset artifacts.
    """
    names={'Active_Power':'power','Global_Horizontal_Radiation':'ghi','Diffuse_Horizontal_Radiation':'dhi','Weather_Temperature_Celsius':'temp'}
    raw=pd.read_csv(path,usecols=['timestamp',*names],on_bad_lines='skip');raw['timestamp']=pd.to_datetime(raw.timestamp,errors='coerce')
    raw=raw.dropna(subset=['timestamp']).drop_duplicates('timestamp',keep='first').sort_values('timestamp').set_index('timestamp').rename(columns=names).apply(pd.to_numeric,errors='coerce')
    raw.index=raw.index.tz_localize(facility['timezone'],ambiguous='NaT',nonexistent='NaT') if raw.index.tz is None else raw.index.tz_convert(facility['timezone'])
    raw=raw.loc[~raw.index.isna()];raw=raw.loc[(raw.index>=pd.Timestamp(cfg['commissioning_date'],tz=facility['timezone']))&(raw.index<=pd.Timestamp(cutoff,tz=facility['timezone']))]
    end=raw.index[-1];index=pd.date_range(raw.index[0].normalize(),end.normalize(),freq='D')
    physical=raw.ghi.between(0,1400)&raw.dhi.between(0,1400)&raw.temp.between(-20,60)&raw.power.between(-.02,1.1*cfg['inverter_kw']);frame=raw.loc[physical].copy();g,loc=effective_poa(frame,facility,cfg)
    cs=loc.get_clearsky(frame.index).ghi;csi=frame.ghi/cs.replace(0,np.nan);select=cs.ge(50)&csi.between(.8,1.15)&frame.dhi.le(frame.ghi*1.1+20)&g.ge(50);clip=frame.power.ge(.99*cfg['inverter_kw']);selected=frame.loc[select&~clip].copy();selected['gpoa']=g.loc[selected.index]
    clip_daily=(clip&select).resample('D').sum().reindex(index).fillna(0)
    return selected,index,end,int((clip&select).sum()),int((selected.power<=.001).sum()),clip_daily
