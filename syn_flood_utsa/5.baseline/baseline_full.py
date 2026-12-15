"""Sweep m for every detector and experiment on development data."""
import numpy as np
import pandas as pd
import baseline_full_v2 as base
from epoch_labels import target
from split_tables import sections
from reduced_detector_common import flags
from cumulative_ablation import DETECTORS, SETS, FEATURES

def tune(cal,dev,out):
    # Each candidate and m has its own EWMA state. Vectorize over trials, not time.
    stats=base.calibrate(cal[FEATURES].to_numpy(float))
    pd.DataFrame(dict(feature=FEATURES,**stats,zero_width=stats['lo']==stats['hi'])).to_csv(
        out/'calibration_stats.csv',index=False)
    trials=[(name,m) for name,fs in SETS.items() for m in range(1,len(fs)+1)]
    active=np.array([[f in SETS[name] for f in FEATURES] for name,m in trials],dtype=np.int16)
    thresholds=np.array([m for name,m in trials])
    y=target(dev)
    x=dev[FEATURES].to_numpy(float)
    sweep=[]
    for detector in DETECTORS:
        if detector=='ewma':
            pred=np.empty((len(x),len(trials)),bool)
            floor=stats['sd']*.5
            for part in sections(dev):
                mu=np.tile(stats['mu'],(len(trials),1))
                var=np.tile(stats['sd']**2,(len(trials),1))
                for i in range(part.start,part.stop):
                    delta=x[i]-mu
                    abnormal=np.abs(delta)/np.maximum(np.sqrt(var),floor)>3.
                    pred[i]=(abnormal*active).sum(axis=1)>=thresholds
                    update=(~pred[i])[:,None]
                    mu+=np.where(update,.1*delta,0.)
                    var=np.where(update,.9*(var+.1*delta*delta),var)
        else:
            static=flags(dev,FEATURES,stats,detector,1)
            pred=(static.astype(np.int16)@active.T)>=thresholds
        for (name,m),p in zip(trials,pred.T):
            sweep.append(dict(candidate=name,detector=detector,m=m,n_features=len(SETS[name]),
                              features=' '.join(SETS[name]),**base.score(y,p)))
    df=pd.DataFrame(sweep)
    df.to_csv(out/'m_sweep.csv',index=False)
    best=df.sort_values(['F1','FPR','m'],ascending=[False,True,True]).drop_duplicates(
        ['candidate','detector']).copy()
    ref=best[best.candidate=='full'].set_index('detector')
    for metric in ['F1','FPR','recall','precision']:
        best['delta_'+metric]=best[metric]-best.detector.map(ref[metric])
    best.to_csv(out/'development.csv',index=False)
    return best
