"""Frozen-rule timings and calibration robustness, using only development scores."""
import json
from time import perf_counter_ns, process_time_ns
import numpy as np
import pandas as pd
import baseline_full_v2 as base
from split_tables import sections
from epoch_labels import target
from cumulative_ablation import DETECTORS, PATHS, FEATURES

def audit(cal,dev,lock,op,epoch,repeats):
    if lock['feature_reduced']['features']!=PATHS['E'] or lock['full']['features']!=FEATURES:
        raise ValueError('This benchmark requires the fixed full and E models')
    if len(cal)*epoch!=500 or not cal.label.eq(0).all():
        raise ValueError('Invalid reference period')
    truth=target(dev)
    parts=sections(dev)
    timings=[]
    sensitivity=[]
    versions=dict(full=(cal,dev),feature_reduced=(cal,dev))
    if op is not None:
        for reference,reduced in zip((cal,dev),op):
            if list(reference.source)!=list(reduced.source):raise ValueError('Source mismatch')
            np.testing.assert_allclose(reference[PATHS['E']],reduced[PATHS['E']],atol=1e-8,rtol=1e-8)
        versions['operation_reduced']=op
    for detector in DETECTORS:
        f=getattr(base,detector+'_flags')
        def predict(x,stats,m):
            return np.concatenate([f(x[p],stats,*([m] if detector=='ewma' else [])).sum(axis=1)>=m for p in parts])
        inputs={}
        expected={}
        for v,(c,d) in versions.items():
            entry=lock['full' if v=='full' else 'feature_reduced']
            cols=entry['features']
            m=int(entry['m'][detector])
            x=np.ascontiguousarray(d[cols].to_numpy(float))
            a=c[cols].to_numpy(float)
            st=base.calibrate(a)
            inputs[v]=(x,st,m)
            expected[v]=predict(x,st,m)
            if v=='operation_reduced':
                np.testing.assert_array_equal(expected[v],expected['feature_reduced'])
                continue
            for block in range(-1,5):
                keep=np.arange(len(c))//(len(c)//5)!=block
                s=base.calibrate(a[keep])
                pred=predict(x,s,m)
                scores=base.score(truth,pred)
                if block==-1: reference=scores['F1']
                sensitivity.append(dict(version=v,detector=detector,m=m,
                    omitted_start_s=100*block if block>=0 else 'none',seconds=int(keep.sum()*epoch),
                    syns=int(c.syn_count[keep].sum()),zero_width_features=int((s['lo']==s['hi']).sum()),
                    delta_F1=scores['F1']-reference,**scores))
        order=list(versions)
        for rep in range(repeats):
            for v in (order if rep%2==0 else order[::-1]):
                args=inputs[v]
                wall=perf_counter_ns()
                cpu=process_time_ns()
                pred=predict(*args)
                cpu=process_time_ns()-cpu
                wall=perf_counter_ns()-wall
                np.testing.assert_array_equal(pred,expected[v])
                timings.append(dict(version=v,detector=detector,m=args[2],repeat=rep+1,epochs=len(pred),
                    features=args[0].shape[1],cpu_ns=cpu,wall_ns=wall,cpu_ns_per_epoch=cpu/len(pred),
                    wall_ns_per_epoch=wall/len(pred),alarms=int(pred.sum())))
    return timings,sensitivity

def load(folder,name):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')

