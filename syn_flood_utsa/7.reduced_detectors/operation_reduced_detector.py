"""Replay and check retained measurements against the full extraction."""
import numpy as np
import pandas as pd
from epoch_labels import target
from feature_ablation import FEATURES
from split_tables import sections
from extract_features_syn_sketches import measure, E, MODES, IP, TCP, BITS
from split_pcap import segment
from overhead_benchmark import benchmark

def replay(args,root,folder,frames,size,freeze_sketch):
    sketch=[]
    operation=[]
    checks=[]
    costs=[]
    for split,df in zip(('calibration','validation','test'),frames):
        approx=df.copy()
        op=df.drop(columns=[c for c in FEATURES if c not in E]).copy()
        op[E]=op[E].astype(float)
        for sl in sections(df):
            g=df.iloc[sl]
            source=g.source.iloc[0]
            print('Checking packet replay',source,flush=True)
            with segment(args,root,g,size) as (stream,warm,duration):
                for mode in MODES:
                    columns=E if mode=='operation' else FEATURES
                    data=np.asarray(list(measure(stream(),size,duration,mode)))[int(warm/size):]
                    if mode=='sketch':
                        approx[columns]=approx[columns].astype(float)
                        approx.loc[g.index,columns]=data
                        continue
                    ref=g[columns].to_numpy(float)
                    np.testing.assert_allclose(data,ref,rtol=1e-8,atol=1e-8,err_msg=source+' '+mode)
                    checks.append(dict(split=split,source=source,mode=mode,rows=len(g),
                                  columns=len(columns),max_error=np.abs(data-ref).max()))
                    if mode=='operation':op.loc[g.index,E]=data
                if split=='validation':
                    # First ten contiguous seconds from each known class, cold state.
                    truth=target(g)
                    width=int(10/size)
                    for label in (0,1):
                        if len(truth)<width:continue
                        starts=np.flatnonzero(np.convolve((truth==label).astype(int),
                                              np.ones(width,int),'valid')==width)
                        if not len(starts):continue
                        start=warm+int(starts[0])*size
                        sample=[]
                        for t,ip,tcp,inbound in stream():
                            if t>=start+10:break
                            if t>=start:sample.append((t-start,ip,tcp,inbound))
                        for mode in MODES:
                            costs.append(dict(source=source,label=label,offset_s=start-warm,
                                         **benchmark(sample,10,size,mode,args.repeats)))
        sketch.append(approx)
        if split=="validation": freeze_sketch(*sketch)
        operation.append(op)
        op.to_csv(folder/(split+'_operation.csv'),index=False)
        approx.to_csv(folder/(split+'_sketch.csv'),index=False)
    pd.DataFrame(checks).to_csv(folder/'feature_checks.csv',index=False)
    pd.DataFrame(costs).to_csv(folder/'measurement_cost.csv',index=False)
    op=(operation[0],operation[2])
    return {'exact':(*frames,op),'sketch':(*sketch,op)}
