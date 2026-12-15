"""DNS-aligned SYN experiments. Existing source tables stay unchanged."""
import time
import numpy as np
import pandas as pd
import baseline_full_v2 as base
from cumulative_ablation import GROUPS, PATHS, DETECTORS
from split_tables import read_split
from epoch_labels import labels, target
from reduced_detector_common import flags
from feature_reduced_detector import develop

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(cal,dev,test,tag):
    keys=['source','utc_start' if 'utc_start' in cal else 'source_start']
    if keys[1] not in cal:
        keys=['source','epoch_start']
    together=pd.concat([cal,dev,test],ignore_index=True)
    if together.duplicated(keys).any() or together[keys].isna().any().any():
        raise ValueError(f'Overlapping or missing source times in {tag}')
    if set(dev.source)&set(test.source) or set(cal.source)&set(test.source):
        raise ValueError('Test capture also used in calibration or development')
    if list(labels(dev))!=list(labels(test)):
        raise ValueError('Inconsistent label policies')
    if 'label_method' in together and together.label_method.nunique()!=1:
        raise ValueError('Mixed label methods')

def evaluate(cal,test,locked,out,operation=None):
    rows=[]
    preds=test[[k for k in ('epoch_start','source','source_start','utc_start','event','label') if k in test]].copy()
    for name,y in labels(test).items():
        preds['truth_'+name]=y
    primary=next(iter(labels(test)))
    for version,entry in locked.items():
        keep=entry['features']
        for variant in ([version,'operation_reduced'] if version=='feature_reduced' and operation is not None else [version]):
            a,b=operation if variant=='operation_reduced' else (cal,test)
            stats=base.calibrate(a[keep].to_numpy(float))
            for d,m in entry['m'].items():
                start=time.process_time()
                count=flags(b,keep,stats,d,m).sum(axis=1)
                pred=count>=m
                seconds=time.process_time()-start
                if variant=='operation_reduced':
                    if not np.array_equal(count,preds['feature_reduced_'+d+'_votes']):
                        raise ValueError('Operation replay vote mismatch')
                preds[variant+'_'+d+'_votes']=count
                preds[variant+'_'+d]=pred.astype(int)
                for name,y in labels(test).items():
                    rows.append(dict(version=variant,candidate=entry['candidate'],features=' '.join(keep),
                                     n_features=len(keep),detector=d,m=m,ground_truth=name,
                                     detector_cpu_s=seconds,unknown_alarms=int(pred[y==-1].sum()),
                                     **base.score(y,pred)))
    if operation is not None:
        checks=[]
        for d in DETECTORS:
            n=lambda suffix: int((preds['feature_reduced_'+d+suffix]!=preds['operation_reduced_'+d+suffix]).sum())
            checks.append(dict(detector=d,windows=len(test),vote_mismatches=n('_votes'),prediction_mismatches=n('')))
        pd.DataFrame(checks).to_csv(out/'prediction_checks.csv',index=False)
        if any(c['prediction_mismatches'] for c in checks):
            raise ValueError('Prediction equivalence failed')
    preds.to_csv(out/'predictions.csv',index=False)
    all_scores=pd.DataFrame(rows)
    all_scores.to_csv(out/'all_labels.csv',index=False)
    main=all_scores[all_scores.ground_truth==primary].copy()
    ref=main[main.version=='full'].set_index('detector')
    for k in ('F1','FPR','recall','precision'):
        main['delta_'+k]=main[k]-main.detector.map(ref[k])
    main.to_csv(out/'test_results.csv',index=False)
    return main

