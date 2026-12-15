"""Freeze a fixed reduced candidate using development rows only."""
import json
import baseline_full_v2 as base
from cumulative_ablation import SETS, plot
from epoch_labels import target
from redundancy_analysis import analyse
from reduced_detector_common import flags
from baseline_full import tune

def develop(cal,dev,out,candidate,plots):
    out.mkdir(parents=True)
    analyse(dev,out)
    best=tune(cal,dev,out)
    if plots:plot(best,out)
    frozen={}
    for version,key in [('full','full'),('feature_reduced',candidate)]:
        choice=best[best.candidate==key]
        m={r.detector:int(r.m) for r in choice.itertuples()}
        frozen[version]=dict(candidate=key,features=SETS[key],m=m)
        # Reproduce the winning votes with the unbatched DNS reference methods.
        stats=base.calibrate(cal[SETS[key]].to_numpy(float))
        for row in choice.itertuples():
            pred=flags(dev,SETS[key],stats,row.detector,row.m).sum(axis=1)>=row.m
            scores=base.score(target(dev),pred)
            if any(scores[k]!=getattr(row,k) for k in ('TP','FP','TN','FN')):
                raise ValueError('Reference mismatch on development')
    (out/'frozen.json').write_text(json.dumps(frozen,indent=2))
    return frozen
