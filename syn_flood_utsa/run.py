"""Reproduce the UTSA SYN study. Existing reference results stay unchanged."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
for folder in sorted(ROOT.iterdir()):
    if folder.is_dir() and folder.name[:1].isdigit():
        sys.path.insert(0, str(folder))
from split_tables import read_split
from final_evaluation import evaluate, validate
from feature_reduced_detector import develop
from detector_cost import audit
from resources import benchmark_packets, summaries
from operation_reduced_detector import replay

DATA = ROOT/'1.5.dataset_split'
FINAL = ROOT/'8.final_testing'
COST = ROOT/'8.overhead_benchmark'
PARTS = ('calibration','validation','test')

def load(path):
    return pd.read_csv(path, float_precision='round_trip')

def check():
    files = json.loads((ROOT/'notes'/'checksums.json').read_text())
    for name, expected in files.items():
        path = ROOT/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed data or reference file: {name}')
    scores = load(FINAL/'results.csv')
    if len(scores)!=54 or scores.duplicated(['epoch','mode','version','detector']).any():
        raise ValueError('Expected 54 distinct detector results')
    for stem,cols in [('prediction',['vote_mismatches','prediction_mismatches']),('flag',['flag_mismatches'])]:
        checks=load(FINAL/(stem+'_equivalence.csv'))
        if checks.empty or not checks[cols].eq(0).all().all():
            raise ValueError('Reference mismatch in '+stem)
    print(f'PASS | {len(files)} saved files verified | 54 reference scores')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Only verify the bundled data and references')
    parser.add_argument('--sizes',nargs='+',choices=['0.5','1','5'],default=['0.5','1','5'])
    parser.add_argument('--replay',type=Path,help='Folder with the nine prepared .classic captures')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--detector-repeats',type=int,default=30)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if min(args.repeats,args.detector_repeats)<1 or len(set(args.sizes))!=len(args.sizes):
        parser.error('Choose positive repeats and unique sizes')
    check()
    if args.check:return
    if args.replay:
        for name,digest in json.loads((COST/'run_config.json').read_text())['capture_sha256'].items():
            if Path(name).name!=name:raise ValueError('Invalid capture name')
            p=args.replay/name
            if not p.is_file():parser.error('Missing prepared capture '+str(p))
            if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:parser.error('Capture differs from reference '+str(p))
    dest=args.out or ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True,exist_ok=False)
    print('Output',dest,flush=True)
    config=dict(status='running',dataset='UTSA',mode='packet replay' if args.replay else 'saved tables',
                sizes=args.sizes,detector_repeats=args.detector_repeats,repeats=args.repeats if args.replay else 0)
    def save(): (dest/'run_config.json').write_text(json.dumps(config,indent=2))
    save()
    scores,raw,times,sensitivity=[],[],[],[]
    for s in args.sizes:
        tag=s+'s'
        folder=dest/tag
        print('Processing',tag,flush=True)
        cal,dev,test=[read_split(DATA,p,tag) for p in PARTS]
        validate(cal,dev,test,tag)
        locks={}
        def freeze(a,b):
            locks['sketch']=develop(a,b,folder/'sketch','E',True)
        locks['exact']=develop(cal,dev,folder/'exact','E',True)
        if args.replay:
            modes=replay(args,DATA,folder,[cal,dev,test],float(s),freeze)
            ops=[load(folder/(p+'_operation.csv')) for p in PARTS]
        else:
            approx=[load(DATA/'sketch'/f'{p}_{tag}.csv') for p in PARTS]
            ops=[load(FINAL/'operation_reduced_features'/tag/(p+'_operation.csv')) for p in PARTS]
            freeze(*approx[:2])
            pair=(ops[0],ops[2])
            modes={'exact':(cal,dev,test,pair),'sketch':(*approx,pair)}
        for mode,(a,b,c,op) in modes.items():
            out=folder/mode
            locked=locks[mode]
            if locked!=json.loads((FINAL/'settings'/tag/mode/'frozen.json').read_text()):
                raise ValueError('Development settings differ from reference for '+tag+' '+mode)
            keep=locked['feature_reduced']['features']
            for original,reduced in zip([a,b,c],ops):
                np.testing.assert_array_equal(original.source,reduced.source)
                np.testing.assert_allclose(original[keep],reduced[keep],rtol=1e-8,atol=1e-8)
            result=evaluate(a,c,locked,out,op)
            meta=dict(dataset='Experiment_B',epoch=float(s),mode=mode)
            scores.append(result.assign(**meta))
            t,r=audit(a,b,locked,ops[:2],float(s),args.detector_repeats)
            times.append(pd.DataFrame(t).assign(**meta))
            sensitivity.append(pd.DataFrame(r).assign(**meta))
        if args.replay:
            raw.extend(dict(dataset='Experiment_B',**r) for r in benchmark_packets(args,DATA,dev,float(s)))
    result=pd.concat(scores,ignore_index=True)
    result.to_csv(dest/'results.csv',index=False)
    ref=load(FINAL/'results.csv')
    ref=ref[ref.epoch.isin(list(map(float,args.sizes)))]
    keys=['epoch','mode','detector','version']
    def ordered(df):return df.drop(columns=['detector_cpu_s']).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(result),ordered(ref),check_exact=False,atol=1e-10,rtol=1e-10)
    t=pd.concat(times,ignore_index=True)
    t.to_csv(dest/'detector_trials.csv',index=False)
    t.groupby(keys,as_index=False)[['cpu_ns_per_epoch','wall_ns_per_epoch']].median().to_csv(dest/'detector_summary.csv',index=False)
    pd.concat(sensitivity,ignore_index=True).to_csv(dest/'calibration_sensitivity.csv',index=False)
    if raw:
        pd.DataFrame(raw).to_csv(dest/'measurement_trials.csv',index=False)
        summaries(raw).to_csv(dest/'measurement_summary.csv',index=False)
    config['status']='complete'
    save()
    print('PASS |',len(result),'scores reproduced |',dest)
if __name__=='__main__':main()
