"""Final reserved-data evaluation. No feature selection or threshold optimization."""
import argparse
import json
import math
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import baseline_full_v2 as base
import reduced_detector_common as c

HERE = Path(__file__).resolve().parent
SIZES, MODES = c.SIZES, c.MODES
KEEP = c.retained('E')
VERSIONS = ('full_baseline', 'feature_reduced', 'operation_reduced')
METRICS = ['precision','recall','F1','FPR','FNR','accuracy']
START, END = 1543677290., 1543677760.
CAL_HASHES = {0.5:'c3d4db22adc4f54225f9d44786a4bb37711f45ff8b3a1d5e619f5d4204d1d4fa',1.:'9cf46849a4e457ac4db1cad24d008021507df4d24c15d17604cd2216f24d38f9',5.:'1b3c69a6615063d9dc505847349238bb8a8e0e827e56edf41b57e331707f7756'}
FROZEN_HASHES = {
 'baseline_full_v2.py':'b8dcbb2d2f8e630e15807c1732e9019ac0d2817b47cc63921c5e107c9d062e6e',
 'reduced_detector_common.py':'1b83f79b6b43dc46aab988f50ade914b125d6d19047d20bd6080b93a57cf6bd5',
 'extract_features_dns_sketches.py':'7ae279115065a01099c9fade26004093a3fcab87b98a4768bc4f5fd3e5073c1d',
 'cumulative_results.csv':'28886296c242d2c2ab12948a63e2f178cd18546a97c9f0203f021272a4f2c8dc',
 'development_baseline_results.csv':'30a7c4048881ce74228ce546e39816ae6fdb28e6032e5fabd8035cb68616187f'}

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=c.ROOT)
    p.add_argument('--benign-test',type=Path)
    p.add_argument('--benign-pcap',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    b=a.root/'2.benign traffic 10gb'
    split=a.root/'1.5_cic2019_split_sel_dev_test'
    a.calibration=b/'features'/'partition_00000_20170703135558'
    a.benign_test=a.benign_test or b/'features'/'partition_00031_20170703181418'
    if not a.benign_test.name.startswith('partition_00031_'):
        p.error('Benign testing must be the agreed partition 00031')
    a.testing=split/'testing'
    a.manifest=split/'split_manifest.json'
    a.pcaps=a.root/'pcaps'/'dns_amplification_pcaps'
    a.benign_pcap_dir=b/'partitions_reordered'
    a.output=a.output or a.root/'8.final_testing'
    a.reference=HERE/'cumulative_results.csv'
    a.candidate='E'
    return a

def frozen_references(a):
    for name,h in FROZEN_HASHES.items():
        if c.sha(HERE/name)!=h:
            raise ValueError(f'Frozen reference or implementation changed: {name}')
    red=c.read_reference(a,KEEP)
    full=pd.read_csv(HERE/'development_baseline_results.csv')
    if full.duplicated(c.KEYS).any() or set(full[c.KEYS].itertuples(index=False,name=None))!=set(red.index):
        raise ValueError('Invalid baseline reference keys')
    full=full.set_index(c.KEYS)
    if not (full.ground_truth=='label_10').all() or not full.m.between(1,17).all() or not (full.m==full.m.astype(int)).all():
        raise ValueError('Invalid baseline reference')
    for col in ['m',*c.COUNTS,*c.METRICS]:
        if not np.allclose(full.loc[red.index,col],red['baseline_'+col],rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError(f'Baseline and cumulative reference disagree: {col}')
    return full,red

def check_grid(d,s,start,end):
    if not np.array_equal(d.epoch_start.to_numpy(float),np.arange(start,end,s)):
        raise ValueError(f'Unexpected reserved testing grid for {s:g}s')

def load(a):
    for folder in (a.calibration,a.testing,a.benign_test):
        c.config_check(folder)
    r=read_json(a.testing/'label_report.json')
    if (r['start_epoch'],r['end_epoch_exclusive'])!=(START,END) or r['offset_hours_added_to_csv']!=4 or r['fragment_window_ms']!=10 or not r['packet_counts_match_features']:
        raise ValueError('Unexpected label report')
    data={}
    for s in SIZES:
        if c.sha(a.calibration/f'features_{s:g}s.csv')!=CAL_HASHES[s]:
            raise ValueError(f'Calibration {s:g}s file differs from development; restore original file')
        cal=base.read_features(a.calibration,s)
        test=base.read_development(a.testing,s)
        ben=base.read_features(a.benign_test,s)
        check_grid(test,s,START,END)
        lab=pd.read_csv(a.testing/f'labels_{s:g}s.csv').sort_values('epoch_start').reset_index(drop=True)
        unknown=lab.unmatched+lab.ambiguous
        if not (lab.attack_pkts+lab.benign_pkts+unknown==lab.pkts).all() or int(lab.pkts.sum())!=r['total_packets']:
            raise ValueError('Label packet totals disagree')
        for col,n in r['packet_counts'].items():
            if int(lab[col].sum())!=n:
                raise ValueError(f'Label report mismatch: {col}')
        for t in (10,25,50):
            label=f'label_{t}'
            y=np.where(lab.pkts==0,-1,np.where(100*lab.attack_pkts>=t*lab.pkts,1,np.where(100*(lab.attack_pkts+unknown)<t*lab.pkts,0,-1)))
            counts={str(int(k)):int(v) for k,v in lab[label].value_counts().items()}
            if not np.array_equal(y,lab[label]) or counts!=r['label_counts'][f'{s:g}s'][str(t)]:
                raise ValueError(f'Label rule/report mismatch: {s:g}s {label}')
            ben[label]=0
        data[s]={'calibration':cal,'testing':test,'benign':ben}
        print(f'{s:g}s: testing {len(test)} epochs; benign {len(ben)} epochs',flush=True)
    return data

def test_paths(a):
    m=read_json(a.manifest)
    if float(m['split_boundaries'][1])!=START or not END<=float(m['end'])<END+.5:
        raise ValueError('Manifest differs from the reserved testing interval')
    paths=[]
    for f in m['files']:
        if float(f['last'])>=START and float(f['first'])<END:
            name=f['file']
            if Path(name).name!=name or '/' in name or '\\' in name:
                raise ValueError('Invalid capture filename')
            p=a.pcaps/name
            if not p.is_file(): raise FileNotFoundError(p)
            paths.append(p)
    if not paths or len(set(paths))!=len(paths): raise ValueError('Missing or duplicate test captures')
    return paths

def replay(a,data,paths,ben):
    import extract_features_dns_sketches as ext
    actual={s:{} for s in SIZES}
    report=[]
    for source,files,bounds in [('benign',[ben],None),('testing',paths,(START,END))]:
        print(f'\nReplaying {source} with only candidate E measurement structures',flush=True)
        frames={s:data[s][source] for s in SIZES}
        result=c.extract(files,frames,'E',ext,bounds)
        folder=a.output/'operation_reduced_features'/source
        folder.mkdir(parents=True,exist_ok=True)
        for s,d in result.items():
            d.to_csv(folder/f'features_{s:g}s.csv',index=False)
            report.extend(c.compare_features(d,frames[s],KEEP,source,s))
            actual[s][source]=d
        eq=pd.DataFrame(report)
        eq.to_csv(a.output/'feature_equivalence.csv',index=False)
        if eq.mismatches.sum():
            raise ValueError('Retained feature mismatch: see feature_equivalence.csv. No retuning.')
    return actual

def score(y,pred):
    r=base.score(y,pred)
    r['accuracy']=(r['TP']+r['TN'])/r['scored_epochs'] if r['scored_epochs'] else float('nan')
    r['indeterminate_alarms']=int(((np.asarray(y)==-1)&pred).sum())
    r['total_epochs']=len(y)
    r['scored_fraction']=r['scored_epochs']/len(y)
    return r

def evaluate(data,actual,full,red,out):
    rows=[]; source_rows=[]; eq_rows=[]; stats=[]; profiles=[]; comparisons=[]
    indices=[base.FEATURES.index(f) for f in KEEP]
    pred_dir=out/'predictions'; pred_dir.mkdir(exist_ok=True)
    for s in SIZES:
        frames=data[s]
        profile=base.hist_profile(frames['calibration']).mean(axis=0)
        profiles.extend(dict(epoch=s,bin=i,share=float(v)) for i,v in enumerate(profile))
        metadata=pd.concat([frames[n][['epoch_start','pkts',*base.LABELS]].assign(source=n) for n in ('testing','benign')],ignore_index=True)
        for mode in MODES:
            st=base.calibrate(base.matrix(frames['calibration'],mode,profile))
            st_red={k:v[indices] for k,v in st.items()}
            stats.extend(dict(epoch=s,mode=mode,feature=f,retained=f in KEEP,**{k:float(v[i]) for k,v in st.items()}) for i,f in enumerate(base.FEATURES))
            xs=[base.matrix(frames[n],mode,profile) for n in ('testing','benign')]
            rs=[x[:,indices] for x in xs]
            ops=[c.reduced_matrix(actual[s][n],mode,profile,KEEP) for n in ('testing','benign')]
            for detector in base.DETECTORS:
                key=(s,mode,detector)
                mf,mr=int(full.loc[key,'m']),int(red.loc[key,'m'])
                all_preds={}; all_flags={}
                for version,mat,cal,m,features in [(VERSIONS[0],xs,st,mf,base.FEATURES),(VERSIONS[1],rs,st_red,mr,KEEP),(VERSIONS[2],ops,st_red,mr,KEEP)]:
                    # Each unrelated capture starts with fresh detector state.
                    flags=np.concatenate([c.flags(x,cal,detector,m) for x in mat])
                    votes=flags.sum(axis=1); pred=votes>=m
                    all_preds[version]=pred; all_flags[version]=flags
                    info=dict(version=version,epoch=s,mode=mode,detector=detector,m=m,n_features=len(features))
                    for label in base.LABELS:
                        rows.append(dict(**info,ground_truth=label,**score(metadata[label],pred)))
                        for source in ('testing','benign'):
                            mask=metadata.source.to_numpy()==source
                            source_rows.append(dict(**info,ground_truth=label,source=source,**score(metadata.loc[mask,label],pred[mask])))
                    pf=metadata.copy(); pf['prediction']=pred.astype(int); pf['anomalous_features']=votes
                    for i,f in enumerate(features): pf['flag_'+f]=flags[:,i].astype(int)
                    pf.to_csv(pred_dir/f'{version}_{s:g}s_{mode}_{detector}.csv',index=False)
                f,r,o=[all_preds[v] for v in VERSIONS]
                for source in ('testing','benign'):
                    mask=metadata.source.to_numpy()==source
                    eq_rows.append(dict(epoch=s,mode=mode,detector=detector,source=source,epochs=int(mask.sum()),prediction_mismatches=int((r[mask]!=o[mask]).sum()),flag_mismatches=int((all_flags[VERSIONS[1]][mask]!=all_flags[VERSIONS[2]][mask]).sum())))
                for label in base.LABELS:
                    y=metadata[label].to_numpy(); fscore=score(y,f); rscore=score(y,r); oscore=score(y,o)
                    for v,p,sc in [(VERSIONS[1],r,rscore),(VERSIONS[2],o,oscore)]:
                        comparisons.append(dict(version=v,epoch=s,mode=mode,detector=detector,ground_truth=label,**{'baseline_'+k:fscore[k] for k in METRICS},**{k:sc[k] for k in METRICS},**{'delta_'+k:sc[k]-fscore[k] for k in METRICS},prediction_disagreements=int((f!=p).sum()),scored_prediction_disagreements=int(((f!=p)&(y!=-1)).sum()),no_worse_F1_FPR_FNR=bool(sc['F1']>=fscore['F1']-1e-12 and sc['FPR']<=fscore['FPR']+1e-12 and sc['FNR']<=fscore['FNR']+1e-12)))
                print(f'{s:g}s {mode} {detector}: F1 full={score(metadata.label_10,f)["F1"]:.6f}, reduced={score(metadata.label_10,r)["F1"]:.6f}',flush=True)
    df=pd.DataFrame(rows)
    df[df.ground_truth=='label_10'].to_csv(out/'results.csv',index=False)
    df[df.ground_truth!='label_10'].to_csv(out/'sensitivity.csv',index=False)
    pd.DataFrame(source_rows).to_csv(out/'per_source_results.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'calibration_stats.csv',index=False)
    pd.DataFrame(profiles).to_csv(out/'histogram_profile.csv',index=False)
    eq=pd.DataFrame(eq_rows); eq.to_csv(out/'prediction_equivalence.csv',index=False)
    if len(df)!=162 or eq.prediction_mismatches.sum() or eq.flag_mismatches.sum():
        raise ValueError('Unexpected result count or reduced prediction/flag mismatch; inspect outputs')

def main():
    a=args()
    folders=[a.calibration,a.testing,a.benign_test]
    if len(set(f.resolve() for f in folders))!=3: raise ValueError('Inputs must be separate')
    if any(a.output.resolve()==f.resolve() or f.resolve() in a.output.resolve().parents for f in folders): raise ValueError('Output must be outside inputs')
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())): raise FileExistsError(f'Output not empty: {a.output}; choose new --output')
    full,red=frozen_references(a)
    data=load(a)
    paths=test_paths(a)
    ben=c.raw_file(a.benign_pcap_dir,a.benign_test.name,a.benign_pcap)
    if not ben.name.startswith(a.benign_test.name) or ben.resolve() in [p.resolve() for p in paths]: raise ValueError('Incorrect benign raw capture')
    import extract_features_dns_sketches
    a.output.mkdir(parents=True,exist_ok=True)
    config=dict(status='running',candidate='E',retained_features=KEEP,versions=VERSIONS,sizes=SIZES,modes=MODES,detectors=base.DETECTORS,testing_interval=[START,END],testing=str(a.testing),benign_testing=str(a.benign_test),calibration=str(a.calibration),raw_testing_files=[str(p) for p in paths],raw_benign_file=str(ben),manifest_sha256=c.sha(a.manifest),label_report_sha256=c.sha(a.testing/'label_report.json'),frozen_reference_sha256=FROZEN_HASHES,driver_sha256=c.sha(Path(__file__)),input_feature_sha256={str(f/f'features_{s:g}s.csv'):c.sha(f/f'features_{s:g}s.csv') for f in folders for s in SIZES},label_sha256={str(a.testing/f'labels_{s:g}s.csv'):c.sha(a.testing/f'labels_{s:g}s.csv') for s in SIZES},sketch_config=c.CFG,detector_parameters=dict(alpha=.1,k=3.,kappa=.5,h=5.,percentiles=[1,99]),m_policy='Frozen development m; no tuning',calibration_policy='Recompute original statistics only from hash-verified original benign calibration; slice retained dimensions for both reduced versions; prior development replay verified calibration equivalence',measurement_policy='Full and feature-reduced use saved full features; operation-reduced replays both reserved sources using E only',label_policy='All epochs processed, indeterminate excluded from scores, separate capture state reset; CIC2017 assumed benign as before',scope='Same attack campaign temporally reserved; benign partition previously KS-screened',python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__)
    cp=a.output/'run_config.json'
    cp.write_text(json.dumps(config,indent=2),encoding='utf-8')
    try:
        actual=replay(a,data,paths,ben)
        evaluate(data,actual,full,red,a.output)
        config['status']='complete'
    except BaseException as e:
        config.update(status='failed',error=str(e)); raise
    finally:
        cp.write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'\nFINAL EVALUATION COMPLETE: {a.output}',flush=True)

if __name__=='__main__': main()
